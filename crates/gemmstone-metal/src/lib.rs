#![doc = include_str!("../README.md")]

pub mod batched_dense_lu;
pub mod kernels;
pub mod metal;

pub use batched_dense_lu::{BatchedDenseLuReport, BatchedDensePrecision, MetalBatchedDenseLu};

pub use kernels::{
    AxpbyParams, CsrSpmvParams, DS_FLOAT2_MSL_HEADER, MetalCoreKernels, SmoothParams,
    ValidatedMetalAmgLevel, checked_f64_to_ds, ds_to_f64, f64_to_ds, validate_csr_u32,
};
pub use metal::{
    METAL_PAGE_ALIGN, MetalArenaStats, MetalBufferBinding, MetalBytesBinding, MetalContext,
    MetalDispatchSpec, MetalError, MetalPipeline, MetalPod, MtlSize, SharedBufferLease,
    SharedMetalArena, SharedMetalBuffer, align_metal_bytes, checked_align_metal_bytes,
    metal_disabled_by_env,
};

#[cfg(feature = "sparse")]
pub mod amg;
#[cfg(feature = "sparse")]
pub mod batched_lu;
#[cfg(feature = "sparse")]
pub use amg::{
    MetalAmgHierarchy, MetalAmgLevel, MetalAmgPreconditioner, MetalCsrMatrix, MetalSpdSolver,
};
#[cfg(feature = "sparse")]
pub use batched_lu::{BatchedTapedLu, BatchedTapedPrecision, BatchedTapedReport};
