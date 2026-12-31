#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]

mod batched_harness;

pub mod batched_dense_lu;
pub mod device_algebra;
pub mod frontal;
pub mod kernels;
pub mod ozaki_gemm;
pub mod telemetry;

pub use batched_dense_lu::{
    BatchedDenseComplexLuReport, BatchedDenseComplexPrecision, BatchedDenseLuReport,
    BatchedDensePipelinedReport, BatchedDensePrecision, Complex32Pod, DsComplex2,
    MetalBatchedDenseLu,
};
#[cfg(feature = "sparse")]
pub use device_algebra::{MetalDeviceAmgPreconditioner, MetalDsAmgPreconditioner};
pub use device_algebra::{
    MetalDeviceVec, MetalDsCsrMatrix, MetalDsDeviceVec, MetalDsJacobiPreconditioner,
    MetalDsVectorScratch, MetalDsVectorSpace, MetalJacobiPreconditioner, MetalVectorKernels,
    MetalVectorScratch, MetalVectorSpace,
};
pub use frontal::{
    MetalCblkSlotPool, MetalCblkSlotStats, MetalFrontalOffload, MetalFrontalOptions,
    MetalFrontalPrecision, MetalFrontalStats,
};
pub use kernels::{
    AxpbyParams, CsrSpmvParams, MetalAmgAsyncBatch, MetalAmgSlot, MetalChebyshevSmootherGraph,
    MetalCoreKernels, SmoothParams, ValidatedMetalAmgLevel, validate_csr_u32,
};
pub use ozaki_gemm::{MetalInt8Kernel, MetalOzakiGemm, MetalOzakiReport, MetalOzakiWorkspace};
pub use telemetry::{ComputeDispatchReceipt, JobPriority, MetalQueueKind, RooflineRecorder};

#[cfg(feature = "lowrank")]
pub mod blr;
#[cfg(feature = "lowrank")]
pub use blr::{MetalBlrApply, MetalBlrStats};

#[cfg(feature = "sparse")]
pub mod amg;
#[cfg(feature = "sparse")]
pub mod batched_lu;
#[cfg(feature = "sparse")]
pub mod batched_sparse_lu;
#[cfg(feature = "sparse")]
pub mod sell_c_sigma;
#[cfg(feature = "sparse")]
pub mod supernodal_icb;
#[cfg(feature = "sparse")]
pub use amg::{
    MetalAmgHierarchy, MetalAmgLevel, MetalAmgPreconditioner, MetalBlockSaAmgPreconditioner,
    MetalCsrMatrix, MetalSpdBatchReport, MetalSpdSolver,
};
#[cfg(feature = "sparse")]
pub use batched_lu::{
    BatchedTapedComplexPrecision, BatchedTapedComplexReport, BatchedTapedLu,
    BatchedTapedMultiRhsReport, BatchedTapedPipelinedReport, BatchedTapedPrecision,
    BatchedTapedReport, PodTapeDivOp, PodTapeFmaOp, PodTapeTriOp,
};
#[cfg(feature = "sparse")]
pub use batched_sparse_lu::{
    BatchedSparseLuOptions, BatchedSparseLuReport, BatchedSparsePrecision, MetalBatchedSparseLu,
};
#[cfg(feature = "sparse")]
pub use sell_c_sigma::{MetalDsSellCSigmaMatrix, MetalSellCSigmaMatrix};
#[cfg(feature = "sparse")]
pub use supernodal_icb::{MetalStaticSupernodalExecutor, MetalStaticSupernodalReport};
