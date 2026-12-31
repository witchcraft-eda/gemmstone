#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

//! AMD HIP/ROCm GPU dense and sparse linear algebra solvers built atop Layer-0 [`cauldrun_hip`].

pub mod batched_dense_lu;
pub mod device_algebra;
pub mod kernels;
pub mod telemetry;

#[cfg(feature = "sparse")]
pub mod amg;
#[cfg(feature = "sparse")]
pub mod batched_sparse_lu;
#[cfg(feature = "sparse")]
pub mod batched_taped_lu;
#[cfg(feature = "sparse")]
pub mod block_sa_amg;
#[cfg(feature = "dense")]
pub mod ozaki_wmma;
#[cfg(feature = "sparse")]
pub mod sell_c_sigma;
#[cfg(feature = "dense")]
pub mod wmma_gmres_ir;

pub use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, HIP_BUFFER_ALIGN, HipArena, HipArenaStats, HipBuffer, HipBufferLease,
    HipCompileOptions, HipComputeGraph, HipContext, HipDeviceInfo, HipError, HipEvent, HipFlight,
    HipFp64Preference, HipGraph, HipGraphExec, HipKernelArgs, HipPipeline, HipPipelineTelemetry,
    HipPod, HipTripleBufferedPipeline, PinnedBufferLease, PinnedHostBuffer, c64_to_dsc, ds_to_f64,
    dsc_to_c64, f64_to_ds, hip_disabled_by_env,
};
pub use telemetry::{ComputeDispatchReceipt, RooflineRecorder, receipt_from_hip_ms};

pub use batched_dense_lu::{HipBatchedDenseLu, HipBatchedDenseLuReport, HipBatchedDenseWorkspace};
pub use device_algebra::{
    HipDeviceVec, HipDsCsrMatrix, HipDsDeviceVec, HipDsJacobiPreconditioner, HipDsVectorScratch,
    HipDsVectorSpace, HipJacobiPreconditioner, HipVectorKernels, HipVectorScratch, HipVectorSpace,
};
#[cfg(feature = "sparse")]
pub use kernels::ValidatedHipAmgLevel;
pub use kernels::{
    AxpbyParams, CSR_ADAPTIVE_MAX_STREAM_ROWS, CSR_ADAPTIVE_STREAM_NNZ,
    CSR_ADAPTIVE_VECTOR_THRESHOLD, CsrSpmvParams, HipCoreKernels, HipGpuPrecision, SmoothParams,
    build_csr_adaptive_blocks, validate_csr_u32,
};

#[cfg(feature = "sparse")]
pub use amg::{
    HipAmgAdapter, HipAmgHierarchy, HipAmgLevel, HipAmgPreconditioner, HipCsrMatrix, HipSpdSolver,
};
#[cfg(feature = "sparse")]
pub use batched_sparse_lu::{
    HipBatchedSparseLu, HipBatchedSparseLuOptions, HipBatchedSparseLuReport,
    HipBatchedSparsePrecision,
};
#[cfg(feature = "sparse")]
pub use batched_taped_lu::{HipBatchedTapedLu, HipBatchedTapedReport, HipBatchedTapedWorkspace};
#[cfg(feature = "sparse")]
pub use block_sa_amg::HipBlockSaAmgPreconditioner;
#[cfg(feature = "dense")]
pub use ozaki_wmma::{HipOzakiGemm, HipOzakiReport, HipOzakiWorkspace};
#[cfg(feature = "sparse")]
pub use sell_c_sigma::HipSellCSigmaMatrix;
#[cfg(feature = "dense")]
pub use wmma_gmres_ir::{
    HipWmmaGemm, HipWmmaGmresIr, HipWmmaGmresIrOptions, HipWmmaGmresIrReport,
    HipWmmaGmresIrWorkspace, HipWmmaGmresMode, HipWmmaPrecision, WmmaPrecision, f32_to_fp8_e4m3,
    fp8_e4m3_to_f32,
};
