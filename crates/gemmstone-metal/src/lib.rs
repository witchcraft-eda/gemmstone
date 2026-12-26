#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod batched_dense_lu;
pub mod kernels;

pub use batched_dense_lu::{
    BatchedDenseComplexLuReport, BatchedDenseComplexPrecision, BatchedDenseLuReport,
    BatchedDensePrecision, Complex32Pod, DsComplex2, MetalBatchedDenseLu,
};
pub use kernels::{
    AxpbyParams, CsrSpmvParams, MetalCoreKernels, SmoothParams, ValidatedMetalAmgLevel,
    validate_csr_u32,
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
pub use batched_lu::{
    BatchedTapedComplexPrecision, BatchedTapedComplexReport, BatchedTapedLu,
    BatchedTapedMultiRhsReport, BatchedTapedPrecision, BatchedTapedReport,
};
