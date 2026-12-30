#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod device;
pub mod equilibrate;
pub mod error;
pub mod exec;
pub mod factor;
pub mod givens;
mod kernel;
pub mod layout;
pub mod op;
mod op_combinators;
pub mod product;
pub mod rcond;
pub mod reduction;
pub mod refine;
#[cfg(feature = "alloc")]
pub mod singularity;

pub use broomstick_complex::{Complex, Complex32, Complex64, ComplexFactor};
pub use broomstick_core::{
    Arithmetic, Conjugate, Coordinate, Elementary, Field, Float, Magnitude, One, ProductBounds,
    Real, Scalar, Scaled, Zero,
};
pub use broomstick_sum::{ProductAccumulator, ScaledSum};
#[cfg(feature = "alloc")]
pub use broomstick_views::MatrixStorage;
pub use broomstick_views::{
    MatrixLayout, MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut, view,
};
#[cfg(feature = "alloc")]
pub use device::{CpuLinOpAdapter, CpuPrecondAdapter, CpuVec, CpuVectorScratch, CpuVectorSpace};
pub use device::{
    DeviceIdentityPreconditioner, DeviceLinOp, DevicePreconditioner, DeviceVectorSpace,
};
#[cfg(feature = "alloc")]
pub use dyn_stack::MemBuffer;
pub use dyn_stack::{MemStack, StackReq};
#[cfg(feature = "alloc")]
pub use equilibrate::Equilibration;
pub use equilibrate::{
    RUIZ_MAX_SWEEPS, checked_div_field, checked_div_real, checked_div_scale, checked_mul_scale,
    div_entry_field, div_entry_scale, rescale_field,
};
pub use error::{NumericError, SolveError, StructureError};
#[cfg(feature = "alloc")]
pub use exec::DeterministicBackend;
pub use exec::{
    DeterministicFold, ExecContext, Executor, Fission, KernelPreference, KernelThresholds,
    LANE_ALIGN, MatrixUnitGovernor, MatrixUnitLease, ParallelBackend, Scratch, ScratchMode,
    fission_scratch_req_for_lanes,
};
#[cfg(feature = "std")]
pub use exec::{default_matrix_governor, register_default_matrix_governor};
pub use factor::{DirectWorkspace, Factorization, Inverse};
#[cfg(feature = "alloc")]
pub use factor::{LinearSolver, SolveWorkspace};
pub use givens::{Givens, lanv2_real, lanv2_real_canonical, sym_jacobi_2x2};
pub use kernel::{KernelReal, KernelScalar};
pub use layout::{
    Accum, Conj, ConjTrans, Diag, Layout, LayoutError, Major, OpSide, Shape, ShapeError, Side,
    Strides, check_shape, checked_count,
};
pub use op::{
    AdditivePreconditioner, Block2x2Op, ComposedOp, CompositePreconditioner, FnAdjointLinOp,
    FnLinOp, FnPreconditioner, IdentityPreconditioner, LinOp, Preconditioner, ScaledOp,
    ScaledPreconditioner, ShiftedOp, SumOp, TransposeOp,
};
pub use rcond::{
    estimate_rcond_1_with, matrix_hermitian_norm_1, matrix_norm_1, rcond_estimate_scratch_req,
};
pub use reduction::{Accuracy, ScaledDot};
pub use refine::{
    RefinementReport, RefinementStatus, backward_error_with_residuals,
    componentwise_backward_error, componentwise_backward_error_trans,
    compute_residual_scaled_trans, validate_backward_error,
};
#[cfg(feature = "alloc")]
pub use singularity::{
    OffendingIndex, SingularityOptions, SingularityWitness, rank_vector_indices,
};

/// Extended-range types and helpers used in decompositions and solvers.
pub mod scaled {
    pub use broomstick_core::scaled::{Scaled, scale_pow2};
    pub use broomstick_sum::{ProductAccumulator, ScaledSum};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    #[test]
    fn sequential_fission_preserves_partition_count() {
        let parts: Vec<_> = Executor::Seq.fission(3).collect();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|e| e.is_seq()));
    }
}
