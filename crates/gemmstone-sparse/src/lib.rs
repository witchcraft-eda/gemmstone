#![doc = include_str!("../README.md")]
//!
//! ## Choosing a solver
//!
//! - [`SparseLu`] handles general square systems. For repeated updates,
//!   [`SparseLuWorkspace`] can share symbolic analysis across scalar types.
//! - [`SparseCholesky`] handles positive definite matrices and [`SparseLdlt`]
//!   handles quasi-definite systems. Supply one triangle or matching entries.
//! - [`SparseQr`] solves full-column-rank real and complex least squares problems.
//! - [`KronWorkspace`] eliminates interior variables for repeated port solves.
//! - [`ProjectedGaussSeidel`] handles box constraints. Check [`ContactReport::converged`]
//!   before accepting the returned iterate.
//!
//! ## Banded systems
//!
//! [`BandLuWorkspace`] stores a narrow band and the extra fill for pivoting.
//! [`BlockCsr::factor`] selects band LU for block chains and sparse LU otherwise.
//!
//! ```
//! use gemmstone_sparse::{BandLuWorkspace, SolveError};
//!
//! let mut workspace = BandLuWorkspace::default();
//! let lu = workspace.tridiagonal(&[2.], &[0., 0.], &[3.])?;
//! let mut rhs = [6., 4.];
//!
//! lu.solve_in_place(&mut rhs)?;
//! assert_eq!(rhs, [2., 2.]);
//! # Ok::<(), SolveError>(())
//! ```
#![forbid(unsafe_code)]

mod band_lu;
mod banded;
pub mod bcsr;
pub mod cholesky;
pub mod complex_symmetric;
pub mod compressed;
pub mod constraints;
pub mod coo;
pub mod decoupled;
#[cfg(feature = "dense")]
pub mod feast;
pub mod hybrid_trsv;
pub mod index;
pub mod io;
pub mod iterative;
pub mod kkt;
pub mod kron;
pub mod lu;
pub mod memory;
pub mod mor;
pub mod ooc;
pub mod op;
pub mod order;
pub mod qr;
pub mod scaling;
pub mod schur_border;
pub mod sell_c_sigma;
pub mod singularity;
pub mod sparse_rhs;
pub mod spmv;
pub mod triangular;
#[cfg(feature = "verified")]
pub mod verified;
pub mod woodbury;

pub use band_lu::{BandLu, BandLuWorkspace, BlockFactor, BlockLuWorkspace};
pub use bcsr::BcsrMat;
pub use cholesky::{
    CholeskyOptions, DEFAULT_STATIC_SCHEDULE_LANES, DEFAULT_STATIC_SCHEDULE_ROW_TILE,
    LowerScatterEntry, SparseCholesky, SparseCholeskyRef, SparseCholeskyWorkspace, SparseLdlt,
    SparseLdltRef, SparseLdltWorkspace, StaticScheduleOptions, StaticScheduleWave,
    StaticSupernodalSchedule, SupernodalTask, SupernodalTaskKind, SupernodeLayoutInfo,
    SymbolicCholesky, compressed_hermitian_norm_1, compressed_hermitian_norm_1_scratch_req,
    compressed_hermitian_norm_1_with_scratch,
};
pub use complex_symmetric::{
    ComplexSymmetricOptions, SparseComplexSymmetricLdlt, SparseComplexSymmetricLdltWorkspace,
    SparseComplexSymmetricLlt, SparseComplexSymmetricLltWorkspace, SymbolicComplexSymmetric,
};
pub use compressed::{
    CompressedIter, CompressedMat, CompressedPattern, CompressedView, Major, PatternValues,
};
pub use constraints::{BlockCsr, ColumnColoring, ContactReport, ProjectedGaussSeidel};
pub use coo::{Coo, DirichletSystem, PatternBuilder, PatternSlots, StampMap, StampSlot};
pub use decoupled::{CsrMat, CsrPattern, CsrView};
#[cfg(feature = "dense")]
pub use feast::{
    FeastContour, FeastOptions, FeastResult, ShiftInvertOptions, feast_general,
    feast_hermitian_generalized, shift_invert_eigenvalues,
};
pub use gemmstone_core::{
    Accum, Arithmetic, Complex, ConjTrans, Conjugate, Diag, DirectWorkspace, Elementary,
    ExecContext, Executor, Factorization, Field, Float, Inverse, KernelReal, KernelScalar, Layout,
    LayoutError, LinearSolver, Magnitude, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    NumericError, One, Real, RefinementReport, RefinementStatus, Scalar, Scratch, Shape,
    ShapeError, Side, SolveError, SolveWorkspace, StackReq, Strides, StructureError, VectorView,
    VectorViewMut, Zero,
};
pub use gemmstone_matrix::{Col, Mat};
pub use hybrid_trsv::{
    DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WIDTH, DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WORK,
    DEFAULT_HYBRID_TRSV_DENSE_FILL, DEFAULT_HYBRID_TRSV_DENSE_MIN_NNZ,
    DEFAULT_HYBRID_TRSV_DENSE_RATIO, DEFAULT_HYBRID_TRSV_NUM_SLICES, HybridParallelTrsv,
    HybridTrsvOptions, HybridTrsvSlice, HybridTrsvStats,
};
pub use index::SparseIndex;
pub use io::{
    MatrixMarketError, MatrixMarketField, MatrixMarketFormat, MatrixMarketHeader,
    MatrixMarketSymmetry, read_matrix_market_coo, read_matrix_market_csc, read_matrix_market_csr,
    read_matrix_market_header, write_matrix_market,
};
pub use iterative::{
    AmgLevel, AmgOptions, AmgPreconditioner, AmsCycle, AmsOptions, AmsPreconditioner, AmsStats,
    BddcMode, BddcOptions, BddcPreconditioner, BddcSubdomain, BlockSaAmgCycle, BlockSaAmgLevel,
    BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother, FieldSolverKind, FieldSplitMode,
    FieldSplitOptions, FieldSplitPreconditioner, FieldSplitSpec, Ic0Options, Ic0Preconditioner,
    Ic0Workspace, Ilu0Options, Ilu0Preconditioner, Ilu0Workspace, IlutOptions, IlutPreconditioner,
    IlutWorkspace, MixedLuIrReport, MixedPcg, MixedPcgPreconditioner, MixedPcgWorkspace,
    MixedPrecisionLuOptions, MixedPrecisionLuPrecond, NonsymAmgCycle, NonsymAmgOptions,
    NonsymAmgPreconditioner, PcdOperators, PreparedMixedPcg, RasOptions, RasPartitioner,
    RasPreconditioner, SchurApprox, SchurFactorType, SpdMethod, SpdSolveReport, SpdSolver,
    SpdSolverOptions, SplitOperator, SplitOperatorPrecond, equilibrate_spd_fp32,
    rigid_body_modes_2d, rigid_body_modes_3d,
};
#[cfg(feature = "dense")]
pub use iterative::{GeneoMode, GeneoRasOptions, GeneoRasPreconditioner};
pub use kkt::{
    KktBlockDiagPreconditioner, KktBlockTriangularPreconditioner, KktConstraintPreconditioner,
    KktPreconditionerOptions, SparseKktOptions, SparseKktSolver, SparseSaddleSystem,
};
pub use kron::{KronRef, KronWorkspace};
pub use lu::{
    BatchRefactorTape, BtfDecomposition, CircuitOrderingKind, CircuitOrderingResult,
    DEFAULT_CLUSTER_MIN_WIDTH, DEFAULT_TAPE_MIN_PIVOT, DirtyRefactorReport, DirtyRefactorWorkspace,
    LuOptions, NumericLuOptions, Ordering, RefactorStatus, SOA_SLAB_WIDTH, SparseLu, SparseLuRef,
    SparseLuWorkspace, SpeculativeEGraphLu, SpeculativeEGraphWorkspace, SpeculativeFactorReport,
    SpeculativeLuOptions, StagedLuPlan, StagedLuWorkspace, StagedSparseLu, SymbolicLu,
    SymbolicLuDiskCache, SymbolicLuOptions, TapeDivOp, TapeFmaOp, TapeTriOp, WeightedTransversal,
    amd_order, amf_order, btf_decompose, camd_order, colamd_order, compressed_norm_1,
    compressed_norm_1_scratch_req, compressed_norm_1_with_scratch, incomplete_nd_camd_order,
    markowitz_order, max_product_transversal, max_product_transversal_scratch_req,
    max_product_transversal_with_scratch, max_transversal, nested_dissection_order, rcm_order,
    select_best_circuit_ordering, select_best_circuit_ordering_with_executor,
    sparse_componentwise_backward_error, sparse_componentwise_backward_error_scratch_req,
    sparse_componentwise_backward_error_trans,
    sparse_componentwise_backward_error_trans_with_scratch,
    sparse_componentwise_backward_error_with_scratch,
};
#[cfg(feature = "dense")]
pub use lu::{BtfQzOptions, BtfQzResult, btf_qz, btf_qz_dense};
pub use memory::{FrontMemoryTelemetry, MemoryBudget};
#[cfg(feature = "dense")]
pub use mor::{LoewnerModel, LoewnerOptions, LoewnerSample, loewner_interpolate};
pub use mor::{PrimaModel, PrimaOptions, SprimModel, SprimOptions, prima_reduce, sprim_reduce};
pub use ooc::{
    BudgetGuard, OocCholesky, OocFactorStore, OocLu, OocOptions, OocPageId, OocPagedStore,
    OocPagerStats, OocScalar, OocTelemetry, PinnedBlock,
};
pub use op::{
    BlockDiagPreconditioner, IdentityPreconditioner, JacobiPreconditioner, LinOp, Preconditioner,
};
pub use order::{
    Hypergraph, HypergraphPartition, MultilevelNdOptions, PartitionOptions,
    multilevel_nested_dissection_order, multilevel_nested_dissection_order_with_options,
    partition_graph_kway, partition_hypergraph_kway,
};
pub use qr::{SparseQr, SparseQrOptions, SparseQrWorkspace, SymbolicSparseQr};
pub use scaling::{
    Mc64Matching, Mc64Work, RuizReport, RuizWork, StaticPivotScaling, equilibrate_ruiz,
    equilibrate_ruiz_from_initial, mc64_matching,
};
pub use schur_border::{
    SchurBorderOptions, SchurBorderSolver, SchurBorderStats, SymbolicSchurBorder,
};
pub use sell_c_sigma::{SellCSigmaMat, VALID_SELL_SLICE_HEIGHTS};
pub use singularity::{
    OffendingIndex, SingularityOptions, SingularityWitness, diagnose_sparse_singularity,
    diagnose_sparse_singularity_with_options, factor_or_diagnose,
};
pub use sparse_rhs::{
    SparseRhsResult, SparseRhsWorkspace, dfs_reach, solve_sparse_rhs_lower, solve_sparse_rhs_lu,
    solve_sparse_rhs_upper,
};
pub use spmv::{
    SpmmWorkspace, merge_path_search, spmm, spmm_csr_decoupled_with_executor,
    spmm_packed_scratch_req, spmm_scaled, spmm_scaled_with_executor, spmm_scaled_with_workspace,
    spmm_with_executor, spmm_with_scratch, spmm_with_workspace, spmv, spmv_csr_decoupled,
    spmv_csr_decoupled_with_executor, spmv_real_complex, spmv_real_complex_with_executor,
    spmv_with_executor,
};
pub use triangular::{
    SptrsvLevelSchedule, sptrsv, sptrsv_levels, sptrsv_parallel, sptrsv_parallel_multi,
    sptrsv_parallel_scratch_req, sptrsv_parallel_with_scratch, sptrsv_with_executor,
};
#[cfg(feature = "verified")]
pub use verified::{
    VerifiedSparseOptions, VerifiedSparseSolution, verify_sparse_linear_system,
    verify_sparse_linear_system_with_options,
};
pub use woodbury::{
    WoodburyBranchUpdate, WoodburySolver, compute_inverse_free_perturbation,
    compute_inverse_free_perturbation_into, inverse_free_perturbation_scratch_req,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
use cholesky::numeric::{SparseCholesky as RawCholesky, SparseLdlt as RawLdlt};
#[cfg(test)]
use lu::NumericLu;
