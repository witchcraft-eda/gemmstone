//! Dense, sparse and matrix-free linear algebra.
//!
//! The [`prelude`] brings common types and solver traits into scope. Borrowed
//! [`views`], [`scalar`] arithmetic and [`execution`] policies are always available.
//!
//! The default features enable dense and sparse solvers.
//! Select `matrix` for owned matrices, `fixed` for small systems stored in arrays,
//! `kernels` for accelerated products or `iterative` for matrix-free solvers.
//! Enable `metal` for Apple GPU linear-algebra solvers.
//!
//! For thread pools, work-stealing schedulers, `SME2` permit governance, and raw Metal
//! runtime APIs, depend directly on `cauldrun`.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

// Exercise the published quickstart as part of the ordinary doctest suite.
#[cfg(all(doctest, feature = "std", feature = "dense"))]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(feature = "std")]
mod accel_policy;

/// Common types, macros and extension traits.
pub mod prelude {
    #[cfg(feature = "dense")]
    pub use crate::DenseSolve;
    #[cfg(feature = "matrix")]
    pub use crate::{Col, Mat, col, mat};
    pub use crate::{
        DirectWorkspace, ExecContext, Executor, Factorization, LinOp, Preconditioner, Scratch,
    };
    #[cfg(feature = "alloc")]
    pub use crate::{LinearSolver, SolveWorkspace};
}

/// Borrowed views, owned storage and checked layouts.
pub mod views {
    #[cfg(feature = "alloc")]
    pub use gemmstone_core::MatrixStorage;
    pub use gemmstone_core::{
        Layout, LayoutError, MatrixLayout, MatrixView, MatrixViewMut, Shape, ShapeError, Strides,
        VectorView, VectorViewMut, ViewIter, ViewIterMut, check_shape, checked_count,
    };
}

/// Linear-algebra execution context, checked scratch, and accelerator dispatch cutoffs.
///
/// Parallel worker pools, `WorkScheduler`, `Sme2Governor`, and `HardwareArbiter` live in
/// `cauldrun` (not re-exported here).
pub mod execution {
    #[cfg(feature = "std")]
    pub use crate::accel_policy::AccelPolicy;
    pub use gemmstone_core::{
        DirectWorkspace, ExecContext, Executor, Fission, KernelPreference, KernelThresholds,
        LANE_ALIGN, MatrixUnitGovernor, MatrixUnitLease, MemStack, ParallelBackend, Scratch,
        StackReq, fission_scratch_req_for_lanes,
    };
    #[cfg(feature = "alloc")]
    pub use gemmstone_core::{LinearSolver, MemBuffer, SolveWorkspace};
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
    ComposedOp, CompositePreconditioner, Conj, ConjTrans, Conjugate, DeviceIdentityPreconditioner,
    DeviceLinOp, DevicePreconditioner, DeviceVectorSpace, Diag, DirectWorkspace, Elementary,
    ExecContext, Executor, Factorization, Field, Float, FnAdjointLinOp, FnLinOp, FnPreconditioner,
    Givens, IdentityPreconditioner, Inverse, KernelReal, KernelScalar, Layout, LayoutError, LinOp,
    Magnitude, Major, MatrixLayout, MatrixView, MatrixViewMut, MemStack, NumericError, One, OpSide,
    Preconditioner, Real, RefinementReport, RefinementStatus, Scalar, ScaledOp,
    ScaledPreconditioner, Scratch, Shape, ShapeError, ShiftedOp, Side, SolveError, StackReq,
    Strides, StructureError, SumOp, TransposeOp, VectorView, VectorViewMut, Zero,
    componentwise_backward_error, estimate_rcond_1_with, matrix_hermitian_norm_1, matrix_norm_1,
    reduction, validate_backward_error,
};
#[cfg(feature = "alloc")]
pub use gemmstone_core::{
    CpuLinOpAdapter, CpuPrecondAdapter, CpuVec, CpuVectorScratch, CpuVectorSpace, Equilibration,
    LinearSolver, MatrixStorage, MemBuffer, OffendingIndex, SingularityOptions, SingularityWitness,
    SolveWorkspace,
};

#[cfg(feature = "dense")]
#[doc = include_str!("../docs/dense.md")]
pub mod dense {
    #[doc(inline)]
    pub use gemmstone_dense::*;
}

#[cfg(feature = "dense")]
pub use dense::{
    AdaptiveMode, AdaptiveOptions, AdaptiveReport, AdaptiveScalar, AdaptiveSolver, BalanceJob,
    BatchedLu, BlockedLdlt, BlockedLdltWorkspace, Cholesky, CholeskyDowndateOptions,
    CholeskyOptions, CholeskyWorkspace, CodWorkspace, ColPivQr, CompleteOrthogonalDecomp,
    ComplexSymmetricLdlt, ComplexSymmetricLdltRef, ComplexSymmetricLdltWorkspace, DenseSolve,
    Eigen, EigenRange, ExpmWorkspace, GeneralizedEigen, HermitianDiagPolicy, HermitianEigen,
    HermitianEigenAlgorithm, Hqrrp, HqrrpOptions, HqrrpWorkspace, JacobiSvd, JacobiSvdOptions,
    LogmWorkspace, Lq, LqWorkspace, Lu, LuOptions, LuWorkspace, MatrixBalance, MixedCholesky,
    MixedCholeskyMode, MixedCholeskyOptions, MixedCholeskyRef, MixedCholeskyReport,
    MixedCholeskyWorkspace, MixedFactorPrecision, MixedLu, MixedLuOptions, MixedLuRef,
    MixedLuWorkspace, MixedSolveMode, MixedSolveReport, ModifiedCholesky, ModifiedCholeskyOptions,
    ModifiedCholeskyReport, ModifiedCholeskyWorkspace, MrrrOptions, NepContourOptions,
    NepContourResult, NepEigenpair, NepNewtonOptions, PassivityEnforcementResult, PassivityForm,
    PassivityOptions, PassivityReport, PassivityViolationBand, PepOptions, PepResult, PivotedLdlt,
    PivotedLdltWorkspace, Qr, SaddleWorkspace, Schur, SchurAlgorithm, SingularValues,
    SqrtmWorkspace, StrongRrqr, StrongRrqrOptions, Svd, SvdAlgorithm, SvdJob, TileCaluFactors,
    TileCaluWorkspace, TileCholeskyWorkspace, TileDagWorkspace, TileQrFactors, TileQrWorkspace,
    TsqrWorkspace, apply_rz_left_in_place, balance_matrix, build_hamiltonian_matrix, care_residual,
    check_hamiltonian_passivity, check_hamiltonian_passivity_with_options, dare_residual,
    diagnose_singularity, diagnose_singularity_with_options, enforce_passivity_perturbation,
    enforce_passivity_perturbation_with_options, expm, logm, powm, powm_int, rz_factor_in_place,
    signm, solve_care, solve_dare, solve_lyapunov, solve_nep_contour, solve_nep_newton, solve_pep,
    solve_pep_with_options, solve_sylvester, sqrtm, tile_calu, tile_calu_in_place,
    tile_calu_solve_in_place, tile_cholesky, tile_cholesky_in_place, tile_cholesky_solve_in_place,
    tile_qr, tile_qr_apply_qh, tile_qr_form_q, tile_qr_in_place, tile_qr_solve_in_place, tsqr_f64,
    tsqr_f64_alloc, tsqr_f64_r_only, unbalance_eigenvectors,
};

#[cfg(all(feature = "dense", feature = "double-double"))]
pub use dense::{
    DdCholesky, DdLu, DdQr, DdSchur, DdSvd, DoubleDouble, dd_frobenius_norm, dd_from_i64,
    dd_hilbert, dd_mat_from_f64, dd_mat_to_f64, dd_matmul, dd_matmul_trans, dd_max_abs_diff,
    dd_rational,
};

#[cfg(all(feature = "dense", feature = "verified"))]
pub use dense::{
    VerifiedComplexDisk, VerifiedEigenpair, VerifiedGeneralSpectrum, VerifiedLinearSolution,
    VerifiedOptions, VerifiedSymmetricSpectrum, verify_eigenpair, verify_general_eigenvalues,
    verify_linear_system, verify_linear_system_interval, verify_linear_system_with_options,
    verify_symmetric_eigen,
};

#[cfg(feature = "lowrank")]
#[doc(inline)]
pub use gemmstone_lowrank as lowrank;

#[cfg(feature = "lowrank")]
pub use lowrank::{
    AcaOptions, Admissibility, BlendenpikSolver, BlrBuilder, BlrDenseTile, BlrLowRankTile,
    BlrMatrix, BlrOptions, BlrStats, BlrTile, BlrTilePrecision, ClusterTree, DEFAULT_BLR_TILE_SIZE,
    DeviceRandomizedSvd, DownloadedSvdFactors, FP32_TILE_RATIO_THRESHOLD, H2ClusterNode,
    H2ClusterTree, H2Matrix, H2MatvecWorkspace, H2Options, H2PrecondKind, H2PrecondOptions,
    H2Preconditioner, H2Stats, HMatrix, HMatrixLu, HMatrixOptions, HssMatrix, KernelLinOp,
    KrylovLsMethod, LowRankBlock, LsrnSolver, NystromApprox, NystromFactor, NystromOptions,
    NystromPcg, NystromPcgOptions, NystromPcgReport, NystromPreconditioner, RandomizedSvd,
    RsvdOptions, SketchKind, SketchLsOptions, SketchLsReport, SketchLsWorkspace,
    SketchPreconditioner, aca_plus, blr_add_lowrank, classify_blr_tile_precision, device_rsvd,
    device_rsvd_with_options, f16_bits_to_f32, f32_to_f16_bits, nystrom_pcg_solve,
    nystrom_pcg_solve_op, randomized_range_finder, rsvd,
};

#[cfg(feature = "tensor")]
#[doc(inline)]
pub use gemmstone_tensor as tensor;

#[cfg(feature = "tensor")]
pub use tensor::{
    CpAlsOptions, CpAlsReport, CpDecomp, RandomizedTuckerOptions, Tensor, TensorContractWorkspace,
    TensorTrain, TtOptions, TtRandRoundOptions, TtSketchKind, TuckerDecomp, TuckerOptions,
    contract, contract_into, contract_tt_cores_into, contract_tt_cores_par, cp_als, fold_par, hooi,
    hosvd, khatri_rao, mode_product_into, mode_product_par, randomized_st_hosvd, st_hosvd,
    tt_rand_round, tt_svd, unfold_into_par, unfold_par,
};

#[cfg(feature = "fixed")]
#[doc(inline)]
pub use gemmstone_fixed as fixed;

#[cfg(feature = "kernels")]
#[doc(inline)]
pub use gemmstone_kernels as kernels;

#[cfg(feature = "kernels")]
pub use gemmstone_kernels::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OZAKI_MODULI, OzakiDecision, OzakiFallbackReason,
    OzakiGuard, OzakiMode, OzakiOptions, OzakiReport, avx512_vnni_available, gemm_i8_to_i32,
    neon_dotprod_available, sme2_i8_smopa_available,
};

#[cfg(all(feature = "kernels", feature = "alloc"))]
pub use gemmstone_kernels::{
    OzakiWorkspace, ozaki_dgemm_with_workspace, ozaki_zgemm_with_workspace,
};

#[cfg(feature = "iterative")]
#[doc(inline)]
pub use gemmstone_krylov as iterative;

#[cfg(feature = "iterative")]
pub use iterative::{
    BlockDiagonalPreconditioner, BlockGcroDr, BlockGcroDrOptions, BlockGcroDrOutcome,
    BlockGcroDrWorkspace, CaBasisKind, CaGmres, CaGmresOptions, CirculantBlockPreconditioner,
    DeviceBlockGmres, DeviceBlockGmresWorkspace, DeviceBlockOutcome, DeviceCg, DeviceCgWorkspace,
    DeviceGmres, DeviceGmresWorkspace, DeviceKrylovSchur, DeviceKrylovSchurResult,
    DeviceKrylovSchurWorkspace, DeviceLanczos, DeviceLanczosWorkspace, DeviceSymmetricEigenResult,
    GcroDr, GcroDrOptions, KrylovSchur, KrylovSchurOptions, KrylovSchurResult, PipelinedCg,
    PipelinedCgOptions, PipelinedGmres, PipelinedGmresOptions, RealCirculantBlockPreconditioner,
    RecycledMinres, RecycledMinresOptions, RecycledMinresReport, RecycledPcg, RecycledPcgOptions,
    RecycledPcgReport,
};

#[cfg(feature = "matrix")]
#[doc(inline)]
pub use gemmstone_matrix as matrix;

#[cfg(feature = "matrix")]
pub use gemmstone_matrix::{
    Col, DEFAULT_TILE_SIZE_COMPLEX64, DEFAULT_TILE_SIZE_F32, DEFAULT_TILE_SIZE_F64, Mat, OpView,
    SelfAdjointView, TileMat, TriangularView, col, default_tile_size, mat, morton_encode,
};

#[cfg(feature = "metal")]
#[doc(inline)]
pub use gemmstone_metal as metal;

#[cfg(feature = "hip")]
#[doc(inline)]
pub use gemmstone_hip as hip;

#[cfg(feature = "sparse")]
#[doc = include_str!("../docs/sparse.md")]
pub mod sparse {
    #[doc(inline)]
    pub use gemmstone_sparse::*;
}

#[cfg(feature = "sparse")]
pub use sparse::{
    AmsCycle, AmsOptions, AmsPreconditioner, AmsStats, BandLu, BandLuWorkspace, BcsrMat, BddcMode,
    BddcOptions, BddcPreconditioner, BddcSubdomain, BlockCsr, BlockFactor, BlockLuWorkspace,
    BlockSaAmgCycle, BlockSaAmgLevel, BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother,
    CircuitOrderingKind, CircuitOrderingResult, ComplexSymmetricOptions, CompressedMat,
    CompressedPattern, CompressedView, Coo, CsrMat, CsrPattern, CsrView, DEFAULT_CLUSTER_MIN_WIDTH,
    DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WIDTH, DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WORK,
    DEFAULT_HYBRID_TRSV_DENSE_FILL, DEFAULT_HYBRID_TRSV_DENSE_MIN_NNZ,
    DEFAULT_HYBRID_TRSV_DENSE_RATIO, DEFAULT_HYBRID_TRSV_NUM_SLICES, DEFAULT_STATIC_SCHEDULE_LANES,
    DEFAULT_STATIC_SCHEDULE_ROW_TILE, DirtyRefactorReport, DirtyRefactorWorkspace, FieldSolverKind,
    FieldSplitMode, FieldSplitOptions, FieldSplitPreconditioner, FieldSplitSpec,
    FrontMemoryTelemetry, HybridParallelTrsv, HybridTrsvOptions, HybridTrsvSlice, HybridTrsvStats,
    Hypergraph, HypergraphPartition, KktBlockDiagPreconditioner, KktBlockTriangularPreconditioner,
    KktConstraintPreconditioner, KktPreconditionerOptions, LowerScatterEntry, Mc64Matching,
    Mc64Work, MemoryBudget, MixedLuIrReport, MixedPrecisionLuOptions, MixedPrecisionLuPrecond,
    MultilevelNdOptions, NonsymAmgCycle, NonsymAmgOptions, NonsymAmgPreconditioner, OocCholesky,
    OocFactorStore, OocLu, OocOptions, OocPageId, OocPagedStore, OocPagerStats, OocScalar,
    OocTelemetry, PartitionOptions, PatternBuilder, PatternValues, PcdOperators, PrimaModel,
    PrimaOptions, RasOptions, RasPartitioner, RasPreconditioner, RuizReport, RuizWork, SchurApprox,
    SchurBorderOptions, SchurBorderSolver, SchurBorderStats, SchurFactorType, SellCSigmaMat,
    SparseCholesky, SparseComplexSymmetricLdlt, SparseComplexSymmetricLdltWorkspace,
    SparseComplexSymmetricLlt, SparseComplexSymmetricLltWorkspace, SparseKktOptions,
    SparseKktSolver, SparseLdlt, SparseLu, SparseLuWorkspace, SparseQr, SparseQrOptions,
    SparseQrWorkspace, SparseRhsResult, SparseRhsWorkspace, SparseSaddleSystem,
    SpeculativeEGraphLu, SpeculativeEGraphWorkspace, SpeculativeFactorReport, SpeculativeLuOptions,
    SplitOperator, SplitOperatorPrecond, SpmmWorkspace, SprimModel, SprimOptions,
    SptrsvLevelSchedule, StaticPivotScaling, StaticScheduleOptions, StaticScheduleWave,
    StaticSupernodalSchedule, SupernodalTask, SupernodalTaskKind, SupernodeLayoutInfo,
    SymbolicComplexSymmetric, SymbolicLuDiskCache, SymbolicSchurBorder, SymbolicSparseQr,
    VALID_SELL_SLICE_HEIGHTS, WoodburyBranchUpdate, WoodburySolver, amf_order, btf_decompose,
    camd_order, compute_inverse_free_perturbation, compute_inverse_free_perturbation_into,
    dfs_reach, diagnose_sparse_singularity, diagnose_sparse_singularity_with_options,
    equilibrate_ruiz, equilibrate_ruiz_from_initial, factor_or_diagnose, incomplete_nd_camd_order,
    inverse_free_perturbation_scratch_req, mc64_matching, merge_path_search,
    multilevel_nested_dissection_order, multilevel_nested_dissection_order_with_options,
    partition_graph_kway, partition_hypergraph_kway, prima_reduce, rigid_body_modes_2d,
    rigid_body_modes_3d, select_best_circuit_ordering, select_best_circuit_ordering_with_executor,
    solve_sparse_rhs_lower, solve_sparse_rhs_lu, solve_sparse_rhs_upper, spmm,
    spmm_csr_decoupled_with_executor, spmm_packed_scratch_req, spmm_scaled,
    spmm_scaled_with_executor, spmm_scaled_with_workspace, spmm_with_executor, spmm_with_scratch,
    spmm_with_workspace, spmv_csr_decoupled, spmv_csr_decoupled_with_executor, sprim_reduce,
    sptrsv, sptrsv_levels, sptrsv_parallel, sptrsv_parallel_multi, sptrsv_parallel_scratch_req,
    sptrsv_parallel_with_scratch,
};

#[cfg(all(feature = "sparse", feature = "dense"))]
pub use sparse::{
    FeastContour, FeastOptions, FeastResult, GeneoMode, GeneoRasOptions, GeneoRasPreconditioner,
    LoewnerModel, LoewnerOptions, LoewnerSample, ShiftInvertOptions, feast_general,
    feast_hermitian_generalized, loewner_interpolate, shift_invert_eigenvalues,
};

#[cfg(all(feature = "sparse", feature = "verified"))]
pub use sparse::{
    VerifiedSparseOptions, VerifiedSparseSolution, verify_sparse_linear_system,
    verify_sparse_linear_system_with_options,
};
