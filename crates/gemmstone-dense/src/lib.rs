#![doc = include_str!("../README.md")]
//!
//! ## Solver selection
//!
//! Use [`Qr`] for full-rank least squares, [`ColPivQr`] for rank estimation,
//! and [`Svd`] for minimum-norm solutions. [`GeneralizedSchur`] solves matrix
//! pencils without inverting the second matrix. For symmetric indefinite
//! systems, [`PivotedLdlt`] reports inertia and [`SaddleWorkspace`] assembles
//! constraint systems.
//!
//! ## Reusing a factorization
//!
//! [`Lu::new`] and [`Lu::solve`] allocate their outputs and manage scratch internally.
//! To reuse storage, size a [`MemBuffer`] for the largest operation. A factorization
//! may grow its own buffers on the first update or when dimensions increase.
//!
//! ```
//! use gemmstone_dense::{ConjTrans, Executor::Seq, Lu, LuOptions, LuWorkspace, SolveError, SolveWorkspace, mat};
//!
//! let a = mat![[2.0_f64, 0.0], [0.0, 4.0]];
//! let mut rhs = mat![[2.0], [8.0]];
//! let req = Lu::<f64>::factor_scratch_req(2, Seq)
//!     .or(Lu::<f64>::solve_scratch_req_for(2, 1, Seq));
//! let mut ctx = SolveWorkspace::prepared(Seq, req)?;
//! let mut ws = LuWorkspace::new();
//! let options = LuOptions::default().equilibrate(false);
//! let lu = ws.factor_with(a.view(), options, &mut ctx)?;
//! ctx.solve_in_place(lu, rhs.view_mut(), ConjTrans::NoTrans)?;
//! assert_eq!(rhs, mat![[1.0], [2.0]]);
//! # Ok::<(), SolveError>(())
//! ```
//!
//! A workspace exposes no solve methods, and a borrowed factor prevents concurrent updates.
//! ```compile_fail
//! use gemmstone_dense::{LuWorkspace, Mat};
//! let ws = LuWorkspace::<f64>::new();
//! ws.solve(Mat::identity(2).view());
//! ```
//! ```compile_fail
//! use gemmstone_dense::{LuWorkspace, Mat, SolveWorkspace};
//! let mut ws = LuWorkspace::<f64>::new();
//! let mut ctx = SolveWorkspace::seq();
//! let a = Mat::identity(2);
//! let f = ws.factor(a.view(), &mut ctx).unwrap();
//! ws.factor(a.view(), &mut ctx).unwrap();
//! f.determinant();
//! ```
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod adaptive;
pub mod batch;
pub mod blocked_ldlt;
pub mod cholesky;
pub mod cod;
pub mod col_piv_qr;
pub mod complex_symmetric;
#[cfg(feature = "double-double")]
pub mod double_double;
pub mod equilibrate;
pub mod error;
pub mod expm;
pub mod givens;
pub mod householder;
pub mod hqrrp;
pub mod ldlt;
pub mod least_squares;
pub mod lq;
pub mod lu;
pub mod matfun;
#[cfg(feature = "mixed-lu")]
pub mod mixed_cholesky;
#[cfg(feature = "mixed-lu")]
pub mod mixed_lu;
mod owned;
pub mod passivity;
pub mod pep;
pub mod qr;
pub mod rcond;
pub mod refine;
pub mod singularity;
pub mod spectral;
pub mod srrqr;
pub mod tile_dag;
pub mod tsqr;
#[cfg(feature = "verified")]
pub mod verified;

pub use adaptive::{AdaptiveMode, AdaptiveOptions, AdaptiveReport, AdaptiveScalar, AdaptiveSolver};
pub use batch::{BatchError, BatchedLu};
pub use blocked_ldlt::{BlockedLdlt, BlockedLdltRef, BlockedLdltWorkspace};
pub use cholesky::{
    Cholesky, CholeskyDowndateOptions, CholeskyOptions, CholeskyRef, CholeskyWorkspace,
    HermitianDiagPolicy, ModifiedCholesky, ModifiedCholeskyOptions, ModifiedCholeskyRef,
    ModifiedCholeskyReport, ModifiedCholeskyWorkspace, PivotedCholesky,
    solve_with_cholesky_in_place,
};
pub use cod::{
    CodRef, CodWorkspace, CompleteOrthogonalDecomp, apply_rz_left_in_place, rz_factor_in_place,
};
pub use col::Col;
pub use col_piv_qr::{
    ColPivQr, ColPivQrRef, ColPivQrWorkspace, solve_col_piv_qr_least_squares_raw,
};
pub use complex_symmetric::{
    ComplexSymmetricLdlt, ComplexSymmetricLdltRef, ComplexSymmetricLdltWorkspace,
};
#[cfg(feature = "double-double")]
pub use double_double::{
    DdCholesky, DdLu, DdQr, DdSchur, DdSvd, DoubleDouble, dd_frobenius_norm, dd_from_i64,
    dd_hilbert, dd_mat_from_f64, dd_mat_to_f64, dd_matmul, dd_matmul_trans, dd_max_abs_diff,
    dd_rational,
};
pub use equilibrate::Equilibration;
pub use error::{ConjTrans, Diag, OpSide, Side, SolveError};
pub use expm::{ExpmWorkspace, expm, expm_into, expm_scratch_req};
pub use gemmstone_core::{
    Arithmetic, Complex, Conjugate, DirectWorkspace, Elementary, ExecContext, Executor,
    Factorization, Field, Float, Inverse, KernelReal, KernelScalar, Layout, LayoutError,
    LinearSolver, Magnitude, MatrixView, MatrixViewMut, MemBuffer, MemStack, NumericError, One,
    Real, Scalar, Scratch, Shape, ShapeError, SolveWorkspace, StackReq, Strides, VectorView,
    VectorViewMut, Zero,
};
pub use gemmstone_kernels::{
    GemmScalar, MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OZAKI_MODULI, OzakiDecision,
    OzakiFallbackReason, OzakiGuard, OzakiMode, OzakiOptions, OzakiReport, OzakiWorkspace,
    avx512_vnni_available, gemm_i8_to_i32, neon_dotprod_available, ozaki_dgemm_with_workspace,
    ozaki_zgemm_with_workspace, sme2_i8_smopa_available, trsm, trsm_scratch_req,
};
pub use gemmstone_matrix::{
    DEFAULT_TILE_SIZE_COMPLEX64, DEFAULT_TILE_SIZE_F32, DEFAULT_TILE_SIZE_F64, OpView,
    SelfAdjointView, TileMat, TriangularView, col, default_tile_size, macros, mat, morton_encode,
    ops,
};
pub use givens::Givens;
pub use hermitian_eigen::{
    GeneralizedHermitianEigen, HermitianEigen, HermitianEigenAlgorithm, HermitianEigenRef,
    HermitianEigenWorkspace,
};
pub use hqrrp::{
    HQRRP_DEFAULT_BLOCK, HQRRP_DEFAULT_OVERSAMPLING, Hqrrp, HqrrpOptions, HqrrpRef, HqrrpWorkspace,
};
pub use jacobi_svd::{JacobiSvd, JacobiSvdOptions};
pub use ldlt::{Inertia, PivotedLdlt, PivotedLdltRef, PivotedLdltWorkspace, SaddleWorkspace};
pub use least_squares::{
    LeastSquares, LeastSquaresMethod, LeastSquaresOptions, LeastSquaresReport,
};
pub use lq::{Lq, LqRef, LqWorkspace, solve_min_norm_raw};
pub use lu::{DenseSolve, Lu, LuOptions, LuRef, LuWorkspace, solve_with_factors_in_place};
pub use mat::Mat;
pub use matfun::{
    LogmWorkspace, SqrtmWorkspace, logm, logm_into, logm_scratch_req, powm, powm_int, signm,
    signm_into, signm_scratch_req, sqrtm, sqrtm_into, sqrtm_scratch_req,
};
#[cfg(feature = "mixed-lu")]
pub use mixed_cholesky::{
    MixedCholesky, MixedCholeskyMode, MixedCholeskyOptions, MixedCholeskyRef, MixedCholeskyReport,
    MixedCholeskyWorkspace,
};
#[cfg(feature = "mixed-lu")]
pub use mixed_lu::{
    MixedFactorPrecision, MixedLu, MixedLuOptions, MixedLuRef, MixedLuWorkspace,
    MixedPrecisionScalar, MixedSolveMode, MixedSolveReport,
};
pub use mrrr::{EigenRange, MrrrOptions};
pub use passivity::{
    PassivityEnforcementResult, PassivityForm, PassivityOptions, PassivityReport,
    PassivityViolationBand, build_hamiltonian_matrix, check_hamiltonian_passivity,
    check_hamiltonian_passivity_with_options, enforce_passivity_perturbation,
    enforce_passivity_perturbation_with_options,
};
pub use pep::{
    NepContourOptions, NepContourResult, NepEigenpair, NepNewtonOptions, PepOptions, PepResult,
    solve_nep_contour, solve_nep_newton, solve_pep, solve_pep_with_options,
};
pub use qr::{Qr, QrRef, QrWorkspace, solve_least_squares_raw};
pub use qz::{
    GeneralizedSchur, GeneralizedSchurRef, GeneralizedSchurWorkspace, PencilBalance, Qz, QzOptions,
    balance_pencil,
};
pub use rcond::{
    estimate_rcond_1_with, matrix_hermitian_norm_1, matrix_norm_1, rcond_estimate_scratch_req,
};
pub use refine::{
    RefinementReport, RefinementStatus, componentwise_backward_error,
    componentwise_backward_error_trans, validate_backward_error,
};
pub use riccati::{care_residual, dare_residual, solve_care, solve_dare};
pub use schur::{Schur, SchurAlgorithm, SchurRef, SchurWorkspace};
pub use schur_aed::{BalanceJob, MatrixBalance, balance_matrix, unbalance_eigenvectors};
pub use singularity::{
    OffendingIndex, SingularityOptions, SingularityWitness, diagnose_singularity,
    diagnose_singularity_with_options,
};
pub use spectral::{
    Eigen, GeneralizedEigen, eigen, hermitian_eigen, jacobi_svd, mrrr, qz, riccati, schur,
    schur_aed, svd, sylvester,
};
pub use srrqr::{StrongRrqr, StrongRrqrOptions};
pub use svd::{SingularValues, Svd, SvdAlgorithm, SvdJob, SvdRef, SvdWorkspace};
pub use sylvester::{solve_lyapunov, solve_sylvester};
pub use tile_dag::{
    TileCaluFactors, TileCaluWorkspace, TileCholeskyWorkspace, TileDagWorkspace, TileQrFactors,
    TileQrWorkspace, tile_calu, tile_calu_in_place, tile_calu_solve_in_place, tile_cholesky,
    tile_cholesky_in_place, tile_cholesky_solve_in_place, tile_qr, tile_qr_apply_qh,
    tile_qr_form_q, tile_qr_in_place, tile_qr_solve_in_place,
};
pub use tsqr::{TsqrWorkspace, tsqr_f64, tsqr_f64_alloc, tsqr_f64_r_only};
#[cfg(feature = "verified")]
pub use verified::{
    VerifiedComplexDisk, VerifiedEigenpair, VerifiedGeneralSpectrum, VerifiedLinearSolution,
    VerifiedOptions, VerifiedSymmetricSpectrum, verify_eigenpair, verify_general_eigenvalues,
    verify_linear_system, verify_linear_system_interval, verify_linear_system_with_options,
    verify_symmetric_eigen,
};
