//! Eigenvalue, Schur, QZ, Sylvester, Riccati, and singular value decompositions.
mod bdcsvd;
pub mod eigen;
mod hermitian_dc;
pub mod hermitian_eigen;
pub mod jacobi_svd;
pub mod mrrr;
pub mod qz;
pub mod riccati;
pub mod schur;
pub mod schur_aed;
pub mod svd;
pub mod sylvester;

pub use eigen::{Eigen, GeneralizedEigen};
pub use hermitian_eigen::{GeneralizedHermitianEigen, HermitianEigen, HermitianEigenAlgorithm};
pub use jacobi_svd::{JacobiSvd, JacobiSvdOptions};
pub use mrrr::{EigenRange, MrrrOptions};
pub use qz::{GeneralizedSchur, PencilBalance, Qz, QzOptions, balance_pencil};
pub use riccati::{care_residual, dare_residual, solve_care, solve_dare};
pub use schur::{Schur, SchurAlgorithm};
pub use schur_aed::{BalanceJob, MatrixBalance, balance_matrix, unbalance_eigenvectors};
pub use svd::{SingularValues, Svd, SvdAlgorithm, SvdJob};
pub use sylvester::{solve_lyapunov, solve_sylvester};
