//! Eigenvalue, Schur, QZ, Sylvester, Riccati, and singular value decompositions.
pub mod eigen;
pub mod hermitian_eigen;
pub mod qz;
pub mod riccati;
pub mod schur;
pub mod svd;
pub mod sylvester;

pub use eigen::{Eigen, GeneralizedEigen};
pub use hermitian_eigen::{GeneralizedHermitianEigen, HermitianEigen};
pub use qz::{GeneralizedSchur, PencilBalance, Qz, QzOptions, balance_pencil};
pub use riccati::{care_residual, dare_residual, solve_care, solve_dare};
pub use schur::Schur;
pub use svd::{SingularValues, Svd, SvdJob};
pub use sylvester::{solve_lyapunov, solve_sylvester};
