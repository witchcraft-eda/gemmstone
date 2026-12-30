//! Strong-admissibility $O(N)$ $\mathcal{H}^2$-matrices with nested cluster bases, matrix-free
//! proxy-surface Interpolative Decomposition construction, lock-free parallel matvec
//! (`alloc_count == 0`), and hierarchical $\mathcal{H}^2$ preconditioners for Krylov solvers.
#![forbid(unsafe_code)]

mod basis;
mod cluster;
mod matrix;
mod precond;

pub use cluster::{H2ClusterNode, H2ClusterTree};
pub use matrix::{H2Matrix, H2MatvecWorkspace, H2Options, H2Stats};
pub use precond::{H2PrecondKind, H2PrecondOptions, H2Preconditioner};
