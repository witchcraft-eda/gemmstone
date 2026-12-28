//! Geometric cluster trees, admissibility rules, hierarchical matrices (`HMatrix`), and
//! approximate recursive block `H-LU` preconditioning (`HMatrixLu`).
#![forbid(unsafe_code)]

mod block;
mod cluster;
mod hlu;
mod matrix;

pub use cluster::{Admissibility, ClusterNode, ClusterTree};
pub use hlu::HMatrixLu;
pub use matrix::{HMatrix, HMatrixOptions};
