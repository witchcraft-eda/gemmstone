//! Mixed-precision preconditioned conjugate gradients for SPD systems.
//!
//! The outer iteration computes the diagonal scaling `S = D^(-1/2)` in
//! double precision, where `D` is the diagonal of `A`. The inner solver
//! applies an FP32 preconditioner to the scaled system `S A S`, whose
//! diagonal is one in exact arithmetic. Available preconditioners include
//! incomplete Cholesky, algebraic multigrid, and custom CPU or GPU callbacks.
//! The search direction, solution, and periodic residual checks use FP64.

mod amg;
mod coarsening;
mod csr;
mod ic0;
mod scaling;
mod solver;

pub use amg::{AmgLevel, AmgScratch, Fp32AmgPreconditioner};
pub use csr::Fp32Csr;
pub use ic0::Fp32Ic0Preconditioner;
pub use solver::{MixedPcg, MixedPcgPreconditioner, MixedPcgWorkspace, PreparedMixedPcg};

use gemmstone_core::SolveError;

fn check_vectors(n: usize, input: usize, output: usize) -> Result<(), SolveError> {
    for len in [input, output] {
        if len != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (len, 1),
            });
        }
    }

    Ok(())
}
