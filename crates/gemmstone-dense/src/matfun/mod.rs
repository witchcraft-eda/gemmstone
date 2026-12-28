//! Matrix functions (`sqrtm`, `logm`, `signm`, `powm`, `powm_int`) over real and complex dense
//! matrices (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
//!
//! - [`sqrtm`] / [`SqrtmWorkspace`]: principal matrix square root via Higham's Schur–Björck–
//!   Hammarling algorithm over [`Schur`](crate::Schur).
//! - [`logm`] / [`LogmWorkspace`]: principal matrix logarithm via Higham's Schur inverse
//!   scaling-and-squaring paired with `m`-point Gauss–Legendre `[m/m]` Padé partial fractions.
//! - [`signm`]: matrix sign function via determinantal-scaled Newton iteration with a final
//!   unscaled polish step.
//! - [`powm`] / [`powm_int`]: arbitrary real matrix powers (`exp(p * log(A))` with exact fast
//!   paths) and integer powers via binary exponentiation.
#![forbid(unsafe_code)]

mod logm;
mod powm;
mod signm;
mod sqrtm;

#[cfg(test)]
mod tests;

pub use logm::{LogmWorkspace, logm, logm_into, logm_scratch_req};
pub use powm::{powm, powm_int};
pub use signm::{signm, signm_into, signm_scratch_req};
pub use sqrtm::{SqrtmWorkspace, sqrtm, sqrtm_into, sqrtm_scratch_req};

use crate::error::SolveError;
use alloc::vec::Vec;
use gemmstone_core::{KernelScalar, MatrixView};

pub(super) fn collect_schur_blocks<T: KernelScalar>(
    t: MatrixView<'_, T>,
    blocks: &mut Vec<(usize, usize)>,
) -> Result<(), SolveError> {
    let n = t.nrows();
    crate::owned::reserve(blocks, n)?;
    blocks.clear();

    let mut i = 0usize;

    while i < n {
        if T::IS_REAL && i + 1 < n && t[(i + 1, i)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }

    Ok(())
}

pub(super) fn check_finite_result<T: KernelScalar>(
    mat: MatrixView<'_, T>,
) -> Result<(), SolveError> {
    for &val in mat.iter() {
        if !val.is_finite() {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}
