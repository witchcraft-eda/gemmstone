//! Comprehensive dense solver verification across `f32`, `f64`, `Complex<f32>`, `Complex<f64>`:
//! - All 12 `trsm` variants (Left/Right × Lower/Upper × NoTrans/Trans/ConjTrans × Unit/NonUnit)
//! - Blocked vs unblocked LU, Cholesky (Lower/Upper), and Householder QR across odd sizes
//!   (0, 1, 2, 7, 31, 32, 65, 130, 257) and non-standard strides (row/col/padded/transposed/negative)
//! - Ported `solver_range` numerical edge cases (subnormal grid, `MAX/4` + `from_bits(1)`,
//!   singular, non-finite, ill-conditioned, normalized-RHS retry, iterative refinement)

mod common;
mod field_suite;
mod range_and_refinement;
mod spectral_and_edge_cases;
