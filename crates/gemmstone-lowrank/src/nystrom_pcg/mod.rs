//! Frangella–Tropp–Udell (2023) Randomized Nyström Preconditioned Conjugate Gradient
//! (`NystromPcg`) for large-scale regularized SPD/HPD kernel and Gaussian Process linear systems
//! `(K + μ I) x = y`.
//!
//! Given a Hermitian positive semidefinite (PSD) matrix or matrix-free linear operator
//! `K ∈ F^{n × n}` and ridge regularization `μ > 0`, a stabilized rank-`ℓ` randomized Nyström
//! approximation `K̂_ℓ = U Λ̂ Uᴴ` (with descending eigenvalues `λ̂_1 >= ... >= λ̂_r >= 0`) induces
//! the Frangella–Tropp–Udell shifted preconditioner:
//!
//! ```text
//! P   = (λ̂_ℓ + μ)⁻¹ U (Λ̂ + μ I) Uᴴ + (I - U Uᴴ)
//! P⁻¹ = (λ̂_ℓ + μ) U (Λ̂ + μ I)⁻¹ Uᴴ + (I - U Uᴴ)
//!     = I - U diag((λ̂_i - λ̂_ℓ) / (λ̂_i + μ)) Uᴴ
//! ```
//!
//! Unlike unscaled Woodbury preconditioning, `P⁻¹` has unit spectral norm regardless of how small
//! `μ` is, and clusters the preconditioned spectrum around `[1, 1 + λ_{ℓ+1} / μ]`. When
//! `adaptive_rank_doubling` is enabled (Algorithm 3 of Frangella–Tropp–Udell 2023), the sketch
//! rank `ℓ` doubles incrementally up to `max_sketch_rank` (reusing all previously sketched columns
//! of `K Ω`) whenever `λ̂_ℓ / μ > max_tail_ratio`.
//!
//! Internally, sketching uses executor-parallel BLAS-3 GEMM (`gemm_conj`) or `LinOp::apply_block`,
//! tall-skinny factorizations use shifted-CholeskyQR2 with automatic Householder QR fallback, and
//! preconditioner application uses Kahan–Parlett re-orthogonalized direct projection to preserve
//! Hermitian positive definiteness even at extreme `λ_1 / μ` ratios.
#![forbid(unsafe_code)]

mod factor;
mod kernel_op;
mod ops;
mod options;
mod sketch;
mod solver;

pub use factor::NystromFactor;
pub use kernel_op::KernelLinOp;
pub use options::{NystromPcgOptions, NystromPcgReport};
pub use solver::{NystromPcg, nystrom_pcg_solve, nystrom_pcg_solve_op};
