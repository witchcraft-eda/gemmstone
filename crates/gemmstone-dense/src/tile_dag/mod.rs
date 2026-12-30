//! Dynamic critical-path wave-free Tile-DAG dense factorizations over Morton Z-order
//! [`TileMat<T>`](gemmstone_matrix::TileMat) storage.
//!
//! Unlike bulk-synchronous step-barrier blocked factorizations, every tile task (`POTRF`, `TRSM`,
//! `HERK`, `GEMM`, `GEQRT`, `TSQRT`, `LARFB`, `SSRFB`, and CALU tournament pivoting) is driven
//! by atomic dependency counters and a critical-path priority ready queue over
//! [`Executor`](gemmstone_core::Executor),
//! allowing diagonal panel lookahead to overlap seamlessly with trailing updates with zero
//! `unsafe` code and zero warm-loop heap allocations.

mod calu;
mod cholesky;
mod qr;
mod scheduler;

pub use calu::{
    TileCaluFactors, TileCaluWorkspace, tile_calu, tile_calu_in_place, tile_calu_solve_in_place,
};
pub use cholesky::{
    TileCholeskyWorkspace, tile_cholesky, tile_cholesky_in_place, tile_cholesky_solve_in_place,
};
pub use qr::{
    TileQrFactors, TileQrWorkspace, tile_qr, tile_qr_apply_qh, tile_qr_form_q, tile_qr_in_place,
    tile_qr_solve_in_place,
};
pub use scheduler::TileDagWorkspace;
