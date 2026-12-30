#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod aca;
pub mod blr;
pub mod device_rsvd;
pub mod h2;
pub mod hmatrix;
pub mod hss;
pub mod nystrom;
pub mod nystrom_pcg;
pub mod rng;
pub mod rsvd;
pub mod sketch_ls;
mod util;

pub use aca::{AcaOptions, LowRankBlock, aca_plus, aca_plus_matrix};
pub use blr::{
    BlrBuilder, BlrDenseTile, BlrLowRankTile, BlrMatrix, BlrOptions, BlrStats, BlrTile,
    BlrTilePrecision, DEFAULT_BLR_TILE_SIZE, FP32_TILE_RATIO_THRESHOLD, blr_add_lowrank,
    classify_blr_tile_precision, f16_bits_to_f32, f32_to_f16_bits,
};
pub use device_rsvd::{
    DeviceRandomizedSvd, DownloadedSvdFactors, device_rsvd, device_rsvd_with_options,
};
pub use h2::{
    H2ClusterNode, H2ClusterTree, H2Matrix, H2MatvecWorkspace, H2Options, H2PrecondKind,
    H2PrecondOptions, H2Preconditioner, H2Stats,
};
pub use hmatrix::{Admissibility, ClusterNode, ClusterTree, HMatrix, HMatrixLu, HMatrixOptions};
pub use hss::HssMatrix;
pub use nystrom::{NystromApprox, NystromOptions, NystromPreconditioner};
pub use nystrom_pcg::{
    KernelLinOp, NystromFactor, NystromPcg, NystromPcgOptions, NystromPcgReport, nystrom_pcg_solve,
    nystrom_pcg_solve_op,
};
pub use rng::{DEFAULT_SEED, DeterministicRng};
pub use rsvd::{
    RandomizedSvd, RsvdOptions, randomized_range_finder, randomized_range_finder_op, rsvd,
    rsvd_with_options,
};
pub use sketch_ls::{
    BlendenpikSolver, KrylovLsMethod, LsrnSolver, SketchKind, SketchLsOptions, SketchLsReport,
    SketchLsWorkspace, SketchPreconditioner,
};

#[cfg(test)]
mod tests;
