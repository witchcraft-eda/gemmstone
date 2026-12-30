//! Sparse preconditioners (`ILU(0)`, `ILUT`, generic `IC(0)`, configurable `AMG`,
//! `Block SA-AMG`, general `k × k` `FieldSplit`, 2-level `GenEO-RAS`, `BDDC`) and
//! mixed-precision PCG built on [`gemmstone_krylov::FlexibleCg`].
mod amg;
pub mod ams;
pub mod bddc;
pub mod block_sa_amg;
pub mod field_split;
#[cfg(feature = "dense")]
pub mod geneo_ras;
mod ic0;
mod ilu;
mod mixed_lu_precond;
mod mixed_pcg;
pub mod nonsym_amg;
pub mod ras;
mod spd;
mod spd_solver;
mod split_operator;

pub use amg::{AmgLevel, AmgOptions, AmgPreconditioner};
pub use ams::{AmsCycle, AmsOptions, AmsPreconditioner, AmsStats};
pub use bddc::{BddcMode, BddcOptions, BddcPreconditioner, BddcSubdomain};
pub use block_sa_amg::{
    BlockSaAmgCycle, BlockSaAmgLevel, BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother,
    rigid_body_modes_2d, rigid_body_modes_3d,
};
pub use field_split::{
    FieldSolverKind, FieldSplitMode, FieldSplitOptions, FieldSplitPreconditioner, FieldSplitSpec,
    PcdOperators, SchurApprox, SchurFactorType,
};
#[cfg(feature = "dense")]
pub use geneo_ras::{GeneoMode, GeneoRasOptions, GeneoRasPreconditioner};
pub use ic0::{Ic0Options, Ic0Preconditioner, Ic0Workspace};
pub use ilu::{
    Ilu0Options, Ilu0Preconditioner, Ilu0Workspace, IlutOptions, IlutPreconditioner, IlutWorkspace,
};
pub use mixed_lu_precond::{MixedLuIrReport, MixedPrecisionLuOptions, MixedPrecisionLuPrecond};
pub use mixed_pcg::{MixedPcg, MixedPcgPreconditioner, MixedPcgWorkspace, PreparedMixedPcg};
pub use nonsym_amg::{NonsymAmgCycle, NonsymAmgOptions, NonsymAmgPreconditioner};
pub use ras::{RasOptions, RasPartitioner, RasPreconditioner};
pub use spd::equilibrate_spd_fp32;
pub use spd_solver::{SpdMethod, SpdSolveReport, SpdSolver, SpdSolverOptions};
pub use split_operator::{SplitOperator, SplitOperatorPrecond};
