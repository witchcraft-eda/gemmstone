//! Sparse preconditioners (`ILU(0)`, `ILUT`, generic `IC(0)`, configurable `AMG`) and
//! mixed-precision PCG built on [`gemmstone_krylov::FlexibleCg`].
mod amg;
pub mod ams;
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
pub use ic0::{Ic0Options, Ic0Preconditioner, Ic0Workspace};
pub use ilu::{
    Ilu0Options, Ilu0Preconditioner, Ilu0Workspace, IlutOptions, IlutPreconditioner, IlutWorkspace,
};
pub use mixed_lu_precond::{MixedLuIrReport, MixedPrecisionLuOptions, MixedPrecisionLuPrecond};
pub use mixed_pcg::{MixedPcg, MixedPcgPreconditioner, MixedPcgWorkspace, PreparedMixedPcg};
pub use nonsym_amg::{NonsymAmgCycle, NonsymAmgOptions, NonsymAmgPreconditioner};
pub use ras::{RasOptions, RasPreconditioner};
pub use spd::equilibrate_spd_fp32;
pub use spd_solver::{SpdMethod, SpdSolveReport, SpdSolver, SpdSolverOptions};
pub use split_operator::{SplitOperator, SplitOperatorPrecond};
