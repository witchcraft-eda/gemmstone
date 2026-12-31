//! Out-of-core NVMe-streamed sparse direct solvers with strict [`cauldrun_core::MemoryBudget`]
//! governance and overlapped asynchronous block I/O.
//!
//! When the dense supernodal or sparse triangular factors of a large 3D mesh or circuit matrix
//! exceed available RAM, the solvers in this module stream completed factor panels through an
//! aligned temporary scratch file via [`OocFactorStore`]:
//!
//! - [`OocFactorStore`]: Block-aligned NVMe scratch pager with LRU eviction, pinned-panel
//!   reference counting, cooperative [`cauldrun_core::MemoryBudget`] enforcement, overlapped
//!   background read/write I/O, and guaranteed RAII scratch file deletion on [`Drop`].
//! - [`OocCholesky`]: Out-of-core left-looking supernodal (and simplicial fallback) Cholesky
//!   solver (`P A Pᵀ = L Lᴴ`) for real and complex Hermitian positive-definite matrices.
//! - [`OocLu`]: Out-of-core BTF + panel-streamed Gilbert–Peierls partial-pivoted sparse LU
//!   solver (`P_r A P_c = L U`) supporting `NoTrans`, `Trans`, and `ConjTrans` solves.
#![forbid(unsafe_code)]

pub mod cholesky;
mod cholesky_rl;
pub mod lu;
pub mod paged;
pub mod pager;

pub use cauldrun_scheduler::ooc::{OocPageId, OocPagerStats};
pub use cholesky::OocCholesky;
pub use lu::OocLu;
pub use paged::OocPagedStore;
pub use pager::{BudgetGuard, OocFactorStore, OocOptions, OocScalar, OocTelemetry, PinnedBlock};
