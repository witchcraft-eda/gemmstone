#![doc = include_str!("../README.md")]

pub mod accel_policy;
pub mod arbiter;
mod partition;
pub mod policy;
pub mod pool;
pub mod scheduler;
pub mod sme2;
pub mod topology;

pub use accel_policy::{AccelPolicy, metal_disabled_by_env, register_metal_uma_probe};
pub use arbiter::{
    ArbiterMode, ArbiterStatsSnapshot, DEFAULT_INTERACTIVE_LEASE_TTL_MS,
    DEFAULT_METAL_SLICE_BUDGET_US, DEFAULT_METAL_SLICE_PACE_US, HardwareArbiter, InteractiveLease,
    InteractiveLeaseGuard,
};
pub use gemmstone_core::{
    Executor, Fission, LANE_ALIGN, MemBuffer, MemStack, ParallelBackend, StackReq,
    fission_scratch_req_for_lanes,
};
pub use policy::SchedulerPolicy;
pub use pool::{PoolPartition, ThreadPool, recommended_performance_lanes};
pub use scheduler::{
    CachePadded, CancelPolicy, CancelToken, Cancelled, Dispatch, DispatchOptions, GenerationEpoch,
    JobPriority, LaneDispatch, MapCancel, NoCancel, SchedulerPartition, SchedulerStatsSnapshot,
    TaskContext, WorkScheduler, current_ambient_cancel, current_ambient_priority, current_lane_cap,
    global_lane_cap, is_ambient_cancelled, is_in_parallel_scope, set_global_lane_cap,
    try_yield_one_pending_task, with_ambient_context, with_lane_cap, with_serial_scope,
};
pub use sme2::{Sme2Governor, Sme2Permit, Sme2StatsSnapshot};
pub use topology::{HardwareTopology, PerfLevel, PerfTierKind, ThreadQos, set_current_thread_qos};
