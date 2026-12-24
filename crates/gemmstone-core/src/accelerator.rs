//! Optional device coordination. A standalone driver has no time slicing by default.
use std::sync::OnceLock;
use std::time::Duration;

/// Scheduling lane priority.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JobPriority {
    /// Lane 0: Low-latency interactive requests (`< 15 ms` SLA).
    /// Checked first before every task pop; never routed to Efficiency cores.
    Interactive,
    /// Lane 1: Background throughput sweeps and batch solves.
    /// Dynamically stolen 1 chunk at a time; may enlist `ThroughputPool` E-cores when policy allows.
    #[default]
    Batch,
}

#[inline]
fn env_flag_truthy(key: &str) -> bool {
    std::env::var(key)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Returns `true` when `GEMMSTONE_DISABLE_METAL`, `LINALG_DISABLE_METAL`
/// or `EDA_DISABLE_METAL` explicitly disables GPU execution.
#[inline]
pub fn metal_disabled_by_env() -> bool {
    env_flag_truthy("GEMMSTONE_DISABLE_METAL")
        || env_flag_truthy("LINALG_DISABLE_METAL")
        || env_flag_truthy("EDA_DISABLE_METAL")
}

static METAL_UMA_PROBE: OnceLock<fn() -> bool> = OnceLock::new();

/// Register an optional runtime probe returning `true` when a Unified-Memory Metal GPU
/// device is active on the current host.
pub fn register_metal_uma_probe(probe: fn() -> bool) {
    let _ = METAL_UMA_PROBE.set(probe);
}

/// A registered runtime may veto offload after actual device discovery.
pub fn unified_memory_available() -> bool {
    METAL_UMA_PROBE.get().is_none_or(|probe| probe())
}

/// Host scheduling capabilities consumed by device backends.
pub trait DeviceScheduler: Sync {
    /// Priority assigned to the caller.
    fn priority(&self) -> JobPriority {
        JobPriority::Batch
    }
    /// Optional per-command-buffer budget.
    fn slice_budget(&self, _priority: JobPriority) -> Option<Duration> {
        None
    }
    /// Account for an unpartitioned submission.
    fn record_unchunked(&self) {}
    /// Account for one partition.
    fn record_slice(&self, _elapsed_us: u64) {}
    /// Optional inter-slice pacing.
    fn pace(&self, _priority: JobPriority, _elapsed: Duration) {}
    /// Whether a waiting worker may assist its host pool.
    fn in_parallel_scope(&self) -> bool {
        false
    }
    /// Attempt one unit of host work while waiting for the device.
    fn try_yield(&self) -> bool {
        false
    }
}
struct Unscheduled;
impl DeviceScheduler for Unscheduled {}
static HOST: OnceLock<&'static dyn DeviceScheduler> = OnceLock::new();
/// Install the host's default coordinator on first use.
pub fn register_device_scheduler(host: &'static dyn DeviceScheduler) {
    let _ = HOST.set(host);
}
/// Optional coordination for calls using the process default.
pub fn device_scheduler() -> &'static dyn DeviceScheduler {
    HOST.get().copied().unwrap_or(&Unscheduled)
}
