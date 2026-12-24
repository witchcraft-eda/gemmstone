//! Data-driven linear-algebra accelerator dispatch thresholds ([`AccelPolicy`]) calibrated from
//! empirical `FP32` `SME2`, supernode-width, and Unified-Memory `Metal` crossovers.
//!
//! Controls domain-neutral linear-algebra crossover cutoffs for:
//! - Ruiz-equilibrated `FP32 -> FP64` mixed-precision dense LU (`mixed_prec_real_min_dim`,
//!   `mixed_prec_complex_min_dim`),
//! - Supernodal `SME2` frontal sparse LU (`supernode_min_cols`),
//! - Unified-Memory `Metal` GPU sparse CSR `SpMV` / `PCG` / `AMG` (`metal_spmv_min_rows`).
//!
//! Thresholds use the first valid setting in `GEMMSTONE_*`, `LINALG_*`,
//! then `EDA_*` order. Any of the three prefixes can disable Metal.
//! - `GEMMSTONE_DISABLE_METAL=1` (alias `EDA_DISABLE_METAL=1`): disables all Metal GPU paths
//! - `GEMMSTONE_MIXED_PREC_MIN_DIM=<usize>` (alias `EDA_MIXED_PREC_MIN_DIM`)
//! - `GEMMSTONE_SUPERNODE_MIN_COLS=<usize>` (alias `EDA_SUPERNODE_MIN_COLS`)
//! - `GEMMSTONE_METAL_SPMV_MIN_ROWS=<usize>` (alias `EDA_METAL_RAIL_MIN_NODES`)
#![forbid(unsafe_code)]

use crate::topology::HardwareTopology;
use std::fmt;
use std::sync::OnceLock;

pub use gemmstone_core::accelerator::{metal_disabled_by_env, register_metal_uma_probe};

/// Data-driven dispatch thresholds for mixed-precision `SME2`, supernodal sparse LU,
/// and Unified-Memory `Metal` GPU sparse linear-algebra acceleration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccelPolicy {
    /// Minimum dense real matrix dimension `N` where equilibrated `FP32` factor + `FP64`
    /// iterative refinement beats pure `FP64` `Lu` while keeping `< 1e-15` backward error.
    pub mixed_prec_real_min_dim: usize,
    /// Minimum dense complex matrix dimension `N` where equilibrated `Complex<f32>` factor +
    /// `Complex<f64>` refinement beats pure `Complex<f64>` `Lu`.
    pub mixed_prec_complex_min_dim: usize,
    /// Minimum supernode column width `W` where frontal `SME2` `GEMM` beats scalar sparse scatter.
    pub supernode_min_cols: usize,
    /// Minimum sparse matrix row count to route CSR `SpMV` / `PCG` / `AMG` onto Unified-Memory `Metal`.
    pub metal_spmv_min_rows: usize,
    /// Whether Unified-Memory `Metal` GPU execution is available on this host.
    pub metal_available: bool,
    /// Whether the detected Metal GPU shares Unified Memory with the CPU.
    pub metal_unified_memory: bool,
    /// Calibrated empty `MTLCommandBuffer` dispatch floor in microseconds.
    pub metal_dispatch_floor_us: u32,
}

static HOST_ACCEL_POLICY: OnceLock<AccelPolicy> = OnceLock::new();

#[inline]
fn parse_env_usize(keys: [&str; 3]) -> Option<usize> {
    keys.into_iter()
        .find_map(|key| std::env::var(key).ok()?.trim().parse().ok())
}

impl AccelPolicy {
    /// Host [`AccelPolicy`] derived from [`HardwareTopology::detect`] without eagerly initializing
    /// `Metal.framework` (avoids ~`15–20 ms` cold GPU driver startup on small CPU-only runs).
    ///
    /// Actual Metal device availability and `GEMMSTONE_DISABLE_METAL=1` / `EDA_DISABLE_METAL=1`
    /// are checked lazily inside [`Self::is_metal_uma_ready`] and [`Self::use_metal_for_spmv`].
    #[inline]
    pub fn default_for_host() -> &'static Self {
        HOST_ACCEL_POLICY.get_or_init(|| {
            let topo = HardwareTopology::detect();
            let metal_capable_platform =
                cfg!(all(target_vendor = "apple", not(miri))) && !metal_disabled_by_env();
            Self::from_hardware(topo, metal_capable_platform, metal_capable_platform)
        })
    }

    /// Derive [`AccelPolicy`] from hardware topology and Metal capability, applying env overrides.
    pub fn from_hardware(
        topo: &HardwareTopology,
        metal_available: bool,
        metal_unified_memory: bool,
    ) -> Self {
        let mut policy = Self::from_hardware_base(topo, metal_available, metal_unified_memory);
        policy.apply_env_overrides();
        policy
    }

    /// Pure deterministic derivation from [`HardwareTopology`] and Metal availability.
    pub fn from_hardware_base(
        topo: &HardwareTopology,
        metal_available: bool,
        metal_unified_memory: bool,
    ) -> Self {
        let has_sme2 = topo.supports_sme_f64();
        let (mixed_prec_real_min_dim, mixed_prec_complex_min_dim) =
            if has_sme2 { (1024, 512) } else { (512, 256) };
        let supernode_min_cols = if has_sme2 { 16 } else { 12 };
        let (metal_spmv_min_rows, metal_dispatch_floor_us) =
            if metal_available && metal_unified_memory {
                (32_768, 20)
            } else {
                (usize::MAX, 0)
            };

        Self {
            mixed_prec_real_min_dim,
            mixed_prec_complex_min_dim,
            supernode_min_cols,
            metal_spmv_min_rows,
            metal_available: metal_available && metal_unified_memory,
            metal_unified_memory,
            metal_dispatch_floor_us,
        }
    }

    /// Apply the environment overrides documented in [`crate::accel_policy`].
    pub fn apply_env_overrides(&mut self) {
        if metal_disabled_by_env() {
            self.metal_available = false;
            self.metal_spmv_min_rows = usize::MAX;
        }
        if let Some(n) = parse_env_usize([
            "GEMMSTONE_MIXED_PREC_MIN_DIM",
            "LINALG_MIXED_PREC_MIN_DIM",
            "EDA_MIXED_PREC_MIN_DIM",
        ]) {
            self.mixed_prec_real_min_dim = n.max(1);
            self.mixed_prec_complex_min_dim = n.max(1);
        }
        if let Some(n) = parse_env_usize([
            "GEMMSTONE_SUPERNODE_MIN_COLS",
            "LINALG_SUPERNODE_MIN_COLS",
            "EDA_SUPERNODE_MIN_COLS",
        ]) {
            self.supernode_min_cols = n.max(2);
        }
        if let Some(n) = parse_env_usize([
            "GEMMSTONE_METAL_SPMV_MIN_ROWS",
            "LINALG_METAL_SPMV_MIN_ROWS",
            "EDA_METAL_RAIL_MIN_NODES",
        ]) {
            self.metal_spmv_min_rows = n.max(1);
        }
    }

    /// True if this policy enables Unified-Memory Metal acceleration, Metal is not disabled
    /// via `GEMMSTONE_DISABLE_METAL` / `EDA_DISABLE_METAL`, and any registered runtime UMA device
    /// probe reports readiness.
    #[inline]
    pub fn is_metal_uma_ready(&self) -> bool {
        self.metal_available
            && self.metal_unified_memory
            && !metal_disabled_by_env()
            && gemmstone_core::accelerator::unified_memory_available()
    }

    /// True if Unified-Memory Metal GPU should be used for a sparse CSR `SpMV` / `PCG` / `AMG`
    /// operator with `rows` rows.
    #[inline]
    pub fn use_metal_for_spmv(&self, rows: usize) -> bool {
        rows >= self.metal_spmv_min_rows && self.is_metal_uma_ready()
    }

    /// Human-readable one-line summary.
    pub fn summary_line(&self) -> String {
        format!(
            "mixed_prec_real_min={}, mixed_prec_complex_min={}, supernode_min_cols={}, metal_spmv_min_rows={}, metal_avail={} (uma={}, floor={}us)",
            self.mixed_prec_real_min_dim,
            self.mixed_prec_complex_min_dim,
            self.supernode_min_cols,
            self.metal_spmv_min_rows,
            self.metal_available,
            self.metal_unified_memory,
            self.metal_dispatch_floor_us,
        )
    }
}

impl fmt::Display for AccelPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accel_policy_disables_metal_when_unavailable_or_non_uma() {
        let topo = HardwareTopology::detect();
        let no_gpu = AccelPolicy::from_hardware_base(topo, false, false);
        assert!(!no_gpu.is_metal_uma_ready());
        assert!(!no_gpu.use_metal_for_spmv(1_000_000));

        let discrete_gpu = AccelPolicy::from_hardware_base(topo, true, false);
        assert!(!discrete_gpu.metal_available);
        assert!(!discrete_gpu.is_metal_uma_ready());
        assert!(!discrete_gpu.use_metal_for_spmv(1_000_000));

        let uma_gpu = AccelPolicy::from_hardware_base(topo, true, true);
        assert!(uma_gpu.metal_available);
        assert!(uma_gpu.metal_unified_memory);
        assert_eq!(uma_gpu.metal_spmv_min_rows, 32_768);
        assert!(!uma_gpu.use_metal_for_spmv(uma_gpu.metal_spmv_min_rows - 1));
        if uma_gpu.is_metal_uma_ready() {
            assert!(uma_gpu.use_metal_for_spmv(uma_gpu.metal_spmv_min_rows));
        }
    }

    #[test]
    fn accel_policy_gemmstone_env_overrides_subprocess() {
        if std::env::var("GEMMSTONE_ACCEL_ENV_CHILD").as_deref() == Ok("1") {
            let topo = HardwareTopology::detect();
            let p = AccelPolicy::from_hardware(topo, true, true);
            assert_eq!(p.mixed_prec_real_min_dim, 777);
            assert_eq!(p.mixed_prec_complex_min_dim, 777);
            assert_eq!(p.supernode_min_cols, 24);
            assert_eq!(p.metal_spmv_min_rows, 4096);
            assert!(!p.metal_available);
            assert!(!p.is_metal_uma_ready());
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(exe)
            .env("GEMMSTONE_ACCEL_ENV_CHILD", "1")
            .env("GEMMSTONE_MIXED_PREC_MIN_DIM", "777")
            .env("LINALG_MIXED_PREC_MIN_DIM", "120")
            .env_remove("GEMMSTONE_SUPERNODE_MIN_COLS")
            .env("LINALG_SUPERNODE_MIN_COLS", "24")
            .env("GEMMSTONE_METAL_SPMV_MIN_ROWS", "4096")
            .env("GEMMSTONE_DISABLE_METAL", "1")
            .args([
                "--exact",
                "accel_policy::tests::accel_policy_gemmstone_env_overrides_subprocess",
            ])
            .status()
            .expect("spawn child test");
        assert!(
            status.success(),
            "GEMMSTONE_* env override subprocess failed"
        );
    }
}
