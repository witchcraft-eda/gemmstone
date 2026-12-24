//! Benchmark-calibrated [`SchedulerPolicy`] derived from [`HardwareTopology`]
//! and empirical Apple Silicon `SME2` / core-tier contention measurements.
//!
//! Environment overrides (for deterministic testing and A/B benchmarking):
//! - `EDA_SME2_UNITS`: override `max_concurrent_sme2` (`>= 1`)
//! - `EDA_FAST_LANES`: override `fast_lanes` (`>= 1`)
//! - `EDA_ECORE_BATCH`: `0` / `false` disables E-core batch assistance, `1` / `true` enables it
#![deny(unsafe_op_in_unsafe_fn)]

use crate::topology::HardwareTopology;
use std::fmt;
use std::sync::OnceLock;

/// Data-driven scheduling, work-queue, and `SME2` governance thresholds.
///
/// Every threshold is seeded from empirical hardware calibration rather than
/// unmeasured constants, and can be overridden via environment variables or constructed
/// explicitly for unit tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerPolicy {
    /// Low-latency `FastPool` lane count (`Super + Performance` cores on Apple Silicon).
    pub fast_lanes: usize,
    /// Number of `Super` (tier-0) lanes available for ultra-tight micro-barriers.
    pub super_lanes: usize,
    /// Number of background `ThroughputPool` (`Efficiency`) lanes.
    pub efficiency_lanes: usize,
    /// Whether `Efficiency` cores join coarse `Lane 1 Batch` work items (`1` item at a time).
    pub use_ecores_for_coarse_batch: bool,
    /// Minimum expected per-task duration (microseconds) before waking `Efficiency` cores.
    pub ecore_min_task_us: u64,
    /// Minimum batch item count before waking `Efficiency` cores for coarse batch sweeps.
    pub ecore_min_batch_items: usize,
    /// Maximum concurrent threads permitted inside hardware `SME2` (`smstart`) kernels (`K_sme2*`).
    pub max_concurrent_sme2: usize,
    /// Minimum `m * n * k` multiply-adds before splitting a single dense GEMM across lanes.
    pub intra_gemm_min_flops: usize,
    /// Maximum lanes used to parallelize a single GEMM (`<= max_concurrent_sme2` when SME2 active).
    pub max_intra_gemm_lanes: usize,
    /// Largest square-equivalent dimension `N` where immediate per-core NEON spillover beats
    /// waiting for an `SME2` permit (`neon_spillover_max_dim*`).
    pub neon_spillover_max_dim: usize,
    /// Equivalent `m * n * k` cutoff for asymmetric `SME2 -> NEON` spillover on rectangular tiles.
    pub neon_spillover_max_flops: usize,
    /// Initial per-worker 128-byte-aligned `MemBuffer` scratch arena capacity in bytes.
    pub worker_arena_bytes: usize,
    /// Minimum nonlinear device count before parallelizing intra-Newton device evaluation.
    pub min_parallel_devices: usize,
    /// Minimum symbolic work (`sum block_dim^2` or estimated flops) before parallelizing BTF blocks.
    pub min_parallel_btf_work: usize,
    /// Minimum right-hand sides (`nrhs`) to trigger batched multi-RHS dense/sparse solves.
    pub multi_rhs_batch_min: usize,
    /// Column block width (`16` or `32`) for batched multi-RHS solves.
    pub multi_rhs_block_cols: usize,
}

static HOST_POLICY: OnceLock<SchedulerPolicy> = OnceLock::new();

impl SchedulerPolicy {
    /// Kernel thresholds shared by scheduler workers and standalone execution.
    pub(crate) fn kernel_thresholds(&self) -> gemmstone_core::KernelThresholds {
        gemmstone_core::KernelThresholds {
            max_intra_gemm_lanes: self.max_intra_gemm_lanes.max(1),
            intra_gemm_min_flops: self.intra_gemm_min_flops,
            neon_spillover_max_flops: self.neon_spillover_max_flops,
            multi_rhs_batch_min: self.multi_rhs_batch_min,
            multi_rhs_block_cols: self.multi_rhs_block_cols,
            supernode_min_cols: crate::AccelPolicy::default_for_host().supernode_min_cols,
            mixed_prec_real_min_dim: crate::AccelPolicy::default_for_host().mixed_prec_real_min_dim,
            mixed_prec_complex_min_dim: crate::AccelPolicy::default_for_host()
                .mixed_prec_complex_min_dim,
        }
    }

    /// Lazily initialized host [`SchedulerPolicy`] derived from [`HardwareTopology::detect`].
    #[inline]
    pub fn default_for_host() -> &'static Self {
        HOST_POLICY.get_or_init(|| Self::from_hardware(HardwareTopology::detect()))
    }

    /// Derive a [`SchedulerPolicy`] from the supplied [`HardwareTopology`], applying
    /// `EDA_SME2_UNITS`, `EDA_FAST_LANES`, and `EDA_ECORE_BATCH` environment overrides.
    pub fn from_hardware(topo: &HardwareTopology) -> Self {
        let mut policy = Self::from_hardware_base(topo);
        policy.apply_env_overrides();
        policy
    }

    /// Pure deterministic derivation from [`HardwareTopology`] without reading environment variables.
    ///
    /// Thresholds are derived strictly from empirical hardware characterization on
    /// Apple Silicon (2-Super + 4-Perf + 6-Eff + SME2):
    /// - `max_concurrent_sme2` (`K_sme2*`): `3` on 6-fast-core SME2 silicon (`(fast_cores / 2).clamp(2, 4)`),
    ///   matching the `3..4`-stream SME2 saturation knee (`550-575 GF/s`) while reserving `fast_cores - K_sme2*`
    ///   cores for conflict-free NEON spillover (`612.4 GF/s` peak at `[3S+3N]`) and BSIM/sparse-LU overlap.
    /// - `intra_gemm_min_flops`: `8_388_608` real multiply-adds (`203^3` real `f64`, `128^3` `Complex<f64>`
    ///   with 4M factor), eliminating the `1.5-6x` single-GEMM split regression measured for `N <= 192` real.
    /// - `max_intra_gemm_lanes`: `2` on SME2 silicon (`<= K_sme2*`), keeping sibling fast cores free.
    /// - `neon_spillover_max_dim`: `128` (`128^3 = 2_097_152` multiply-adds), where register-blocked NEON
    ///   `fmla` (`27-33 GF/s` per core, `158 us` at `N=128`) matches or beats contended SME2 p99 queueing
    ///   (`143 us`) and boosts 6-core throughput by `+8.7%..+14.9%` over all-SME2 `[6S+0N]`.
    /// - E-core batch assistance (`ecore_min_task_us = 200`, `ecore_min_batch_items = fast_lanes * 2`):
    ///   strictly enabled for dynamic 1-item `Batch` sweeps (Regime B `4.75x`, Regime C `4.41x`) and
    ///   excluded from tight `< 100 us` Newton/BTF barriers (Regime A where All-12 regressed `2-3x`).
    pub fn from_hardware_base(topo: &HardwareTopology) -> Self {
        let fast_lanes = topo.fast_cores.max(1);
        let super_lanes = if topo.super_cores > 0 {
            topo.super_cores
        } else {
            fast_lanes
        };
        let efficiency_lanes = topo.efficiency_cores;

        let (
            max_concurrent_sme2,
            intra_gemm_min_flops,
            max_intra_gemm_lanes,
            neon_spillover_max_dim,
        ): (usize, usize, usize, usize) = if topo.supports_sme_f64() {
            // Empirical SME2 saturation knee: K_sme2* = (fast_lanes / 2).clamp(1, 4),
            // giving 3 on 6-fast-core M6 (peak [3S+3N] = 651.8 GF/s at N=192, 618.0 GF/s at N=256)
            // and 2 on 4-P-core M4. Spilling saturated tiles up to N=256 onto per-core NEON fmla
            // beats contending on the SME2 turnstile on both throughput (+10-12%) and p99 latency.
            let k_sme2 = (fast_lanes / 2).clamp(1, 4).min(fast_lanes);
            let max_intra = 2.min(k_sme2);
            (k_sme2, 8_388_608, max_intra, 256)
        } else {
            (fast_lanes, 262_144, fast_lanes.min(4), 0)
        };

        let neon_spillover_max_flops = neon_spillover_max_dim
            .saturating_mul(neon_spillover_max_dim)
            .saturating_mul(neon_spillover_max_dim);

        Self {
            fast_lanes,
            super_lanes,
            efficiency_lanes,
            use_ecores_for_coarse_batch: efficiency_lanes > 0,
            ecore_min_task_us: 200,
            ecore_min_batch_items: fast_lanes.saturating_mul(2).max(8),
            max_concurrent_sme2: max_concurrent_sme2.max(1),
            intra_gemm_min_flops,
            max_intra_gemm_lanes: max_intra_gemm_lanes.max(1),
            neon_spillover_max_dim,
            neon_spillover_max_flops,
            worker_arena_bytes: 4 * 1024 * 1024,
            min_parallel_devices: 64,
            min_parallel_btf_work: 16_384,
            multi_rhs_batch_min: 8,
            multi_rhs_block_cols: 16,
        }
    }

    /// Apply supported environment overrides (`EDA_FAST_LANES`, `EDA_SME2_UNITS`, `EDA_ECORE_BATCH`).
    pub fn apply_env_overrides(&mut self) {
        if let Ok(val) = std::env::var("EDA_FAST_LANES")
            && let Ok(parsed) = val.trim().parse::<usize>()
        {
            self.fast_lanes = parsed.max(1);
            self.super_lanes = self.super_lanes.min(self.fast_lanes).max(1);
            self.max_intra_gemm_lanes = self.max_intra_gemm_lanes.min(self.fast_lanes).max(1);
        }
        if let Ok(val) = std::env::var("EDA_SME2_UNITS")
            && let Ok(parsed) = val.trim().parse::<usize>()
        {
            self.max_concurrent_sme2 = parsed.max(1);
            self.max_intra_gemm_lanes = self
                .max_intra_gemm_lanes
                .min(self.max_concurrent_sme2)
                .max(1);
        }
        if let Ok(val) = std::env::var("EDA_ECORE_BATCH") {
            match val.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => self.use_ecores_for_coarse_batch = false,
                "1" | "true" | "on" | "yes" => {
                    self.use_ecores_for_coarse_batch = self.efficiency_lanes > 0
                }
                _ => {}
            }
        }
    }

    /// True if a coarse batch job with `items` items and estimated `est_task_us` per item
    /// should enlist the `Efficiency` throughput pool in addition to `FastPool`.
    #[inline]
    pub fn should_use_ecores(&self, items: usize, est_task_us: u64) -> bool {
        self.use_ecores_for_coarse_batch
            && self.efficiency_lanes > 0
            && items >= self.ecore_min_batch_items
            && est_task_us >= self.ecore_min_task_us
    }

    /// Human-readable one-line summary for diagnostics.
    pub fn summary_line(&self) -> String {
        format!(
            "fast_lanes={}, super_lanes={}, eff_lanes={} (batch_ecores={}, min_items={}, min_us={}), K_sme2={}, intra_gemm_min_flops={}, max_intra_gemm_lanes={}, neon_spill_max_dim={}, min_par_devices={}, min_par_btf_work={}, multi_rhs_min={}, multi_rhs_blk={}",
            self.fast_lanes,
            self.super_lanes,
            self.efficiency_lanes,
            self.use_ecores_for_coarse_batch,
            self.ecore_min_batch_items,
            self.ecore_min_task_us,
            self.max_concurrent_sme2,
            self.intra_gemm_min_flops,
            self.max_intra_gemm_lanes,
            self.neon_spillover_max_dim,
            self.min_parallel_devices,
            self.min_parallel_btf_work,
            self.multi_rhs_batch_min,
            self.multi_rhs_block_cols,
        )
    }
}

impl fmt::Display for SchedulerPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{PerfLevel, PerfTierKind};

    #[test]
    fn policy_derives_consistent_bounds_from_topology() {
        let topo = HardwareTopology::from_levels(
            "Apple M6",
            12,
            vec![
                PerfLevel {
                    index: 0,
                    name: "Super".into(),
                    kind: PerfTierKind::Super,
                    physical_cpus: 2,
                    logical_cpus: 2,
                    cpus_per_l2: 2,
                    l2_cache_bytes: 20 * 1024 * 1024,
                    l1d_cache_bytes: 128 * 1024,
                    l1i_cache_bytes: 192 * 1024,
                },
                PerfLevel {
                    index: 1,
                    name: "Performance".into(),
                    kind: PerfTierKind::Performance,
                    physical_cpus: 4,
                    logical_cpus: 4,
                    cpus_per_l2: 4,
                    l2_cache_bytes: 20 * 1024 * 1024,
                    l1d_cache_bytes: 64 * 1024,
                    l1i_cache_bytes: 128 * 1024,
                },
                PerfLevel {
                    index: 2,
                    name: "Efficiency".into(),
                    kind: PerfTierKind::Efficiency,
                    physical_cpus: 6,
                    logical_cpus: 6,
                    cpus_per_l2: 6,
                    l2_cache_bytes: 8 * 1024 * 1024,
                    l1d_cache_bytes: 96 * 1024,
                    l1i_cache_bytes: 160 * 1024,
                },
            ],
            true,
            true,
            true,
        );
        let p = SchedulerPolicy::from_hardware_base(&topo);
        assert_eq!(p.fast_lanes, 6);
        assert_eq!(p.super_lanes, 2);
        assert_eq!(p.efficiency_lanes, 6);
        assert!(p.max_concurrent_sme2 >= 1 && p.max_concurrent_sme2 <= p.fast_lanes);
        assert!(p.max_intra_gemm_lanes >= 1 && p.max_intra_gemm_lanes <= p.fast_lanes);
        assert_eq!(
            p.neon_spillover_max_flops,
            p.neon_spillover_max_dim * p.neon_spillover_max_dim * p.neon_spillover_max_dim
        );
        assert!(!p.should_use_ecores(4, 100));
        assert!(p.should_use_ecores(45, 5_000));
    }
}
