//! Data-driven linear-algebra accelerator dispatch thresholds ([`AccelPolicy`]) calibrated from
//! empirical `FP32` `SME2`, supernode-width, Morton Tile-DAG, AMD Zen 5 / RDNA 4, and
//! Unified-Memory `Metal` crossovers, with direct integration into `cauldrun_core`'s
//! [`HardwareWisdom`] and [`HeterogeneousSplitter`].
//!
//! Controls linear-algebra crossover cutoffs for:
//! - Ruiz-equilibrated `FP32 -> FP64` mixed-precision dense LU (`mixed_prec_real_min_dim`,
//!   `mixed_prec_complex_min_dim`),
//! - Supernodal `SME2` / AVX-512 frontal sparse LU (`supernode_min_cols`),
//! - Morton Z-order wave-free Tile-DAG dense factorizations (`tile_dag_min_dim`, `tile_size_f64`,
//!   `tile_size_f32`),
//! - Unified-Memory `Metal` GPU sparse CSR / SELL-C-σ `SpMV` / `PCG` / `AMG`
//!   (`metal_spmv_min_rows`),
//! - Discrete AMD RDNA 4 / ROCm HIP GPU sparse dispatch (`hip_spmv_min_rows`,
//!   `gpu_crossover_flops`, `cpu_gpu_split_bps`).
//!
//! Supported environment overrides:
//! - `CAULDRUN_DISABLE_METAL=1`: disables all Metal GPU paths
//! - `GEMMSTONE_MIXED_PREC_MIN_DIM=<usize>`
//! - `GEMMSTONE_SUPERNODE_MIN_COLS=<usize>`
//! - `GEMMSTONE_METAL_SPMV_MIN_ROWS=<usize>`
//! - `GEMMSTONE_HIP_SPMV_MIN_ROWS=<usize>`
//! - `GEMMSTONE_TILE_DAG_MIN_DIM=<usize>`
//! - `GEMMSTONE_TILE_SIZE_F64=<usize>`
#![forbid(unsafe_code)]

use cauldrun_core::compute::{HeterogeneousProfile, HeterogeneousSplitter, MemoryArchitecture};
use cauldrun_core::wisdom::HardwareWisdom;
use cauldrun_core::{metal_disabled_by_env, unified_memory_available};
use cauldrun_scheduler::HardwareTopology;
use std::fmt;
use std::sync::OnceLock;

/// Data-driven dispatch thresholds for mixed-precision `SME2`, supernodal sparse LU, Morton
/// Tile-DAG dense factorizations, Unified-Memory `Metal` GPU, and discrete RDNA 4 / HIP GPU
/// linear-algebra acceleration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccelPolicy {
    /// Minimum dense real matrix dimension `N` where equilibrated `FP32` factor + `FP64`
    /// iterative refinement beats pure `FP64` `Lu` while keeping `< 1e-15` backward error.
    pub mixed_prec_real_min_dim: usize,
    /// Minimum dense complex matrix dimension `N` where equilibrated `Complex<f32>` factor +
    /// `Complex<f64>` refinement beats pure `Complex<f64>` `Lu`.
    pub mixed_prec_complex_min_dim: usize,
    /// Minimum supernode column width `W` where frontal `SME2` / AVX-512 `GEMM` beats scalar
    /// sparse scatter.
    pub supernode_min_cols: usize,
    /// Minimum sparse matrix row count to route CSR / SELL-C-σ `SpMV` / `PCG` / `AMG` onto
    /// Unified-Memory `Metal`.
    pub metal_spmv_min_rows: usize,
    /// Whether Unified-Memory `Metal` GPU execution is available on this host.
    pub metal_available: bool,
    /// Whether the detected Metal GPU shares Unified Memory with the CPU.
    pub metal_unified_memory: bool,
    /// Calibrated empty `MTLCommandBuffer` dispatch floor in microseconds.
    pub metal_dispatch_floor_us: u32,
    /// Minimum dense matrix dimension `N` to prefer wave-free Morton `TileMat` DAG factorizations
    /// (`tile_cholesky`, `tile_qr`, `tile_calu`) on multi-core executors.
    pub tile_dag_min_dim: usize,
    /// Cache-tuned Morton square tile dimension for `f64` matrices (Apple Silicon 128B cache lines
    /// and Zen 5 1 MiB L2 / 3D V-Cache default to `128`).
    pub tile_size_f64: usize,
    /// Cache-tuned Morton square tile dimension for `f32` matrices.
    pub tile_size_f32: usize,
    /// Minimum sparse row count to route CSR / SELL-C-σ `SpMV` / Krylov onto a discrete AMD RDNA 4
    /// / ROCm HIP GPU (`usize::MAX` when no HIP GPU is enabled).
    pub hip_spmv_min_rows: usize,
    /// Calibrated FLOP crossover threshold above which GPU dispatch beats CPU SIMD/SME2.
    pub gpu_crossover_flops: u64,
    /// Default GPU work fraction in basis points (`0..=10_000`, e.g., `7500` = 75% GPU / 25% CPU)
    /// for CPU+GPU heterogeneous splitting.
    pub cpu_gpu_split_bps: u16,
}

static HOST_ACCEL_POLICY: OnceLock<AccelPolicy> = OnceLock::new();

#[inline]
fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.trim().parse().ok()
}

#[inline]
fn is_zen5_class(topo: &HardwareTopology) -> bool {
    let brand = topo.cpu_brand.to_ascii_lowercase();
    let is_amd = brand.contains("amd") || brand.contains("ryzen") || brand.contains("epyc");
    let has_vcache_or_big_l2 =
        topo.fast_l2_bytes() >= 1024 * 1024 || topo.l3_cache_bytes() >= 64 * 1024 * 1024;

    is_amd
        && (brand.contains("9950")
            || brand.contains("9900")
            || brand.contains("9800")
            || brand.contains("9700")
            || brand.contains("9600")
            || brand.contains("turin")
            || brand.contains("zen 5")
            || has_vcache_or_big_l2)
}

#[inline]
fn tune_tile_size_f64(l2_bytes: usize) -> usize {
    // Keep 3 active tiles (`3 * nb^2 * 8` bytes) comfortable in L2/L2-knee while aligning to
    // 128-byte Apple Silicon cache lines (`16 * f64`) and Zen 5 AVX-512 512-bit lanes (`8 * f64`).
    if l2_bytes >= 1024 * 1024 {
        128
    } else if l2_bytes >= 256 * 1024 {
        96
    } else {
        64
    }
}

#[inline]
fn ratio_to_bps(ratio: f64) -> u16 {
    if !ratio.is_finite() {
        return 0;
    }

    let clamped = ratio.clamp(0.0, 1.0);
    (clamped * 10_000.0).round() as u16
}

impl AccelPolicy {
    /// Host [`AccelPolicy`] derived from [`HardwareTopology::detect`] without eagerly initializing
    /// `Metal.framework` (avoids ~`15–20 ms` cold GPU driver startup on small CPU-only runs).
    ///
    /// Actual Metal device availability and `CAULDRUN_DISABLE_METAL=1` are checked lazily inside
    /// [`Self::is_metal_uma_ready`] and [`Self::use_metal_for_spmv`].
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

    /// Pure deterministic derivation from [`HardwareTopology`] and Metal availability, calibrated
    /// for Apple Silicon (`SME2` + UMA), AMD Zen 5 (full-rate AVX-512 + 1 MiB L2 / 3D V-Cache),
    /// and discrete RDNA 4 / HIP targets.
    pub fn from_hardware_base(
        topo: &HardwareTopology,
        metal_available: bool,
        metal_unified_memory: bool,
    ) -> Self {
        let has_sme2 = topo.supports_sme_f64();
        let zen5 = is_zen5_class(topo);

        let (mixed_prec_real_min_dim, mixed_prec_complex_min_dim) = if has_sme2 {
            (1024, 512)
        } else if zen5 {
            // Zen 5 dual-pipe 512-bit FP64 FMA shrinks the FP32-vs-FP64 gap relative to Zen 4.
            (768, 384)
        } else {
            (512, 256)
        };

        let supernode_min_cols = if has_sme2 || zen5 { 16 } else { 12 };
        let l2_bytes = topo.fast_l2_bytes();
        let tile_size_f64 = if has_sme2 || zen5 {
            128
        } else {
            tune_tile_size_f64(l2_bytes)
        };
        let tile_size_f32 = if zen5 && topo.l3_cache_bytes() >= 64 * 1024 * 1024 {
            192
        } else {
            128
        };
        let tile_dag_min_dim = if topo.fast_cores >= 4 { 512 } else { 1024 };

        let uma_metal = metal_available && metal_unified_memory;
        let (metal_spmv_min_rows, metal_dispatch_floor_us) = if uma_metal {
            (32_768, 20)
        } else {
            (usize::MAX, 0)
        };

        // Discrete RDNA 4 / ROCm HIP GPUs are enabled explicitly via `from_hardware_wisdom` or
        // `GEMMSTONE_HIP_SPMV_MIN_ROWS`.
        let hip_spmv_min_rows = usize::MAX;
        let gpu_crossover_flops = if uma_metal { 50_000_000 } else { 250_000_000 };
        let cpu_gpu_split_bps = if uma_metal { 7_000 } else { 0 };

        Self {
            mixed_prec_real_min_dim,
            mixed_prec_complex_min_dim,
            supernode_min_cols,
            metal_spmv_min_rows,
            metal_available: uma_metal,
            metal_unified_memory,
            metal_dispatch_floor_us,
            tile_dag_min_dim,
            tile_size_f64,
            tile_size_f32,
            hip_spmv_min_rows,
            gpu_crossover_flops,
            cpu_gpu_split_bps,
        }
    }

    /// Derive [`AccelPolicy`] from both [`HardwareTopology`] and calibrated [`HardwareWisdom`],
    /// applying environment overrides.
    pub fn from_hardware_wisdom(
        topo: &HardwareTopology,
        wisdom: &HardwareWisdom,
        metal_available: bool,
        metal_unified_memory: bool,
        hip_available: bool,
    ) -> Self {
        let mut policy = Self::from_hardware_wisdom_base(
            topo,
            wisdom,
            metal_available,
            metal_unified_memory,
            hip_available,
        );
        policy.apply_env_overrides();
        policy
    }

    /// Pure deterministic derivation combining [`HardwareTopology`] and calibrated
    /// [`HardwareWisdom`] (L2 knee, GPU crossover FLOPs, dispatch floor, and CPU/GPU split ratio).
    pub fn from_hardware_wisdom_base(
        topo: &HardwareTopology,
        wisdom: &HardwareWisdom,
        metal_available: bool,
        metal_unified_memory: bool,
        hip_available: bool,
    ) -> Self {
        let mut policy = Self::from_hardware_base(topo, metal_available, metal_unified_memory);

        if wisdom.l2_knee_bytes > 0 {
            policy.tile_size_f64 = tune_tile_size_f64(wisdom.l2_knee_bytes);
        }

        if wisdom.gpu_crossover_flops > 0 {
            policy.gpu_crossover_flops = wisdom.gpu_crossover_flops;
        }

        if wisdom.dispatch_overhead_ns > 0 && policy.metal_available {
            let us = (wisdom.dispatch_overhead_ns / 1_000).clamp(1, u64::from(u32::MAX)) as u32;
            policy.metal_dispatch_floor_us = us;
        }

        if hip_available {
            // Discrete RDNA 4 / ROCm HIP crossover accounts for PCIe H2D/D2H + HIP graph replay.
            policy.hip_spmv_min_rows = if wisdom.gpu_crossover_bytes > 0 {
                (wisdom.gpu_crossover_bytes / 64).clamp(32_768, 262_144) as usize
            } else {
                65_536
            };
        }

        if policy.metal_available || hip_available {
            let bps = ratio_to_bps(wisdom.cpu_gpu_split_ratio);

            if bps > 0 {
                policy.cpu_gpu_split_bps = bps;
            } else if hip_available {
                policy.cpu_gpu_split_bps = 8_000;
            }
        }

        policy
    }

    /// Apply supported environment overrides (`CAULDRUN_DISABLE_METAL`,
    /// `GEMMSTONE_MIXED_PREC_MIN_DIM`, `GEMMSTONE_SUPERNODE_MIN_COLS`,
    /// `GEMMSTONE_METAL_SPMV_MIN_ROWS`, `GEMMSTONE_HIP_SPMV_MIN_ROWS`,
    /// `GEMMSTONE_TILE_DAG_MIN_DIM`, `GEMMSTONE_TILE_SIZE_F64`).
    pub fn apply_env_overrides(&mut self) {
        if metal_disabled_by_env() {
            self.metal_available = false;
            self.metal_spmv_min_rows = usize::MAX;
        }

        if let Some(n) = env_usize("GEMMSTONE_MIXED_PREC_MIN_DIM") {
            self.mixed_prec_real_min_dim = n.max(1);
            self.mixed_prec_complex_min_dim = n.max(1);
        }

        if let Some(n) = env_usize("GEMMSTONE_SUPERNODE_MIN_COLS") {
            self.supernode_min_cols = n.max(2);
        }

        if let Some(n) = env_usize("GEMMSTONE_METAL_SPMV_MIN_ROWS") {
            self.metal_spmv_min_rows = n.max(1);
        }

        if let Some(n) = env_usize("GEMMSTONE_HIP_SPMV_MIN_ROWS") {
            self.hip_spmv_min_rows = n.max(1);
        }

        if let Some(n) = env_usize("GEMMSTONE_TILE_DAG_MIN_DIM") {
            self.tile_dag_min_dim = n.max(1);
        }

        if let Some(n) = env_usize("GEMMSTONE_TILE_SIZE_F64") {
            self.tile_size_f64 = n.clamp(16, 512);
        }
    }

    /// Configured GPU share in `[0.0, 1.0]` derived from [`Self::cpu_gpu_split_bps`].
    #[inline]
    pub fn cpu_gpu_split_ratio(&self) -> f64 {
        f64::from(self.cpu_gpu_split_bps) / 10_000.0
    }

    /// True if this policy enables Unified-Memory Metal acceleration, Metal is not disabled via
    /// `CAULDRUN_DISABLE_METAL`, and any registered runtime UMA device probe reports readiness.
    #[inline]
    pub fn is_metal_uma_ready(&self) -> bool {
        self.metal_available
            && self.metal_unified_memory
            && !metal_disabled_by_env()
            && unified_memory_available()
    }

    /// True if Unified-Memory Metal GPU should be used for a sparse CSR / SELL-C-σ `SpMV` / `PCG`
    /// / `AMG` operator with `rows` rows.
    #[inline]
    pub fn use_metal_for_spmv(&self, rows: usize) -> bool {
        rows >= self.metal_spmv_min_rows && self.is_metal_uma_ready()
    }

    /// True if discrete RDNA 4 / ROCm HIP GPU should be used for a sparse operator with `rows`
    /// rows.
    #[inline]
    pub fn use_hip_for_spmv(&self, rows: usize) -> bool {
        rows >= self.hip_spmv_min_rows
    }

    /// True if wave-free Morton `TileMat` DAG dense factorization should be preferred for matrix
    /// dimension `dim` on `lanes` worker lanes.
    #[inline]
    pub fn use_tile_dag(&self, dim: usize, lanes: usize) -> bool {
        lanes > 1 && dim >= self.tile_dag_min_dim
    }

    /// Build a calibrated [`HeterogeneousSplitter`] reflecting this policy's memory architecture
    /// (Unified Memory for Apple Silicon Metal vs Discrete PCIe for RDNA 4 / HIP), dispatch floor,
    /// and supplied CPU/GPU peak throughput in GFLOP/s.
    pub fn heterogeneous_splitter(
        &self,
        cpu_gflops: f64,
        gpu_gflops: f64,
    ) -> HeterogeneousSplitter {
        let is_uma = self.metal_available && self.metal_unified_memory;
        let memory_architecture = if is_uma {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        };
        let gpu_launch_overhead_us = if is_uma {
            f64::from(self.metal_dispatch_floor_us.max(10))
        } else {
            35.0
        };
        let (h2d_gbps, d2h_gbps) = if is_uma {
            (400.0, 400.0)
        } else {
            // PCIe Gen4/Gen5 x16 effective host<->device streaming floor for discrete RDNA 4.
            (28.0, 28.0)
        };
        let min_gpu_units = if is_uma {
            self.metal_spmv_min_rows.min(65_536)
        } else {
            self.hip_spmv_min_rows.min(131_072)
        };

        HeterogeneousSplitter::new(HeterogeneousProfile {
            cpu_gflops: cpu_gflops.max(1.0),
            gpu_gflops: gpu_gflops.max(0.0),
            gpu_launch_overhead_us,
            memory_architecture,
            h2d_gbps,
            d2h_gbps,
            min_gpu_units,
        })
    }

    /// Human-readable one-line summary.
    pub fn summary_line(&self) -> String {
        format!(
            "mixed_prec_real_min={}, mixed_prec_complex_min={}, supernode_min_cols={}, tile_dag_min={}, tile_f64={}, metal_spmv_min_rows={}, hip_spmv_min_rows={}, gpu_split={:.2}, metal_avail={} (uma={}, floor={}us)",
            self.mixed_prec_real_min_dim,
            self.mixed_prec_complex_min_dim,
            self.supernode_min_cols,
            self.tile_dag_min_dim,
            self.tile_size_f64,
            self.metal_spmv_min_rows,
            self.hip_spmv_min_rows,
            self.cpu_gpu_split_ratio(),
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
    use cauldrun_core::compute::HeterogeneousWorkload;
    use cauldrun_core::wisdom::HardwareWisdom;

    #[test]
    fn accel_policy_disables_metal_when_unavailable_or_non_uma() {
        let topo = HardwareTopology::detect();

        let no_gpu = AccelPolicy::from_hardware_base(topo, false, false);
        assert!(!no_gpu.is_metal_uma_ready());
        assert!(!no_gpu.use_metal_for_spmv(1_000_000));
        assert!(!no_gpu.use_hip_for_spmv(1_000_000));

        let discrete_gpu = AccelPolicy::from_hardware_base(topo, true, false);
        assert!(!discrete_gpu.metal_available);
        assert!(!discrete_gpu.is_metal_uma_ready());
        assert!(!discrete_gpu.use_metal_for_spmv(1_000_000));

        let uma_gpu = AccelPolicy::from_hardware_base(topo, true, true);
        assert!(uma_gpu.metal_available);
        assert!(uma_gpu.metal_unified_memory);
        assert_eq!(uma_gpu.metal_spmv_min_rows, 32_768);
        assert!(!uma_gpu.use_metal_for_spmv(uma_gpu.metal_spmv_min_rows - 1));
        assert!(uma_gpu.tile_size_f64 >= 64);

        if uma_gpu.is_metal_uma_ready() {
            assert!(uma_gpu.use_metal_for_spmv(uma_gpu.metal_spmv_min_rows));
        }
    }

    #[test]
    fn accel_policy_wisdom_and_heterogeneous_splitter() {
        use cauldrun_core::wisdom::{HARDWARE_WISDOM_SCHEMA_VERSION, HostFingerprint, WisdomStr};

        let topo = HardwareTopology::detect();
        let wisdom = HardwareWisdom {
            fingerprint: HostFingerprint {
                schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
                arch: WisdomStr::from_str_truncating("aarch64"),
                cpu_cores: 12,
                fast_cores: 8,
                l1d_bytes: 128 * 1024,
                l2_bytes: 4 * 1024 * 1024,
                l3_slc_bytes: 32 * 1024 * 1024,
                has_sme2: true,
                has_avx512: false,
                gpu_name: WisdomStr::from_str_truncating("Apple GPU"),
                gpu_is_uma: true,
            },
            stream_triad_gbps: 270.0,
            l2_bandwidth_gbps: 900.0,
            slc_bandwidth_gbps: 450.0,
            l2_knee_bytes: 2 * 1024 * 1024,
            slc_knee_bytes: 24 * 1024 * 1024,
            scalar_gflops: 40.0,
            simd_peak_gflops: 400.0,
            matrix_peak_gflops: 2000.0,
            dispatch_overhead_ns: 18_000,
            calibration_elapsed_ms: 50,
            par_min_grain_ns: 4_000,
            det_reduce_leaf_len: 4096,
            gpu_crossover_flops: 120_000_000,
            gpu_crossover_bytes: 4 * 1024 * 1024,
            sparse_direct_to_supernodal_nnz: 65_536,
            cpu_gpu_split_ratio: 0.75,
            sustained_thermal_concurrency: 8,
        };

        let metal_policy = AccelPolicy::from_hardware_wisdom_base(topo, &wisdom, true, true, false);
        assert_eq!(metal_policy.tile_size_f64, 128);
        assert_eq!(metal_policy.gpu_crossover_flops, 120_000_000);
        assert_eq!(metal_policy.metal_dispatch_floor_us, 18);
        assert_eq!(metal_policy.cpu_gpu_split_bps, 7_500);
        assert!((metal_policy.cpu_gpu_split_ratio() - 0.75).abs() <= 1e-12);

        let splitter = metal_policy.heterogeneous_splitter(500.0, 2000.0);
        let plan = splitter.split(&HeterogeneousWorkload {
            total_units: 100_000,
            flops_per_unit: 2_000.0,
            h2d_bytes_per_unit: 16.0,
            d2h_bytes_per_unit: 8.0,
            gpu_alignment: 32,
        });
        assert_eq!(plan.cpu_units + plan.gpu_units, 100_000);
        assert!(plan.gpu_units > 0);

        let hip_policy = AccelPolicy::from_hardware_wisdom_base(topo, &wisdom, false, false, true);
        assert!(hip_policy.use_hip_for_spmv(100_000));
        assert!(!hip_policy.use_metal_for_spmv(100_000));
        assert_eq!(hip_policy.cpu_gpu_split_bps, 7_500);
    }

    #[test]
    fn accel_policy_env_overrides_subprocess() {
        if std::env::var("GEMMSTONE_ACCEL_ENV_CHILD").as_deref() == Ok("1") {
            let topo = HardwareTopology::detect();
            let p = AccelPolicy::from_hardware(topo, true, true);

            assert_eq!(p.mixed_prec_real_min_dim, 777);
            assert_eq!(p.mixed_prec_complex_min_dim, 777);
            assert_eq!(p.supernode_min_cols, 24);
            assert_eq!(p.metal_spmv_min_rows, 4096);
            assert_eq!(p.hip_spmv_min_rows, 16384);
            assert_eq!(p.tile_dag_min_dim, 384);
            assert_eq!(p.tile_size_f64, 96);
            assert!(!p.metal_available);
            assert!(!p.is_metal_uma_ready());
            return;
        }

        let exe = std::env::current_exe().expect("test binary path");
        let status = std::process::Command::new(exe)
            .env("GEMMSTONE_ACCEL_ENV_CHILD", "1")
            .env("GEMMSTONE_MIXED_PREC_MIN_DIM", "777")
            .env("GEMMSTONE_SUPERNODE_MIN_COLS", "24")
            .env("GEMMSTONE_METAL_SPMV_MIN_ROWS", "4096")
            .env("GEMMSTONE_HIP_SPMV_MIN_ROWS", "16384")
            .env("GEMMSTONE_TILE_DAG_MIN_DIM", "384")
            .env("GEMMSTONE_TILE_SIZE_F64", "96")
            .env("CAULDRUN_DISABLE_METAL", "1")
            .args([
                "--exact",
                "accel_policy::tests::accel_policy_env_overrides_subprocess",
            ])
            .status()
            .expect("spawn child test");

        assert!(
            status.success(),
            "AccelPolicy env override subprocess failed"
        );
    }
}
