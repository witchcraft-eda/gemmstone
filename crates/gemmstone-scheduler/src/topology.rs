//! Multi-tier CPU hardware topology and macOS QoS discovery.
//!
//! Queries all `0..hw.nperflevels` performance tiers on macOS (handling 1-tier, 2-tier
//! `Performance + Efficiency`, and 3-tier `Super + Performance + Efficiency` Apple Silicon
//! such as Apple M6) plus L2 cache topology and ARM `SME` / `SME2` / `SME_F64F64` flags.
//! Falls back cleanly on Linux (`/sys/devices/system/cpu`) and other targets.
#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;
use std::sync::OnceLock;

/// Performance tier classification for a CPU cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PerfTierKind {
    /// Highest-IPC / highest-clock tier (e.g. Apple M6 `Super` cores, `perflevel0`).
    Super,
    /// Full-performance P-core tier (e.g. `Performance` cores).
    Performance,
    /// Power-efficient E-core tier (e.g. `Efficiency` cores).
    Efficiency,
    /// Unclassified homogeneous or unknown tier (treated as fast when sole tier).
    Unknown,
}

impl PerfTierKind {
    /// Classify a macOS `hw.perflevel{i}.name` string given the level index and total count.
    pub fn classify(name: &str, index: usize, total_levels: usize) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("super") || lower.contains("prime") || lower.contains("ultra") {
            return Self::Super;
        }
        if lower.contains("perf") || lower.contains("big") {
            return Self::Performance;
        }
        if lower.contains("eff") || lower.contains("little") || lower.contains("low") {
            return Self::Efficiency;
        }
        match total_levels {
            0 | 1 => Self::Performance,
            2 => {
                if index == 0 {
                    Self::Performance
                } else {
                    Self::Efficiency
                }
            }
            _ => {
                if index == 0 {
                    Self::Super
                } else if index + 1 == total_levels {
                    Self::Efficiency
                } else {
                    Self::Performance
                }
            }
        }
    }

    /// True if this tier belongs to the low-latency `FastPool` (`Super` or `Performance`).
    #[inline]
    pub const fn is_fast(self) -> bool {
        matches!(self, Self::Super | Self::Performance | Self::Unknown)
    }
}

/// Hardware description of one performance level (`hw.perflevel{index}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerfLevel {
    /// Zero-based performance level index.
    pub index: usize,
    /// Platform name for this level, or a fallback label.
    pub name: String,
    /// Tier used for worker placement and lane sizing.
    pub kind: PerfTierKind,
    /// Physical cores in this level.
    pub physical_cpus: usize,
    /// Logical processors in this level, including hardware threads.
    pub logical_cpus: usize,
    /// Processors sharing a second-level cache.
    pub cpus_per_l2: usize,
    /// Size of one second-level cache in bytes.
    pub l2_cache_bytes: usize,
    /// First-level data cache capacity in bytes.
    pub l1d_cache_bytes: usize,
    /// First-level instruction cache capacity in bytes.
    pub l1i_cache_bytes: usize,
}

/// Thread Quality-of-Service class hint for worker threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadQos {
    /// Interactive low-latency foreground UI solve (`QOS_CLASS_USER_INTERACTIVE`).
    UserInteractive,
    /// High-priority compute fast pool (`QOS_CLASS_USER_INITIATED` -> Super/Performance cores).
    UserInitiated,
    /// Default system priority (`QOS_CLASS_DEFAULT`).
    Default,
    /// Background batch throughput pool (`QOS_CLASS_UTILITY` -> Efficiency cores).
    Utility,
    /// Lowest-priority background work (`QOS_CLASS_BACKGROUND`).
    Background,
}

/// Apply an OS-native thread QoS hint to the calling thread.
///
/// On macOS, calls `pthread_set_qos_class_self_np` so Apple's XNU scheduler steers
/// `UserInitiated` workers onto `Super + Performance` clusters and `Utility` workers onto
/// `Efficiency` cores. No-op on non-macOS or under Miri.
pub fn set_current_thread_qos(qos: ThreadQos) {
    #[cfg(all(target_os = "macos", not(miri)))]
    {
        // Verified against MacOSX.sdk/usr/include/sys/qos.h
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        const QOS_CLASS_USER_INITIATED: u32 = 0x19;
        const QOS_CLASS_DEFAULT: u32 = 0x15;
        const QOS_CLASS_UTILITY: u32 = 0x11;
        const QOS_CLASS_BACKGROUND: u32 = 0x09;

        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(
                qos_class: u32,
                relative_priority: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        let raw = match qos {
            ThreadQos::UserInteractive => QOS_CLASS_USER_INTERACTIVE,
            ThreadQos::UserInitiated => QOS_CLASS_USER_INITIATED,
            ThreadQos::Default => QOS_CLASS_DEFAULT,
            ThreadQos::Utility => QOS_CLASS_UTILITY,
            ThreadQos::Background => QOS_CLASS_BACKGROUND,
        };
        // SAFETY: POSIX/Darwin thread-self QoS hint with validated enum value and 0 relative priority.
        unsafe {
            let _ = pthread_set_qos_class_self_np(raw, 0);
        }
    }
    #[cfg(not(all(target_os = "macos", not(miri))))]
    {
        let _ = qos;
    }
}

/// Detected CPU performance-tier, cache, and ARM SME2 topology for the host silicon.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareTopology {
    /// Processor model or fallback platform description.
    pub cpu_brand: String,
    /// Total processor count used for topology reporting.
    pub total_cpus: usize,
    /// Per-tier counts and cache capacities in platform order.
    pub perf_levels: Vec<PerfLevel>,
    /// Processors in the highest-performance Super tier.
    pub super_cores: usize,
    /// Processors in the Performance tier, including unclassified processors.
    pub performance_cores: usize,
    /// Total low-latency cores (`super_cores + performance_cores`, always `>= 1`).
    pub fast_cores: usize,
    /// Processors eligible for background throughput work.
    pub efficiency_cores: usize,
    /// Whether the platform reports the Arm Scalable Matrix Extension.
    pub has_sme: bool,
    /// Whether the platform reports the second-generation Arm SME extension.
    pub has_sme2: bool,
    /// Whether the platform reports double-precision SME outer products.
    pub has_sme_f64: bool,
}

static HOST_TOPOLOGY: OnceLock<HardwareTopology> = OnceLock::new();

impl HardwareTopology {
    /// Return the lazily cached host [`HardwareTopology`].
    #[inline]
    pub fn detect() -> &'static Self {
        HOST_TOPOLOGY.get_or_init(Self::probe)
    }

    /// Perform a fresh hardware topology probe (bypassing the global cache).
    pub fn probe() -> Self {
        #[cfg(all(target_os = "macos", not(miri)))]
        {
            if let Some(topo) = probe_macos() {
                return topo;
            }
        }
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            if let Some(topo) = probe_linux() {
                return topo;
            }
        }
        probe_fallback()
    }

    /// Build a [`HardwareTopology`] from explicit performance levels (useful for testing
    /// 1-tier, 2-tier, and 3-tier silicon profiles deterministically).
    pub fn from_levels(
        cpu_brand: impl Into<String>,
        total_cpus: usize,
        perf_levels: Vec<PerfLevel>,
        has_sme: bool,
        has_sme2: bool,
        has_sme_f64: bool,
    ) -> Self {
        let mut super_cores = 0usize;
        let mut performance_cores = 0usize;
        let mut efficiency_cores = 0usize;
        let mut level_sum = 0usize;

        for lvl in &perf_levels {
            let count = lvl.physical_cpus.max(lvl.logical_cpus);
            level_sum = level_sum.saturating_add(count);
            match lvl.kind {
                PerfTierKind::Super => super_cores = super_cores.saturating_add(count),
                PerfTierKind::Performance | PerfTierKind::Unknown => {
                    performance_cores = performance_cores.saturating_add(count)
                }
                PerfTierKind::Efficiency => {
                    efficiency_cores = efficiency_cores.saturating_add(count)
                }
            }
        }

        let total = total_cpus.max(level_sum).max(1);
        let fast_cores = if super_cores + performance_cores > 0 {
            super_cores + performance_cores
        } else {
            total
        };

        Self {
            cpu_brand: cpu_brand.into(),
            total_cpus: total,
            perf_levels,
            super_cores,
            performance_cores,
            fast_cores,
            efficiency_cores,
            has_sme,
            has_sme2,
            has_sme_f64,
        }
    }

    /// Maximum L2 cache size across fast (`Super` / `Performance`) tiers, in bytes.
    pub fn fast_l2_bytes(&self) -> usize {
        self.perf_levels
            .iter()
            .filter(|l| l.kind.is_fast())
            .map(|l| l.l2_cache_bytes)
            .max()
            .unwrap_or(0)
    }

    /// L2 cache size of the `Efficiency` tier, in bytes (0 if absent/unknown).
    pub fn efficiency_l2_bytes(&self) -> usize {
        self.perf_levels
            .iter()
            .filter(|l| l.kind == PerfTierKind::Efficiency)
            .map(|l| l.l2_cache_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Number of detected performance levels (`0..hw.nperflevels`).
    #[inline]
    pub fn num_perf_levels(&self) -> usize {
        self.perf_levels.len()
    }

    /// True if the silicon supports heterogeneous performance tiers (`fast` + `efficiency`).
    #[inline]
    pub fn is_heterogeneous(&self) -> bool {
        self.efficiency_cores > 0 && self.fast_cores > 0
    }

    /// True if hardware supports 64-bit `SME` / `SME2` matrix outer products.
    #[inline]
    pub fn supports_sme_f64(&self) -> bool {
        self.has_sme && self.has_sme_f64
    }

    /// Concise single-line human summary for diagnostics and benchmark logs.
    pub fn summary_line(&self) -> String {
        let tiers: Vec<String> = self
            .perf_levels
            .iter()
            .map(|l| {
                let l2_mb = l.l2_cache_bytes as f64 / (1024.0 * 1024.0);
                if l.l2_cache_bytes > 0 {
                    format!("{} {} (L2 {:.0} MB)", l.physical_cpus, l.name, l2_mb)
                } else {
                    format!("{} {}", l.physical_cpus, l.name)
                }
            })
            .collect();
        format!(
            "{}: {} CPUs [{}], fast={}, eff={}, SME={}, SME2={}, SME_F64={}",
            self.cpu_brand,
            self.total_cpus,
            tiers.join(" + "),
            self.fast_cores,
            self.efficiency_cores,
            usize::from(self.has_sme),
            usize::from(self.has_sme2),
            usize::from(self.has_sme_f64),
        )
    }
}

impl fmt::Display for HardwareTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary_line())
    }
}

fn probe_fallback() -> HardwareTopology {
    let total = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let level = PerfLevel {
        index: 0,
        name: "Performance".to_string(),
        kind: PerfTierKind::Performance,
        physical_cpus: total,
        logical_cpus: total,
        cpus_per_l2: total,
        l2_cache_bytes: 0,
        l1d_cache_bytes: 0,
        l1i_cache_bytes: 0,
    };
    HardwareTopology::from_levels("Generic CPU", total, vec![level], false, false, false)
}

#[cfg(all(target_os = "macos", not(miri)))]
fn probe_macos() -> Option<HardwareTopology> {
    use std::ffi::CString;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }

    fn sysctl_u64(name: &str) -> Option<u64> {
        let cname = CString::new(name).ok()?;
        let mut val64 = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: NUL-terminated sysctl key, valid writable stack buffer, read-only query.
        let rc = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                (&mut val64 as *mut u64).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            if len == 8 {
                return Some(val64);
            }
            if len == 4 {
                // On little-endian arm64/x86_64 macOS, a 4-byte u32 sysctl writes into the low 4 bytes.
                return Some(val64 as u32 as u64);
            }
        }
        // Retry explicitly as u32 in case kernel enforces exact buffer size.
        let mut val32 = 0u32;
        let mut len32 = std::mem::size_of::<u32>();
        // SAFETY: NUL-terminated sysctl key, valid writable stack buffer, read-only query.
        let rc32 = unsafe {
            sysctlbyname(
                cname.as_ptr(),
                (&mut val32 as *mut u32).cast(),
                &mut len32,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc32 == 0 && len32 == 4 {
            Some(val32 as u64)
        } else {
            None
        }
    }

    fn sysctl_string(name: &str) -> Option<String> {
        let cname = CString::new(name).ok()?;
        let mut len = 0usize;
        // SAFETY: read-only size query for NUL-terminated sysctl name.
        if unsafe {
            sysctlbyname(
                cname.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } != 0
            || len == 0
        {
            return None;
        }
        let mut buf = vec![0u8; len];
        // SAFETY: `buf` has exact queried capacity `len`, read-only sysctl fill.
        if unsafe {
            sysctlbyname(
                cname.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } != 0
        {
            return None;
        }
        buf.truncate(len);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let s = String::from_utf8_lossy(&buf).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }

    let brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into());
    let total_cpus = sysctl_u64("hw.ncpu")
        .or_else(|| sysctl_u64("hw.logicalcpu"))
        .map(|v| v as usize)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
        });
    let nlevels = sysctl_u64("hw.nperflevels").unwrap_or(0) as usize;

    let mut levels = Vec::with_capacity(nlevels.max(1));
    if nlevels > 0 {
        for i in 0..nlevels {
            let prefix = format!("hw.perflevel{i}");
            let physical = sysctl_u64(&format!("{prefix}.physicalcpu")).unwrap_or(0) as usize;
            let logical = sysctl_u64(&format!("{prefix}.logicalcpu"))
                .map(|v| v as usize)
                .unwrap_or(physical);
            if physical == 0 && logical == 0 {
                continue;
            }
            let raw_name = sysctl_string(&format!("{prefix}.name")).unwrap_or_else(|| {
                match PerfTierKind::classify("", i, nlevels) {
                    PerfTierKind::Super => "Super".into(),
                    PerfTierKind::Performance => "Performance".into(),
                    PerfTierKind::Efficiency => "Efficiency".into(),
                    PerfTierKind::Unknown => format!("Level{i}"),
                }
            });
            let kind = PerfTierKind::classify(&raw_name, i, nlevels);
            let cpus_per_l2 = sysctl_u64(&format!("{prefix}.cpusperl2")).unwrap_or(0) as usize;
            let l2_cache_bytes = sysctl_u64(&format!("{prefix}.l2cachesize")).unwrap_or(0) as usize;
            let l1d_cache_bytes =
                sysctl_u64(&format!("{prefix}.l1dcachesize")).unwrap_or(0) as usize;
            let l1i_cache_bytes =
                sysctl_u64(&format!("{prefix}.l1icachesize")).unwrap_or(0) as usize;
            levels.push(PerfLevel {
                index: i,
                name: raw_name,
                kind,
                physical_cpus: physical.max(logical),
                logical_cpus: logical.max(physical),
                cpus_per_l2,
                l2_cache_bytes,
                l1d_cache_bytes,
                l1i_cache_bytes,
            });
        }
    }

    if levels.is_empty() {
        let physical = sysctl_u64("hw.physicalcpu")
            .map(|v| v as usize)
            .unwrap_or(total_cpus);
        let l2 = sysctl_u64("hw.l2cachesize").unwrap_or(0) as usize;
        let l1d = sysctl_u64("hw.l1dcachesize").unwrap_or(0) as usize;
        let l1i = sysctl_u64("hw.l1icachesize").unwrap_or(0) as usize;
        levels.push(PerfLevel {
            index: 0,
            name: "Performance".into(),
            kind: PerfTierKind::Performance,
            physical_cpus: physical.max(1),
            logical_cpus: total_cpus.max(1),
            cpus_per_l2: physical.max(1),
            l2_cache_bytes: l2,
            l1d_cache_bytes: l1d,
            l1i_cache_bytes: l1i,
        });
    }

    let has_sme = sysctl_u64("hw.optional.arm.FEAT_SME").unwrap_or(0) == 1;
    let has_sme2 = sysctl_u64("hw.optional.arm.FEAT_SME2").unwrap_or(0) == 1;
    let has_sme_f64 = sysctl_u64("hw.optional.arm.FEAT_SME_F64F64").unwrap_or(0) == 1;

    Some(HardwareTopology::from_levels(
        brand,
        total_cpus,
        levels,
        has_sme,
        has_sme2,
        has_sme_f64,
    ))
}

#[cfg(any(all(target_os = "linux", not(miri)), test))]
fn cap_linux_capacity_buckets(
    cap_buckets: &std::collections::BTreeMap<u32, usize>,
    max_cpus: usize,
) -> (usize, Vec<PerfLevel>) {
    let mut remaining = max_cpus.max(1);
    let mut ordered = Vec::new();
    for (&cap, &count) in cap_buckets.iter().rev() {
        if remaining == 0 {
            break;
        }
        let take = count.min(remaining);
        if take > 0 {
            ordered.push((cap, take));
            remaining -= take;
        }
    }
    let nlevels = ordered.len();
    let mut total = 0usize;
    let mut levels = Vec::with_capacity(nlevels);
    for (idx, (_cap, count)) in ordered.into_iter().enumerate() {
        total += count;
        let kind = PerfTierKind::classify("", idx, nlevels);
        let name = match kind {
            PerfTierKind::Super => "Super",
            PerfTierKind::Performance => "Performance",
            PerfTierKind::Efficiency => "Efficiency",
            PerfTierKind::Unknown => "Performance",
        };
        levels.push(PerfLevel {
            index: idx,
            name: name.to_string(),
            kind,
            physical_cpus: count,
            logical_cpus: count,
            cpus_per_l2: count,
            l2_cache_bytes: 0,
            l1d_cache_bytes: 0,
            l1i_cache_bytes: 0,
        });
    }
    (total, levels)
}

#[cfg(any(all(target_os = "linux", not(miri)), all(test, not(miri))))]
fn probe_linux_from_dir(
    cpu_root: &std::path::Path,
    available_cap: Option<usize>,
) -> Option<HardwareTopology> {
    use std::collections::BTreeMap;
    use std::fs;

    let entries = fs::read_dir(cpu_root).ok()?;
    let mut cap_buckets: BTreeMap<u32, usize> = BTreeMap::new();
    let mut online_total = 0usize;

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        let Some(suffix) = name.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let online_path = entry.path().join("online");
        if let Ok(online) = fs::read_to_string(online_path)
            && online.trim() == "0"
        {
            continue;
        }
        online_total += 1;
        let cap_path = entry.path().join("cpu_capacity");
        let cap = fs::read_to_string(cap_path)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1024);
        *cap_buckets.entry(cap).or_insert(0) += 1;
    }

    if online_total == 0 {
        return None;
    }

    let max_cpus = available_cap.map_or(online_total, |cap| online_total.min(cap.max(1)));
    let (total, levels) = cap_linux_capacity_buckets(&cap_buckets, max_cpus);

    Some(HardwareTopology::from_levels(
        "Linux CPU",
        total,
        levels,
        false,
        false,
        false,
    ))
}

#[cfg(all(target_os = "linux", not(miri)))]
fn probe_linux() -> Option<HardwareTopology> {
    let available = std::thread::available_parallelism().ok().map(usize::from);
    probe_linux_from_dir(std::path::Path::new("/sys/devices/system/cpu"), available)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_tier_apple_m6_profile_sums_super_and_performance_for_fast_cores() {
        let levels = vec![
            PerfLevel {
                index: 0,
                name: "Super".into(),
                kind: PerfTierKind::classify("Super", 0, 3),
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
                kind: PerfTierKind::classify("Performance", 1, 3),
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
                kind: PerfTierKind::classify("Efficiency", 2, 3),
                physical_cpus: 6,
                logical_cpus: 6,
                cpus_per_l2: 6,
                l2_cache_bytes: 8 * 1024 * 1024,
                l1d_cache_bytes: 96 * 1024,
                l1i_cache_bytes: 160 * 1024,
            },
        ];
        let topo = HardwareTopology::from_levels("Apple M6", 12, levels, true, true, true);
        assert_eq!(topo.super_cores, 2);
        assert_eq!(topo.performance_cores, 4);
        assert_eq!(topo.fast_cores, 6);
        assert_eq!(topo.efficiency_cores, 6);
        assert_eq!(topo.total_cpus, 12);
        assert!(topo.is_heterogeneous());
        assert!(topo.supports_sme_f64());
        assert_eq!(topo.fast_l2_bytes(), 20 * 1024 * 1024);
        assert_eq!(topo.efficiency_l2_bytes(), 8 * 1024 * 1024);
    }

    #[test]
    fn two_tier_and_homogeneous_profiles_classify_cleanly() {
        let two_tier = HardwareTopology::from_levels(
            "Apple M4",
            10,
            vec![
                PerfLevel {
                    index: 0,
                    name: "Performance".into(),
                    kind: PerfTierKind::classify("Performance", 0, 2),
                    physical_cpus: 4,
                    logical_cpus: 4,
                    cpus_per_l2: 4,
                    l2_cache_bytes: 16 * 1024 * 1024,
                    l1d_cache_bytes: 128 * 1024,
                    l1i_cache_bytes: 192 * 1024,
                },
                PerfLevel {
                    index: 1,
                    name: "Efficiency".into(),
                    kind: PerfTierKind::classify("Efficiency", 1, 2),
                    physical_cpus: 6,
                    logical_cpus: 6,
                    cpus_per_l2: 6,
                    l2_cache_bytes: 4 * 1024 * 1024,
                    l1d_cache_bytes: 64 * 1024,
                    l1i_cache_bytes: 128 * 1024,
                },
            ],
            true,
            true,
            true,
        );
        assert_eq!(two_tier.super_cores, 0);
        assert_eq!(two_tier.performance_cores, 4);
        assert_eq!(two_tier.fast_cores, 4);
        assert_eq!(two_tier.efficiency_cores, 6);

        let one_tier = HardwareTopology::from_levels(
            "Homogeneous x86",
            8,
            vec![PerfLevel {
                index: 0,
                name: "Core".into(),
                kind: PerfTierKind::classify("Core", 0, 1),
                physical_cpus: 8,
                logical_cpus: 8,
                cpus_per_l2: 1,
                l2_cache_bytes: 1024 * 1024,
                l1d_cache_bytes: 32 * 1024,
                l1i_cache_bytes: 32 * 1024,
            }],
            false,
            false,
            false,
        );
        assert_eq!(one_tier.fast_cores, 8);
        assert_eq!(one_tier.efficiency_cores, 0);
        assert!(!one_tier.is_heterogeneous());
    }

    #[test]
    fn detect_host_topology_is_consistent_with_recommended_lanes() {
        let topo = HardwareTopology::detect();
        assert!(topo.total_cpus >= 1);
        assert!(topo.fast_cores >= 1);
        assert!(topo.fast_cores <= topo.total_cpus);
        assert_eq!(crate::recommended_performance_lanes(), topo.fast_cores);
        assert!(!topo.summary_line().is_empty());
    }

    #[test]
    fn linux_capacity_capping_respects_container_limit() {
        use std::collections::BTreeMap;

        let mut host = BTreeMap::new();
        host.insert(1024u32, 64usize);
        host.insert(512u32, 64usize);

        let (total2, levels2) = cap_linux_capacity_buckets(&host, 2);
        let topo2 = HardwareTopology::from_levels("Linux", total2, levels2, false, false, false);
        assert_eq!(topo2.total_cpus, 2);
        assert_eq!(topo2.fast_cores, 2);
        assert_eq!(topo2.efficiency_cores, 0);

        let mut heterog = BTreeMap::new();
        heterog.insert(1024u32, 4usize);
        heterog.insert(512u32, 8usize);
        let (total6, levels6) = cap_linux_capacity_buckets(&heterog, 6);
        let topo6 = HardwareTopology::from_levels("Linux", total6, levels6, false, false, false);
        assert_eq!(topo6.total_cpus, 6);
        assert_eq!(topo6.fast_cores, 4);
        assert_eq!(topo6.efficiency_cores, 2);
    }

    #[cfg(not(miri))]
    #[test]
    fn probe_linux_from_dir_skips_offline_cpus_and_caps_by_available() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "gemmstone_linux_topo_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&root).unwrap();

        let make_cpu = |idx: usize, online: Option<&str>, cap: &str| {
            let dir = root.join(format!("cpu{idx}"));
            fs::create_dir_all(&dir).unwrap();
            if let Some(val) = online {
                fs::write(dir.join("online"), val).unwrap();
            }
            fs::write(dir.join("cpu_capacity"), cap).unwrap();
        };

        make_cpu(0, None, "1024\n");
        make_cpu(1, Some("1\n"), "1024\n");
        make_cpu(2, Some("0\n"), "1024\n"); // offline -> must be skipped
        make_cpu(3, Some("1\n"), "512\n");
        make_cpu(4, Some("1\n"), "512\n");
        fs::create_dir_all(root.join("cpufreq")).unwrap();

        let uncapped = probe_linux_from_dir(&root, None).expect("uncapped linux probe");
        assert_eq!(uncapped.total_cpus, 4);
        assert_eq!(uncapped.fast_cores, 2);
        assert_eq!(uncapped.efficiency_cores, 2);

        let capped = probe_linux_from_dir(&root, Some(2)).expect("capped linux probe");
        assert_eq!(capped.total_cpus, 2);
        assert_eq!(capped.fast_cores, 2);
        assert_eq!(capped.efficiency_cores, 0);

        let _ = fs::remove_dir_all(&root);
    }
}
