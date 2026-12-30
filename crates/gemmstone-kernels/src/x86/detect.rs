//! Runtime `x86_64` ISA feature detection and `CPUID` L3 cache topology probing.

/// Runtime check for `x86_64` `AVX2` + `FMA` support, cached in a lock-free `AtomicU8`
/// (`0 = unprobed`, `1 = unavailable`, `2 = available`) with zero heap allocation.
///
/// Under `no_std`, falls back to compile-time `target_feature` detection.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "avx2", target_feature = "fma"))
    }
}

/// Runtime check for `x86_64` `AVX-512F` support, cached in a lock-free `AtomicU8`
/// (`0 = unprobed`, `1 = unavailable`, `2 = available`) with zero heap allocation.
///
/// Under `no_std`, falls back to compile-time `target_feature` detection.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx512f() -> bool {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    }
}

/// Runtime check for `x86_64` `AVX-512VL` support (`avx512f + avx512vl + avx2 + fma`),
/// cached in a lock-free `AtomicU8` with zero heap allocation.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx512vl() -> bool {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    }
}

/// Runtime check for `x86_64` `AVX-512 BF16` (`vdpbf16ps`, requires `avx512bf16 + avx512bw +
/// avx512vl + avx512f`), cached in a lock-free `AtomicU8` with zero heap allocation.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx512_bf16() -> bool {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_x86_feature_detected!("avx512bf16")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512f");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512bf16",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512f"
        ))
    }
}

/// Runtime check for `x86_64` `AVX-512 VNNI` (`vpdpbusd`, requires `avx512vnni + avx512bw +
/// avx512vl + avx512f`), cached in a lock-free `AtomicU8` with zero heap allocation.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn has_avx512_vnni() -> bool {
    #[cfg(feature = "std")]
    {
        use core::sync::atomic::{AtomicU8, Ordering};

        static CACHED: AtomicU8 = AtomicU8::new(0);

        match CACHED.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::arch::is_x86_feature_detected!("avx512vnni")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512f");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512vnni",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512f"
        ))
    }
}

/// Dynamically detect shared L3 cache size in bytes via safe `x86_64` `CPUID` topology leaves
/// (`0x8000_001D` on AMD Zen 4/5 including `96 MiB` 3D V-Cache vs `32 MiB` standard CCD, with
/// fallback to Intel deterministic cache leaf `0x0000_0004`), cached in a lock-free `AtomicUsize`
/// with zero heap allocations and full `no_std` support.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
pub(crate) fn detect_l3_bytes() -> usize {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    use core::sync::atomic::{AtomicUsize, Ordering};

    const FALLBACK_L3_BYTES: usize = 32 * 1024 * 1024;
    static CACHED_L3: AtomicUsize = AtomicUsize::new(0);

    let cached = CACHED_L3.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }

    let query_leaf = |leaf: u32| -> usize {
        let mut max_l3 = 0usize;
        for subleaf in 0u32..16u32 {
            let res = __cpuid_count(leaf, subleaf);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                let line_size = ((res.ebx & 0xFFF) + 1) as usize;
                let partitions = (((res.ebx >> 12) & 0x3FF) + 1) as usize;
                let ways = (((res.ebx >> 22) & 0x3FF) + 1) as usize;
                let sets = (res.ecx as usize).saturating_add(1);
                let bytes = ways
                    .saturating_mul(partitions)
                    .saturating_mul(line_size)
                    .saturating_mul(sets);
                if bytes > max_l3 {
                    max_l3 = bytes;
                }
            }
        }
        max_l3
    };

    let mut l3 = 0usize;
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001D {
        l3 = query_leaf(0x8000_001D);
    }
    if l3 == 0 {
        let max_std = __cpuid(0x0000_0000).eax;
        if max_std >= 4 {
            l3 = query_leaf(0x0000_0004);
        }
    }
    let final_l3 = if l3 >= 1024 * 1024 {
        l3
    } else {
        FALLBACK_L3_BYTES
    };
    CACHED_L3.store(final_l3, Ordering::Relaxed);
    final_l3
}
