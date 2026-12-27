//! Runtime-detected `x86_64` `AVX2 + FMA` and `AVX-512F` packed microkernels and SIMD panel
//! packers across all four kernel scalar fields (`f64`, `f32`, `Complex<f64>`, `Complex<f32>`)
//! for `portable::multiply`, with portable tile-packing and indexing invariants verified across
//! all host architectures.
#![deny(unsafe_op_in_unsafe_fn)]

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f64` (`6` rows × `8` columns = 12 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_MR: usize = 6;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f64` (`2 × __m256d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f32` (`8` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f32` (`1 × __m256`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `Complex<f64>` (`4` rows × `4` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C64_MR: usize = 4;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `Complex<f64>` (`2 × __m256d` holding 4 complex `f64`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C64_NR: usize = 4;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `Complex<f32>` (`4` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C32_MR: usize = 4;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `Complex<f32>` (`2 × __m256` holding 8 complex `f32`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C32_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX-512F` `f64` (`12` rows × `16` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `f64` (`2 × __m512d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512F` `f32` (`12` rows × `32` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `f32` (`2 × __m512`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_NR: usize = 32;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f64>` (`12` rows × `8` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f64>` (`2 × __m512d` holding 8 complex `f64`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f32>` (`12` rows × `16` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f32>` (`2 × __m512` holding 16 complex `f32`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512 BF16` (`vdpbf16ps`, `12` rows × `32` columns = 24 ZMM `f32` accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_BF16_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512 BF16` (`2 × __m512` `f32` accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_BF16_NR: usize = 32;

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

/// Register-blocked 2x K-unrolled `6x8` `f64` `AVX2 + FMA` microkernel (`12` `__m256d`
/// accumulators, zero register spills, software prefetching).
///
/// Accumulates `C[6x8] = sum_{k=0..kc} pa[k][0..6]^T * pb[k][0..8]` using `_mm256_fmadd_pd`.
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 6]` rows.
/// - `pb` must point to at least `kc` initialized `[f64; 8]` rows.
/// - `c` must point to a valid writable `[[f64; 8]; 6]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_6x8_f64(
    pa: *const [f64; AVX2_F64_MR],
    pb: *const [f64; AVX2_F64_NR],
    kc: usize,
    c: *mut [[f64; AVX2_F64_NR]; AVX2_F64_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd,
        _mm256_setzero_pd, _mm256_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable `pa` (`[f64; 6]`)
    // and `pb` (`[f64; 8]`) packed panels, and a valid writable `[[f64; 8]; 6]` destination `c`.
    unsafe {
        let z = _mm256_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap0 = pa.add(k).cast::<f64>();
            let bp0 = pb.add(k).cast::<f64>();
            let b0 = _mm256_loadu_pd(bp0);
            let b1 = _mm256_loadu_pd(bp0.add(4));

            let a0 = _mm256_set1_pd(*ap0);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            let a1 = _mm256_set1_pd(*ap0.add(1));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);
            let a2 = _mm256_set1_pd(*ap0.add(2));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);
            let a3 = _mm256_set1_pd(*ap0.add(3));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);
            let a4 = _mm256_set1_pd(*ap0.add(4));
            c40 = _mm256_fmadd_pd(a4, b0, c40);
            c41 = _mm256_fmadd_pd(a4, b1, c41);
            let a5 = _mm256_set1_pd(*ap0.add(5));
            c50 = _mm256_fmadd_pd(a5, b0, c50);
            c51 = _mm256_fmadd_pd(a5, b1, c51);

            let ap1 = pa.add(k + 1).cast::<f64>();
            let bp1 = pb.add(k + 1).cast::<f64>();
            let b0 = _mm256_loadu_pd(bp1);
            let b1 = _mm256_loadu_pd(bp1.add(4));

            let a0 = _mm256_set1_pd(*ap1);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            let a1 = _mm256_set1_pd(*ap1.add(1));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);
            let a2 = _mm256_set1_pd(*ap1.add(2));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);
            let a3 = _mm256_set1_pd(*ap1.add(3));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);
            let a4 = _mm256_set1_pd(*ap1.add(4));
            c40 = _mm256_fmadd_pd(a4, b0, c40);
            c41 = _mm256_fmadd_pd(a4, b1, c41);
            let a5 = _mm256_set1_pd(*ap1.add(5));
            c50 = _mm256_fmadd_pd(a5, b0, c50);
            c51 = _mm256_fmadd_pd(a5, b1, c51);

            k += 2;
        }

        if k < kc {
            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();
            let b0 = _mm256_loadu_pd(bp);
            let b1 = _mm256_loadu_pd(bp.add(4));

            let a0 = _mm256_set1_pd(*ap);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            let a1 = _mm256_set1_pd(*ap.add(1));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);
            let a2 = _mm256_set1_pd(*ap.add(2));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);
            let a3 = _mm256_set1_pd(*ap.add(3));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);
            let a4 = _mm256_set1_pd(*ap.add(4));
            c40 = _mm256_fmadd_pd(a4, b0, c40);
            c41 = _mm256_fmadd_pd(a4, b1, c41);
            let a5 = _mm256_set1_pd(*ap.add(5));
            c50 = _mm256_fmadd_pd(a5, b0, c50);
            c51 = _mm256_fmadd_pd(a5, b1, c51);
        }

        let cp = c.cast::<f64>();
        _mm256_storeu_pd(cp, c00);
        _mm256_storeu_pd(cp.add(4), c01);
        _mm256_storeu_pd(cp.add(8), c10);
        _mm256_storeu_pd(cp.add(12), c11);
        _mm256_storeu_pd(cp.add(16), c20);
        _mm256_storeu_pd(cp.add(20), c21);
        _mm256_storeu_pd(cp.add(24), c30);
        _mm256_storeu_pd(cp.add(28), c31);
        _mm256_storeu_pd(cp.add(32), c40);
        _mm256_storeu_pd(cp.add(36), c41);
        _mm256_storeu_pd(cp.add(40), c50);
        _mm256_storeu_pd(cp.add(44), c51);
    }
}

/// Register-blocked 2x K-unrolled `8x8` `f32` `AVX2 + FMA` microkernel (`8` `__m256` accumulators,
/// zero spills, software prefetching).
///
/// Accumulates `C[8x8] = sum_{k=0..kc} pa[k][0..8]^T * pb[k][0..8]` using `_mm256_fmadd_ps`.
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 8]` rows.
/// - `pb` must point to at least `kc` initialized `[f32; 8]` rows.
/// - `c` must point to a valid writable `[[f32; 8]; 8]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_8x8_f32(
    pa: *const [f32; AVX2_F32_MR],
    pb: *const [f32; AVX2_F32_NR],
    kc: usize,
    c: *mut [[f32; AVX2_F32_NR]; AVX2_F32_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable `pa` (`[f32; 8]`)
    // and `pb` (`[f32; 8]`) packed panels, and a valid writable `[[f32; 8]; 8]` destination `c`.
    unsafe {
        let z = _mm256_setzero_ps();
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap0 = pa.add(k).cast::<f32>();
            let bp0 = pb.add(k).cast::<f32>();
            let b0 = _mm256_loadu_ps(bp0);

            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0), b0, c0);
            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(1)), b0, c1);
            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(2)), b0, c2);
            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(3)), b0, c3);
            c4 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(4)), b0, c4);
            c5 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(5)), b0, c5);
            c6 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(6)), b0, c6);
            c7 = _mm256_fmadd_ps(_mm256_set1_ps(*ap0.add(7)), b0, c7);

            let ap1 = pa.add(k + 1).cast::<f32>();
            let bp1 = pb.add(k + 1).cast::<f32>();
            let b1 = _mm256_loadu_ps(bp1);

            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1), b1, c0);
            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(1)), b1, c1);
            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(2)), b1, c2);
            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(3)), b1, c3);
            c4 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(4)), b1, c4);
            c5 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(5)), b1, c5);
            c6 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(6)), b1, c6);
            c7 = _mm256_fmadd_ps(_mm256_set1_ps(*ap1.add(7)), b1, c7);

            k += 2;
        }

        if k < kc {
            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();
            let b = _mm256_loadu_ps(bp);

            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*ap), b, c0);
            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(1)), b, c1);
            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(2)), b, c2);
            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(3)), b, c3);
            c4 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(4)), b, c4);
            c5 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(5)), b, c5);
            c6 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(6)), b, c6);
            c7 = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add(7)), b, c7);
        }

        let cp = c.cast::<f32>();
        _mm256_storeu_ps(cp, c0);
        _mm256_storeu_ps(cp.add(8), c1);
        _mm256_storeu_ps(cp.add(16), c2);
        _mm256_storeu_ps(cp.add(24), c3);
        _mm256_storeu_ps(cp.add(32), c4);
        _mm256_storeu_ps(cp.add(40), c5);
        _mm256_storeu_ps(cp.add(48), c6);
        _mm256_storeu_ps(cp.add(56), c7);
    }
}

/// Register-blocked `4x4` `Complex<f64>` `AVX2 + FMA` microkernel (`8` `__m256d` accumulators,
/// 2 interleaved `Complex<f64>` values per YMM register, using `_mm256_fmaddsub_pd`).
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 8]` (4 interleaved `Complex<f64>`s).
/// - `pb` must point to at least `kc` initialized `[f64; 8]` (4 interleaved `Complex<f64>`s).
/// - `c` must point to a valid writable `[[f64; 8]; 4]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_4x4_c64(
    pa: *const [f64; AVX2_C64_MR * 2],
    pb: *const [f64; AVX2_C64_NR * 2],
    kc: usize,
    c: *mut [[f64; AVX2_C64_NR * 2]; AVX2_C64_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_fmaddsub_pd, _mm256_loadu_pd, _mm256_permute_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable interleaved
    // complex panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let z = _mm256_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();

            let b0 = _mm256_loadu_pd(bp);
            let b0_p = _mm256_permute_pd::<0b0101>(b0);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b1_p = _mm256_permute_pd::<0b0101>(b1);

            let a0_im = _mm256_set1_pd(*ap.add(1));
            c00 = _mm256_fmaddsub_pd(a0_im, b0_p, c00);
            c01 = _mm256_fmaddsub_pd(a0_im, b1_p, c01);
            let a1_im = _mm256_set1_pd(*ap.add(3));
            c10 = _mm256_fmaddsub_pd(a1_im, b0_p, c10);
            c11 = _mm256_fmaddsub_pd(a1_im, b1_p, c11);
            let a2_im = _mm256_set1_pd(*ap.add(5));
            c20 = _mm256_fmaddsub_pd(a2_im, b0_p, c20);
            c21 = _mm256_fmaddsub_pd(a2_im, b1_p, c21);
            let a3_im = _mm256_set1_pd(*ap.add(7));
            c30 = _mm256_fmaddsub_pd(a3_im, b0_p, c30);
            c31 = _mm256_fmaddsub_pd(a3_im, b1_p, c31);

            let a0_re = _mm256_set1_pd(*ap);
            c00 = _mm256_fmaddsub_pd(a0_re, b0, c00);
            c01 = _mm256_fmaddsub_pd(a0_re, b1, c01);
            let a1_re = _mm256_set1_pd(*ap.add(2));
            c10 = _mm256_fmaddsub_pd(a1_re, b0, c10);
            c11 = _mm256_fmaddsub_pd(a1_re, b1, c11);
            let a2_re = _mm256_set1_pd(*ap.add(4));
            c20 = _mm256_fmaddsub_pd(a2_re, b0, c20);
            c21 = _mm256_fmaddsub_pd(a2_re, b1, c21);
            let a3_re = _mm256_set1_pd(*ap.add(6));
            c30 = _mm256_fmaddsub_pd(a3_re, b0, c30);
            c31 = _mm256_fmaddsub_pd(a3_re, b1, c31);

            k += 1;
        }

        let cp = c.cast::<f64>();
        _mm256_storeu_pd(cp, c00);
        _mm256_storeu_pd(cp.add(4), c01);
        _mm256_storeu_pd(cp.add(8), c10);
        _mm256_storeu_pd(cp.add(12), c11);
        _mm256_storeu_pd(cp.add(16), c20);
        _mm256_storeu_pd(cp.add(20), c21);
        _mm256_storeu_pd(cp.add(24), c30);
        _mm256_storeu_pd(cp.add(28), c31);
    }
}

/// Register-blocked `4x8` `Complex<f32>` `AVX2 + FMA` microkernel (`8` `__m256` accumulators,
/// 4 interleaved `Complex<f32>` values per YMM register, using `_mm256_fmaddsub_ps`).
///
/// # Safety
/// - The executing CPU must support `avx2` and `fma` (`has_avx2_fma() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 8]` (4 interleaved `Complex<f32>`s).
/// - `pb` must point to at least `kc` initialized `[f32; 16]` (8 interleaved `Complex<f32>`s).
/// - `c` must point to a valid writable `[[f32; 16]; 4]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn avx2_fma_4x8_c32(
    pa: *const [f32; AVX2_C32_MR * 2],
    pb: *const [f32; AVX2_C32_NR * 2],
    kc: usize,
    c: *mut [[f32; AVX2_C32_NR * 2]; AVX2_C32_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_fmaddsub_ps, _mm256_loadu_ps, _mm256_permute_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable interleaved
    // complex panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let z = _mm256_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();

            let b0 = _mm256_loadu_ps(bp);
            let b0_p = _mm256_permute_ps::<0xB1>(b0);
            let b1 = _mm256_loadu_ps(bp.add(8));
            let b1_p = _mm256_permute_ps::<0xB1>(b1);

            let a0_im = _mm256_set1_ps(*ap.add(1));
            c00 = _mm256_fmaddsub_ps(a0_im, b0_p, c00);
            c01 = _mm256_fmaddsub_ps(a0_im, b1_p, c01);
            let a1_im = _mm256_set1_ps(*ap.add(3));
            c10 = _mm256_fmaddsub_ps(a1_im, b0_p, c10);
            c11 = _mm256_fmaddsub_ps(a1_im, b1_p, c11);
            let a2_im = _mm256_set1_ps(*ap.add(5));
            c20 = _mm256_fmaddsub_ps(a2_im, b0_p, c20);
            c21 = _mm256_fmaddsub_ps(a2_im, b1_p, c21);
            let a3_im = _mm256_set1_ps(*ap.add(7));
            c30 = _mm256_fmaddsub_ps(a3_im, b0_p, c30);
            c31 = _mm256_fmaddsub_ps(a3_im, b1_p, c31);

            let a0_re = _mm256_set1_ps(*ap);
            c00 = _mm256_fmaddsub_ps(a0_re, b0, c00);
            c01 = _mm256_fmaddsub_ps(a0_re, b1, c01);
            let a1_re = _mm256_set1_ps(*ap.add(2));
            c10 = _mm256_fmaddsub_ps(a1_re, b0, c10);
            c11 = _mm256_fmaddsub_ps(a1_re, b1, c11);
            let a2_re = _mm256_set1_ps(*ap.add(4));
            c20 = _mm256_fmaddsub_ps(a2_re, b0, c20);
            c21 = _mm256_fmaddsub_ps(a2_re, b1, c21);
            let a3_re = _mm256_set1_ps(*ap.add(6));
            c30 = _mm256_fmaddsub_ps(a3_re, b0, c30);
            c31 = _mm256_fmaddsub_ps(a3_re, b1, c31);

            k += 1;
        }

        let cp = c.cast::<f32>();
        _mm256_storeu_ps(cp, c00);
        _mm256_storeu_ps(cp.add(8), c01);
        _mm256_storeu_ps(cp.add(16), c10);
        _mm256_storeu_ps(cp.add(24), c11);
        _mm256_storeu_ps(cp.add(32), c20);
        _mm256_storeu_ps(cp.add(40), c21);
        _mm256_storeu_ps(cp.add(48), c30);
        _mm256_storeu_ps(cp.add(56), c31);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_f64<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 16`
    // (`nr <= 8` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_pd();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_f64 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b1 = if TWO_COLS {
                    _mm512_loadu_pd(bp.add(8))
                } else {
                    z
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm512_set1_pd(*ap.add(r));
                    c0[r] = _mm512_fmadd_pd(a, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmadd_pd(a, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_f64!(k);
            step_tail_f64!(k + 1);
            step_tail_f64!(k + 2);
            step_tail_f64!(k + 3);
            k += 4;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs).cast::<i8>());
        }
        while k + 1 < kc {
            step_tail_f64!(k);
            step_tail_f64!(k + 1);
            k += 2;
        }
        if k < kc {
            step_tail_f64!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_pd(alpha);
        let (mask0, mask1): (u8, u8) = if nr <= 8 {
            (((1u16 << nr) - 1) as u8, 0)
        } else {
            (0xFF, ((1u16 << (nr - 8)) - 1) as u8)
        };

        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), c0[r])
                } else {
                    c0[r]
                }
            } else if add {
                _mm512_fmadd_pd(va, c0[r], _mm512_maskz_loadu_pd(mask0, dst))
            } else {
                _mm512_mul_pd(va, c0[r])
            };
            _mm512_mask_storeu_pd(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(8);
                let out1 = if unit_alpha {
                    if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), c1[r])
                    } else {
                        c1[r]
                    }
                } else if add {
                    _mm512_fmadd_pd(va, c1[r], _mm512_maskz_loadu_pd(mask1, dst1))
                } else {
                    _mm512_mul_pd(va, c1[r])
                };
                _mm512_mask_storeu_pd(dst1, mask1, out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512vl_tail_f64_y<const ROWS: usize>(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_add_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
        _mm256_mask_storeu_pd, _mm256_maskz_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
        _mm256_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f + avx512vl`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 4`,
    // `kc` readable panels `pa`/`pb`, and writable `c_ptr[0..mc, 0..nr]`.
    unsafe {
        let z = _mm256_setzero_pd();
        let mut c0 = [z; ROWS];

        macro_rules! step_y {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm256_loadu_pd(bp);
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm256_set1_pd(*ap.add(r));
                    c0[r] = _mm256_fmadd_pd(a, b0, c0[r]);
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_y!(k);
            step_y!(k + 1);
            step_y!(k + 2);
            step_y!(k + 3);
            k += 4;
        }
        while k + 1 < kc {
            step_y!(k);
            step_y!(k + 1);
            k += 2;
        }
        if k < kc {
            step_y!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm256_set1_pd(alpha);
        let mask0: u8 = ((1u16 << nr) - 1) as u8;
        for (r, &cv) in c0.iter().enumerate().take(mc) {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm256_add_pd(_mm256_maskz_loadu_pd(mask0, dst), cv)
                } else {
                    cv
                }
            } else if add {
                _mm256_fmadd_pd(va, cv, _mm256_maskz_loadu_pd(mask0, dst))
            } else {
                _mm256_mul_pd(va, cv)
            };
            _mm256_mask_storeu_pd(dst, mask0, out0);
        }
    }
}

/// Register-blocked 4x K-unrolled `12x16` `f64` `AVX-512F` microkernel (`24` `__m512d`
/// accumulators out of 32 ZMM registers, pipelined A-broadcasts, zero register spills,
/// lean tail dispatch for edge panels, and fused masked epilogue).
///
/// Writes directly into a unit-column-stride destination `c_ptr` with signed row stride `c_rs`
/// (in `f64` elements) for `0..mc` rows and `0..nr` columns, applying `alpha` and `add`.
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 12]` rows.
/// - `pb` must point to at least `kc` initialized `[f64; 16]` rows.
/// - `1 <= mc <= 12`, `1 <= nr <= 16`, and for every `0 <= r < mc`, the contiguous slice
///   `c_ptr.offset(r as isize * c_rs)..c_ptr.offset(r as isize * c_rs + nr as isize)` must be
///   valid for writes (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x16_f64(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c_ptr: *mut f64,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // valid writable unit-column-stride destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_F64_MR || nr != AVX512_F64_NR {
            if nr <= 4 && has_avx512vl() {
                if mc == 1 {
                    avx512vl_tail_f64_y::<1>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512vl_tail_f64_y::<2>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512vl_tail_f64_y::<4>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512vl_tail_f64_y::<8>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512vl_tail_f64_y::<12>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if nr <= 8 {
                if mc == 1 {
                    avx512f_tail_f64::<1, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512f_tail_f64::<2, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512f_tail_f64::<4, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_f64::<8, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512f_tail_f64::<12, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512f_tail_f64::<1, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512f_tail_f64::<2, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512f_tail_f64::<4, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512f_tail_f64::<8, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
        }

        let z = _mm512_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        // 3-ZMM sliding broadcast pipeline keeps 24 accum + 2 B + 3 A = 29 <= 32 ZMMs (0 spills)
        // while hiding `vbroadcastsd` load latency even under generic non-native LLVM scheduling.
        macro_rules! f64_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b1 = _mm512_loadu_pd(bp.add(8));

                let a0 = _mm512_set1_pd(*ap);
                let a1 = _mm512_set1_pd(*ap.add(1));
                let a2 = _mm512_set1_pd(*ap.add(2));
                c00 = _mm512_fmadd_pd(a0, b0, c00);
                c01 = _mm512_fmadd_pd(a0, b1, c01);
                let a3 = _mm512_set1_pd(*ap.add(3));
                c10 = _mm512_fmadd_pd(a1, b0, c10);
                c11 = _mm512_fmadd_pd(a1, b1, c11);
                let a4 = _mm512_set1_pd(*ap.add(4));
                c20 = _mm512_fmadd_pd(a2, b0, c20);
                c21 = _mm512_fmadd_pd(a2, b1, c21);
                let a5 = _mm512_set1_pd(*ap.add(5));
                c30 = _mm512_fmadd_pd(a3, b0, c30);
                c31 = _mm512_fmadd_pd(a3, b1, c31);
                let a6 = _mm512_set1_pd(*ap.add(6));
                c40 = _mm512_fmadd_pd(a4, b0, c40);
                c41 = _mm512_fmadd_pd(a4, b1, c41);
                let a7 = _mm512_set1_pd(*ap.add(7));
                c50 = _mm512_fmadd_pd(a5, b0, c50);
                c51 = _mm512_fmadd_pd(a5, b1, c51);
                let a8 = _mm512_set1_pd(*ap.add(8));
                c60 = _mm512_fmadd_pd(a6, b0, c60);
                c61 = _mm512_fmadd_pd(a6, b1, c61);
                let a9 = _mm512_set1_pd(*ap.add(9));
                c70 = _mm512_fmadd_pd(a7, b0, c70);
                c71 = _mm512_fmadd_pd(a7, b1, c71);
                let a10 = _mm512_set1_pd(*ap.add(10));
                c80 = _mm512_fmadd_pd(a8, b0, c80);
                c81 = _mm512_fmadd_pd(a8, b1, c81);
                let a11 = _mm512_set1_pd(*ap.add(11));
                c90 = _mm512_fmadd_pd(a9, b0, c90);
                c91 = _mm512_fmadd_pd(a9, b1, c91);
                c10_0 = _mm512_fmadd_pd(a10, b0, c10_0);
                c10_1 = _mm512_fmadd_pd(a10, b1, c10_1);
                c11_0 = _mm512_fmadd_pd(a11, b0, c11_0);
                c11_1 = _mm512_fmadd_pd(a11, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(256));
            f64_step!(k);
            f64_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            f64_step!(k + 2);
            f64_step!(k + 3);
            k += 4;
        }
        // Warm C rows into L1d ~16 K-steps (~192 cycles) before epilogue stores/updates.
        // Guard against 4K-page/L1d-set aliasing (power-of-2 strides like 512/1024/2048):
        // prefetching all 12 rows into L1d evicts all 12 ways of a 48 KiB L1d set while `pb` is
        // still hot, so use L2-targeted T1 prefetch for 4K-aligned strides.
        if (c_rs.unsigned_abs() & 511) != 0 {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(dst);
                _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
            }
        } else {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst);
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst.add(64));
            }
        }
        while k + 3 < kc {
            f64_step!(k);
            f64_step!(k + 1);
            f64_step!(k + 2);
            f64_step!(k + 3);
            k += 4;
        }
        while k < kc {
            f64_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_pd(alpha);

        if mc == AVX512_F64_MR && nr == AVX512_F64_NR {
            macro_rules! store_all_full {
                ($body:ident) => {{
                    $body!(0, c00, c01);
                    $body!(1, c10, c11);
                    $body!(2, c20, c21);
                    $body!(3, c30, c31);
                    $body!(4, c40, c41);
                    $body!(5, c50, c51);
                    $body!(6, c60, c61);
                    $body!(7, c70, c71);
                    $body!(8, c80, c81);
                    $body!(9, c90, c91);
                    $body!(10, c10_0, c10_1);
                    $body!(11, c11_0, c11_1);
                }};
            }
            if unit_alpha {
                if add {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), $v0));
                            _mm512_storeu_pd(
                                dst.add(8),
                                _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), $v1),
                            );
                        }};
                    }
                    store_all_full!(st);
                } else {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_pd(dst, $v0);
                            _mm512_storeu_pd(dst.add(8), $v1);
                        }};
                    }
                    store_all_full!(st);
                }
            } else if add {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_pd(dst, _mm512_fmadd_pd(va, $v0, _mm512_loadu_pd(dst)));
                        _mm512_storeu_pd(
                            dst.add(8),
                            _mm512_fmadd_pd(va, $v1, _mm512_loadu_pd(dst.add(8))),
                        );
                    }};
                }
                store_all_full!(st);
            } else {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_pd(dst, _mm512_mul_pd(va, $v0));
                        _mm512_storeu_pd(dst.add(8), _mm512_mul_pd(va, $v1));
                    }};
                }
                store_all_full!(st);
            }
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let (mask0, mask1): (u8, u8) = if nr <= 8 {
                (((1u16 << nr) - 1) as u8, 0)
            } else {
                (0xFF, ((1u16 << (nr - 8)) - 1) as u8)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if unit_alpha {
                    if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm512_fmadd_pd(va, v0, _mm512_maskz_loadu_pd(mask0, dst))
                } else {
                    _mm512_mul_pd(va, v0)
                };
                _mm512_mask_storeu_pd(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(8);
                    let out1 = if unit_alpha {
                        if add {
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), v1)
                        } else {
                            v1
                        }
                    } else if add {
                        _mm512_fmadd_pd(va, v1, _mm512_maskz_loadu_pd(mask1, dst1))
                    } else {
                        _mm512_mul_pd(va, v1)
                    };
                    _mm512_mask_storeu_pd(dst1, mask1, out1);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_f32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 32`
    // (`nr <= 16` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_f32 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b1 = if TWO_COLS {
                    _mm512_loadu_ps(bp.add(16))
                } else {
                    z
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm512_set1_ps(*ap.add(r));
                    c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_f32!(k);
            step_tail_f32!(k + 1);
            step_tail_f32!(k + 2);
            step_tail_f32!(k + 3);
            k += 4;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs).cast::<i8>());
        }
        while k + 1 < kc {
            step_tail_f32!(k);
            step_tail_f32!(k + 1);
            k += 2;
        }
        if k < kc {
            step_tail_f32!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);
        let (mask0, mask1): (u16, u16) = if nr <= 16 {
            (((1u32 << nr) - 1) as u16, 0)
        } else {
            (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
        };

        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), c0[r])
                } else {
                    c0[r]
                }
            } else if add {
                _mm512_fmadd_ps(va, c0[r], _mm512_maskz_loadu_ps(mask0, dst))
            } else {
                _mm512_mul_ps(va, c0[r])
            };
            _mm512_mask_storeu_ps(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(16);
                let out1 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), c1[r])
                    } else {
                        c1[r]
                    }
                } else if add {
                    _mm512_fmadd_ps(va, c1[r], _mm512_maskz_loadu_ps(mask1, dst1))
                } else {
                    _mm512_mul_ps(va, c1[r])
                };
                _mm512_mask_storeu_ps(dst1, mask1, out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512vl_tail_f32_y<const ROWS: usize>(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_mask_storeu_ps, _mm256_maskz_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f + avx512vl`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 8`,
    // `kc` readable panels `pa`/`pb`, and writable `c_ptr[0..mc, 0..nr]`.
    unsafe {
        let z = _mm256_setzero_ps();
        let mut c0 = [z; ROWS];

        macro_rules! step_y {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm256_loadu_ps(bp);
                let mut r = 0usize;
                while r < ROWS {
                    let a = _mm256_set1_ps(*ap.add(r));
                    c0[r] = _mm256_fmadd_ps(a, b0, c0[r]);
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_y!(k);
            step_y!(k + 1);
            step_y!(k + 2);
            step_y!(k + 3);
            k += 4;
        }
        while k + 1 < kc {
            step_y!(k);
            step_y!(k + 1);
            k += 2;
        }
        if k < kc {
            step_y!(k);
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm256_set1_ps(alpha);
        let mask0: u8 = ((1u16 << nr) - 1) as u8;
        for (r, &cv) in c0.iter().enumerate().take(mc) {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm256_add_ps(_mm256_maskz_loadu_ps(mask0, dst), cv)
                } else {
                    cv
                }
            } else if add {
                _mm256_fmadd_ps(va, cv, _mm256_maskz_loadu_ps(mask0, dst))
            } else {
                _mm256_mul_ps(va, cv)
            };
            _mm256_mask_storeu_ps(dst, mask0, out0);
        }
    }
}

/// Register-blocked 4x K-unrolled `12x32` `f32` `AVX-512F` microkernel (`24` `__m512`
/// accumulators out of 32 ZMM registers, pipelined A-broadcasts, zero register spills,
/// lean tail dispatch for edge panels, and fused masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 12]` rows.
/// - `pb` must point to at least `kc` initialized `[f32; 32]` rows.
/// - `1 <= mc <= 12`, `1 <= nr <= 32`, and for every `0 <= r < mc`, the contiguous slice
///   `c_ptr.offset(r as isize * c_rs)..c_ptr.offset(r as isize * c_rs + nr as isize)` must be
///   valid for writes (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x32_f32(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // valid writable unit-column-stride destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_F32_MR || nr != AVX512_F32_NR {
            if nr <= 8 && has_avx512vl() {
                if mc == 1 {
                    avx512vl_tail_f32_y::<1>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512vl_tail_f32_y::<2>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512vl_tail_f32_y::<4>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512vl_tail_f32_y::<8>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512vl_tail_f32_y::<12>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if nr <= 16 {
                if mc == 1 {
                    avx512f_tail_f32::<1, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512f_tail_f32::<2, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512f_tail_f32::<4, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_f32::<8, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512f_tail_f32::<12, false>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512f_tail_f32::<1, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512f_tail_f32::<2, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512f_tail_f32::<4, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512f_tail_f32::<8, true>(pa, pb, kc, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
        }

        let z = _mm512_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        macro_rules! f32_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));

                let a0 = _mm512_set1_ps(*ap);
                let a1 = _mm512_set1_ps(*ap.add(1));
                let a2 = _mm512_set1_ps(*ap.add(2));
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a0, b1, c01);
                let a3 = _mm512_set1_ps(*ap.add(3));
                c10 = _mm512_fmadd_ps(a1, b0, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                let a4 = _mm512_set1_ps(*ap.add(4));
                c20 = _mm512_fmadd_ps(a2, b0, c20);
                c21 = _mm512_fmadd_ps(a2, b1, c21);
                let a5 = _mm512_set1_ps(*ap.add(5));
                c30 = _mm512_fmadd_ps(a3, b0, c30);
                c31 = _mm512_fmadd_ps(a3, b1, c31);
                let a6 = _mm512_set1_ps(*ap.add(6));
                c40 = _mm512_fmadd_ps(a4, b0, c40);
                c41 = _mm512_fmadd_ps(a4, b1, c41);
                let a7 = _mm512_set1_ps(*ap.add(7));
                c50 = _mm512_fmadd_ps(a5, b0, c50);
                c51 = _mm512_fmadd_ps(a5, b1, c51);
                let a8 = _mm512_set1_ps(*ap.add(8));
                c60 = _mm512_fmadd_ps(a6, b0, c60);
                c61 = _mm512_fmadd_ps(a6, b1, c61);
                let a9 = _mm512_set1_ps(*ap.add(9));
                c70 = _mm512_fmadd_ps(a7, b0, c70);
                c71 = _mm512_fmadd_ps(a7, b1, c71);
                let a10 = _mm512_set1_ps(*ap.add(10));
                c80 = _mm512_fmadd_ps(a8, b0, c80);
                c81 = _mm512_fmadd_ps(a8, b1, c81);
                let a11 = _mm512_set1_ps(*ap.add(11));
                c90 = _mm512_fmadd_ps(a9, b0, c90);
                c91 = _mm512_fmadd_ps(a9, b1, c91);
                c10_0 = _mm512_fmadd_ps(a10, b0, c10_0);
                c10_1 = _mm512_fmadd_ps(a10, b1, c10_1);
                c11_0 = _mm512_fmadd_ps(a11, b0, c11_0);
                c11_1 = _mm512_fmadd_ps(a11, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(64));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            f32_step!(k);
            f32_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            f32_step!(k + 2);
            f32_step!(k + 3);
            k += 4;
        }
        if (c_rs.unsigned_abs() & 1023) != 0 {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(dst);
                _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
            }
        } else {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst);
                _mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(dst.add(64));
            }
        }
        while k + 3 < kc {
            f32_step!(k);
            f32_step!(k + 1);
            f32_step!(k + 2);
            f32_step!(k + 3);
            k += 4;
        }
        while k < kc {
            f32_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);

        if mc == AVX512_F32_MR && nr == AVX512_F32_NR {
            macro_rules! store_all_full {
                ($body:ident) => {{
                    $body!(0, c00, c01);
                    $body!(1, c10, c11);
                    $body!(2, c20, c21);
                    $body!(3, c30, c31);
                    $body!(4, c40, c41);
                    $body!(5, c50, c51);
                    $body!(6, c60, c61);
                    $body!(7, c70, c71);
                    $body!(8, c80, c81);
                    $body!(9, c90, c91);
                    $body!(10, c10_0, c10_1);
                    $body!(11, c11_0, c11_1);
                }};
            }
            if unit_alpha {
                if add {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), $v0));
                            _mm512_storeu_ps(
                                dst.add(16),
                                _mm512_add_ps(_mm512_loadu_ps(dst.add(16)), $v1),
                            );
                        }};
                    }
                    store_all_full!(st);
                } else {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, $v0);
                            _mm512_storeu_ps(dst.add(16), $v1);
                        }};
                    }
                    store_all_full!(st);
                }
            } else if add {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, $v0, _mm512_loadu_ps(dst)));
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_fmadd_ps(va, $v1, _mm512_loadu_ps(dst.add(16))),
                        );
                    }};
                }
                store_all_full!(st);
            } else {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_mul_ps(va, $v0));
                        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(va, $v1));
                    }};
                }
                store_all_full!(st);
            }
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let (mask0, mask1): (u16, u16) = if nr <= 16 {
                (((1u32 << nr) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm512_fmadd_ps(va, v0, _mm512_maskz_loadu_ps(mask0, dst))
                } else {
                    _mm512_mul_ps(va, v0)
                };
                _mm512_mask_storeu_ps(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let out1 = if unit_alpha {
                        if add {
                            _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), v1)
                        } else {
                            v1
                        }
                    } else if add {
                        _mm512_fmadd_ps(va, v1, _mm512_maskz_loadu_ps(mask1, dst1))
                    } else {
                        _mm512_mul_ps(va, v1)
                    };
                    _mm512_mask_storeu_ps(dst1, mask1, out1);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_c64<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f64; AVX512_C64_MR * 2],
    pb: *const [f64; AVX512_C64_NR * 2],
    kc: usize,
    c_ptr: *mut f64,
    c_rs_f64: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f64,
    alpha_im: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmaddsub_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_permute_pd,
        _mm512_set1_pd, _mm512_setzero_pd,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 8`
    // (`nr <= 4` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_pd();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_c64 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();
                let b0 = _mm512_loadu_pd(bp);
                let b0_p = _mm512_permute_pd::<0x55>(b0);
                let (b1, b1_p) = if TWO_COLS {
                    let v = _mm512_loadu_pd(bp.add(8));
                    (v, _mm512_permute_pd::<0x55>(v))
                } else {
                    (z, z)
                };
                let mut r = 0usize;
                while r < ROWS {
                    let ai = _mm512_set1_pd(*ap.add(r * 2 + 1));
                    c0[r] = _mm512_fmaddsub_pd(ai, b0_p, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_pd(ai, b1_p, c1[r]);
                    }
                    r += 1;
                }
                let mut r = 0usize;
                while r < ROWS {
                    let ar = _mm512_set1_pd(*ap.add(r * 2));
                    c0[r] = _mm512_fmaddsub_pd(ar, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_pd(ar, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_c64!(k);
            step_tail_c64!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs_f64).cast::<i8>());
        }
        while k < kc {
            step_tail_c64!(k);
            k += 1;
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_pd(alpha_re);
        let ai = _mm512_set1_pd(alpha_im);
        let lanes = nr * 2;
        let (mask0, mask1): (u8, u8) = if lanes <= 8 {
            (((1u16 << lanes) - 1) as u8, 0)
        } else {
            (0xFF, ((1u16 << (lanes - 8)) - 1) as u8)
        };
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f64);
            let s0 = if unit_alpha {
                c0[r]
            } else {
                _mm512_fmaddsub_pd(
                    ar,
                    c0[r],
                    _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>(c0[r])),
                )
            };
            let out0 = if add {
                _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), s0)
            } else {
                s0
            };
            _mm512_mask_storeu_pd(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(8);
                let s1 = if unit_alpha {
                    c1[r]
                } else {
                    _mm512_fmaddsub_pd(
                        ar,
                        c1[r],
                        _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>(c1[r])),
                    )
                };
                let out1 = if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), s1)
                } else {
                    s1
                };
                _mm512_mask_storeu_pd(dst1, mask1, out1);
            }
        }
    }
}

/// Register-blocked 2x K-unrolled `12x8` `Complex<f64>` `AVX-512F` microkernel (`24` `__m512d`
/// accumulators, 4 interleaved `Complex<f64>` values per ZMM register, pure base `avx512f`
/// using `_mm512_fmaddsub_pd` with zero sign-multiply overhead, lean tail dispatch, and fused
/// masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 24]` (12 interleaved `Complex<f64>`s).
/// - `pb` must point to at least `kc` initialized `[f64; 16]` (8 interleaved `Complex<f64>`s).
/// - `1 <= mc <= 12`, `1 <= nr <= 8`, and `c_rs_f64` is the signed row stride in `f64` elements
///   (`2 * c_rs_complex`). Every target `[0..mc, 0..2*nr]` `f64` lane must be valid for writes
///   (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x8_c64(
    pa: *const [f64; AVX512_C64_MR * 2],
    pb: *const [f64; AVX512_C64_NR * 2],
    kc: usize,
    c_ptr: *mut f64,
    c_rs_f64: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f64,
    alpha_im: f64,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_pd, _mm512_fmaddsub_pd, _mm512_loadu_pd,
        _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_permute_pd,
        _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination rows `[0..mc, 0..2*nr]`.
    unsafe {
        if mc != AVX512_C64_MR || nr != AVX512_C64_NR {
            if nr <= 4 {
                if mc <= 4 {
                    avx512f_tail_c64::<4, false>(
                        pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_c64::<8, false>(
                        pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                avx512f_tail_c64::<12, false>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 4 {
                avx512f_tail_c64::<4, true>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 8 {
                avx512f_tail_c64::<8, true>(
                    pa, pb, kc, c_ptr, c_rs_f64, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
        }

        let z = _mm512_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        // Two consecutive `_mm512_fmaddsub_pd` operations compute exact interleaved complex FMA
        // with 2-ZMM pipelined A broadcasts (24 accum + 4 B + 2 A = 30 <= 32 ZMMs, zero spills).
        macro_rules! c64_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f64>();
                let bp = pb.add($idx).cast::<f64>();

                let b0 = _mm512_loadu_pd(bp);
                let b1 = _mm512_loadu_pd(bp.add(8));
                let b0_p = _mm512_permute_pd::<0x55>(b0);
                let b1_p = _mm512_permute_pd::<0x55>(b1);

                let a0i = _mm512_set1_pd(*ap.add(1));
                let a1i = _mm512_set1_pd(*ap.add(3));
                c00 = _mm512_fmaddsub_pd(a0i, b0_p, c00);
                c01 = _mm512_fmaddsub_pd(a0i, b1_p, c01);
                let a2i = _mm512_set1_pd(*ap.add(5));
                c10 = _mm512_fmaddsub_pd(a1i, b0_p, c10);
                c11 = _mm512_fmaddsub_pd(a1i, b1_p, c11);
                let a3i = _mm512_set1_pd(*ap.add(7));
                c20 = _mm512_fmaddsub_pd(a2i, b0_p, c20);
                c21 = _mm512_fmaddsub_pd(a2i, b1_p, c21);
                let a4i = _mm512_set1_pd(*ap.add(9));
                c30 = _mm512_fmaddsub_pd(a3i, b0_p, c30);
                c31 = _mm512_fmaddsub_pd(a3i, b1_p, c31);
                let a5i = _mm512_set1_pd(*ap.add(11));
                c40 = _mm512_fmaddsub_pd(a4i, b0_p, c40);
                c41 = _mm512_fmaddsub_pd(a4i, b1_p, c41);
                let a6i = _mm512_set1_pd(*ap.add(13));
                c50 = _mm512_fmaddsub_pd(a5i, b0_p, c50);
                c51 = _mm512_fmaddsub_pd(a5i, b1_p, c51);
                let a7i = _mm512_set1_pd(*ap.add(15));
                c60 = _mm512_fmaddsub_pd(a6i, b0_p, c60);
                c61 = _mm512_fmaddsub_pd(a6i, b1_p, c61);
                let a8i = _mm512_set1_pd(*ap.add(17));
                c70 = _mm512_fmaddsub_pd(a7i, b0_p, c70);
                c71 = _mm512_fmaddsub_pd(a7i, b1_p, c71);
                let a9i = _mm512_set1_pd(*ap.add(19));
                c80 = _mm512_fmaddsub_pd(a8i, b0_p, c80);
                c81 = _mm512_fmaddsub_pd(a8i, b1_p, c81);
                let a10i = _mm512_set1_pd(*ap.add(21));
                c90 = _mm512_fmaddsub_pd(a9i, b0_p, c90);
                c91 = _mm512_fmaddsub_pd(a9i, b1_p, c91);
                let a11i = _mm512_set1_pd(*ap.add(23));
                c10_0 = _mm512_fmaddsub_pd(a10i, b0_p, c10_0);
                c10_1 = _mm512_fmaddsub_pd(a10i, b1_p, c10_1);
                let a0r = _mm512_set1_pd(*ap);
                c11_0 = _mm512_fmaddsub_pd(a11i, b0_p, c11_0);
                c11_1 = _mm512_fmaddsub_pd(a11i, b1_p, c11_1);

                let a1r = _mm512_set1_pd(*ap.add(2));
                c00 = _mm512_fmaddsub_pd(a0r, b0, c00);
                c01 = _mm512_fmaddsub_pd(a0r, b1, c01);
                let a2r = _mm512_set1_pd(*ap.add(4));
                c10 = _mm512_fmaddsub_pd(a1r, b0, c10);
                c11 = _mm512_fmaddsub_pd(a1r, b1, c11);
                let a3r = _mm512_set1_pd(*ap.add(6));
                c20 = _mm512_fmaddsub_pd(a2r, b0, c20);
                c21 = _mm512_fmaddsub_pd(a2r, b1, c21);
                let a4r = _mm512_set1_pd(*ap.add(8));
                c30 = _mm512_fmaddsub_pd(a3r, b0, c30);
                c31 = _mm512_fmaddsub_pd(a3r, b1, c31);
                let a5r = _mm512_set1_pd(*ap.add(10));
                c40 = _mm512_fmaddsub_pd(a4r, b0, c40);
                c41 = _mm512_fmaddsub_pd(a4r, b1, c41);
                let a6r = _mm512_set1_pd(*ap.add(12));
                c50 = _mm512_fmaddsub_pd(a5r, b0, c50);
                c51 = _mm512_fmaddsub_pd(a5r, b1, c51);
                let a7r = _mm512_set1_pd(*ap.add(14));
                c60 = _mm512_fmaddsub_pd(a6r, b0, c60);
                c61 = _mm512_fmaddsub_pd(a6r, b1, c61);
                let a8r = _mm512_set1_pd(*ap.add(16));
                c70 = _mm512_fmaddsub_pd(a7r, b0, c70);
                c71 = _mm512_fmaddsub_pd(a7r, b1, c71);
                let a9r = _mm512_set1_pd(*ap.add(18));
                c80 = _mm512_fmaddsub_pd(a8r, b0, c80);
                c81 = _mm512_fmaddsub_pd(a8r, b1, c81);
                let a10r = _mm512_set1_pd(*ap.add(20));
                c90 = _mm512_fmaddsub_pd(a9r, b0, c90);
                c91 = _mm512_fmaddsub_pd(a9r, b1, c91);
                let a11r = _mm512_set1_pd(*ap.add(22));
                c10_0 = _mm512_fmaddsub_pd(a10r, b0, c10_0);
                c10_1 = _mm512_fmaddsub_pd(a10r, b1, c10_1);
                c11_0 = _mm512_fmaddsub_pd(a11r, b0, c11_0);
                c11_1 = _mm512_fmaddsub_pd(a11r, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            let pa_pf = pa.add(k + 12).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(256));
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            c64_step!(k);
            c64_step!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f64).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(dst);
            _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
        }
        while k + 1 < kc {
            c64_step!(k);
            c64_step!(k + 1);
            k += 2;
        }
        if k < kc {
            c64_step!(k);
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_pd(alpha_re);
        let ai = _mm512_set1_pd(alpha_im);

        macro_rules! scale_c64 {
            ($v:expr) => {
                if unit_alpha {
                    $v
                } else {
                    _mm512_fmaddsub_pd(ar, $v, _mm512_mul_pd(ai, _mm512_permute_pd::<0x55>($v)))
                }
            };
        }

        if mc == AVX512_C64_MR && nr == AVX512_C64_NR {
            macro_rules! store_full_row {
                ($r:expr, $v0:ident, $v1:ident) => {{
                    let dst = c_ptr.offset(($r as isize) * c_rs_f64);
                    let s0 = scale_c64!($v0);
                    let s1 = scale_c64!($v1);
                    if add {
                        _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), s0));
                        _mm512_storeu_pd(
                            dst.add(8),
                            _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), s1),
                        );
                    } else {
                        _mm512_storeu_pd(dst, s0);
                        _mm512_storeu_pd(dst.add(8), s1);
                    }
                }};
            }

            store_full_row!(0, c00, c01);
            store_full_row!(1, c10, c11);
            store_full_row!(2, c20, c21);
            store_full_row!(3, c30, c31);
            store_full_row!(4, c40, c41);
            store_full_row!(5, c50, c51);
            store_full_row!(6, c60, c61);
            store_full_row!(7, c70, c71);
            store_full_row!(8, c80, c81);
            store_full_row!(9, c90, c91);
            store_full_row!(10, c10_0, c10_1);
            store_full_row!(11, c11_0, c11_1);
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let lanes = nr * 2;
            let (mask0, mask1): (u8, u8) = if lanes <= 8 {
                (((1u16 << lanes) - 1) as u8, 0)
            } else {
                (0xFF, ((1u16 << (lanes - 8)) - 1) as u8)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs_f64);
                let s0 = scale_c64!(v0);
                let out0 = if add {
                    _mm512_add_pd(_mm512_maskz_loadu_pd(mask0, dst), s0)
                } else {
                    s0
                };
                _mm512_mask_storeu_pd(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(8);
                    let s1 = scale_c64!(v1);
                    let out1 = if add {
                        _mm512_add_pd(_mm512_maskz_loadu_pd(mask1, dst1), s1)
                    } else {
                        s1
                    };
                    _mm512_mask_storeu_pd(dst1, mask1, out1);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512f_tail_c32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [f32; AVX512_C32_MR * 2],
    pb: *const [f32; AVX512_C32_NR * 2],
    kc: usize,
    c_ptr: *mut f32,
    c_rs_f32: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f32,
    alpha_im: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmaddsub_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_permute_ps,
        _mm512_set1_ps, _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f`, `1 <= mc <= ROWS <= 12`, `1 <= nr <= 16`
    // (`nr <= 8` when `!TWO_COLS`), `kc` readable panels `pa`/`pb`, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_tail_c32 {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();
                let b0 = _mm512_loadu_ps(bp);
                let b0_p = _mm512_permute_ps::<0xB1>(b0);
                let (b1, b1_p) = if TWO_COLS {
                    let v = _mm512_loadu_ps(bp.add(16));
                    (v, _mm512_permute_ps::<0xB1>(v))
                } else {
                    (z, z)
                };
                let mut r = 0usize;
                while r < ROWS {
                    let ai = _mm512_set1_ps(*ap.add(r * 2 + 1));
                    c0[r] = _mm512_fmaddsub_ps(ai, b0_p, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_ps(ai, b1_p, c1[r]);
                    }
                    r += 1;
                }
                let mut r = 0usize;
                while r < ROWS {
                    let ar = _mm512_set1_ps(*ap.add(r * 2));
                    c0[r] = _mm512_fmaddsub_ps(ar, b0, c0[r]);
                    if TWO_COLS {
                        c1[r] = _mm512_fmaddsub_ps(ar, b1, c1[r]);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_tail_c32!(k);
            step_tail_c32!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            _mm_prefetch::<_MM_HINT_T0>(c_ptr.offset((r as isize) * c_rs_f32).cast::<i8>());
        }
        while k < kc {
            step_tail_c32!(k);
            k += 1;
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_ps(alpha_re);
        let ai = _mm512_set1_ps(alpha_im);
        let lanes = nr * 2;
        let (mask0, mask1): (u16, u16) = if lanes <= 16 {
            (((1u32 << lanes) - 1) as u16, 0)
        } else {
            (0xFFFF, ((1u32 << (lanes - 16)) - 1) as u16)
        };
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f32);
            let s0 = if unit_alpha {
                c0[r]
            } else {
                _mm512_fmaddsub_ps(
                    ar,
                    c0[r],
                    _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>(c0[r])),
                )
            };
            let out0 = if add {
                _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), s0)
            } else {
                s0
            };
            _mm512_mask_storeu_ps(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(16);
                let s1 = if unit_alpha {
                    c1[r]
                } else {
                    _mm512_fmaddsub_ps(
                        ar,
                        c1[r],
                        _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>(c1[r])),
                    )
                };
                let out1 = if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), s1)
                } else {
                    s1
                };
                _mm512_mask_storeu_ps(dst1, mask1, out1);
            }
        }
    }
}

/// Register-blocked 2x K-unrolled `12x16` `Complex<f32>` `AVX-512F` microkernel (`24` `__m512`
/// accumulators, 8 interleaved `Complex<f32>` values per ZMM register, pure base `avx512f`
/// using `_mm512_fmaddsub_ps` with zero sign-multiply overhead, lean tail dispatch, and fused
/// masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 24]` (12 interleaved `Complex<f32>`s).
/// - `pb` must point to at least `kc` initialized `[f32; 32]` (16 interleaved `Complex<f32>`s).
/// - `1 <= mc <= 12`, `1 <= nr <= 16`, and `c_rs_f32` is the signed row stride in `f32` elements
///   (`2 * c_rs_complex`). Every target `[0..mc, 0..2*nr]` `f32` lane must be valid for writes
///   (and reads if `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512f_12x16_c32(
    pa: *const [f32; AVX512_C32_MR * 2],
    pb: *const [f32; AVX512_C32_NR * 2],
    kc: usize,
    c_ptr: *mut f32,
    c_rs_f32: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha_re: f32,
    alpha_im: f32,
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_fmaddsub_ps, _mm512_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_permute_ps,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination rows `[0..mc, 0..2*nr]`.
    unsafe {
        if mc != AVX512_C32_MR || nr != AVX512_C32_NR {
            if nr <= 8 {
                if mc <= 4 {
                    avx512f_tail_c32::<4, false>(
                        pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                if mc <= 8 {
                    avx512f_tail_c32::<8, false>(
                        pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                    );
                    return;
                }
                avx512f_tail_c32::<12, false>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 4 {
                avx512f_tail_c32::<4, true>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
            if mc <= 8 {
                avx512f_tail_c32::<8, true>(
                    pa, pb, kc, c_ptr, c_rs_f32, mc, nr, add, alpha_re, alpha_im,
                );
                return;
            }
        }

        let z = _mm512_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        macro_rules! c32_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<f32>();
                let bp = pb.add($idx).cast::<f32>();

                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b0_p = _mm512_permute_ps::<0xB1>(b0);
                let b1_p = _mm512_permute_ps::<0xB1>(b1);

                let a0i = _mm512_set1_ps(*ap.add(1));
                let a1i = _mm512_set1_ps(*ap.add(3));
                c00 = _mm512_fmaddsub_ps(a0i, b0_p, c00);
                c01 = _mm512_fmaddsub_ps(a0i, b1_p, c01);
                let a2i = _mm512_set1_ps(*ap.add(5));
                c10 = _mm512_fmaddsub_ps(a1i, b0_p, c10);
                c11 = _mm512_fmaddsub_ps(a1i, b1_p, c11);
                let a3i = _mm512_set1_ps(*ap.add(7));
                c20 = _mm512_fmaddsub_ps(a2i, b0_p, c20);
                c21 = _mm512_fmaddsub_ps(a2i, b1_p, c21);
                let a4i = _mm512_set1_ps(*ap.add(9));
                c30 = _mm512_fmaddsub_ps(a3i, b0_p, c30);
                c31 = _mm512_fmaddsub_ps(a3i, b1_p, c31);
                let a5i = _mm512_set1_ps(*ap.add(11));
                c40 = _mm512_fmaddsub_ps(a4i, b0_p, c40);
                c41 = _mm512_fmaddsub_ps(a4i, b1_p, c41);
                let a6i = _mm512_set1_ps(*ap.add(13));
                c50 = _mm512_fmaddsub_ps(a5i, b0_p, c50);
                c51 = _mm512_fmaddsub_ps(a5i, b1_p, c51);
                let a7i = _mm512_set1_ps(*ap.add(15));
                c60 = _mm512_fmaddsub_ps(a6i, b0_p, c60);
                c61 = _mm512_fmaddsub_ps(a6i, b1_p, c61);
                let a8i = _mm512_set1_ps(*ap.add(17));
                c70 = _mm512_fmaddsub_ps(a7i, b0_p, c70);
                c71 = _mm512_fmaddsub_ps(a7i, b1_p, c71);
                let a9i = _mm512_set1_ps(*ap.add(19));
                c80 = _mm512_fmaddsub_ps(a8i, b0_p, c80);
                c81 = _mm512_fmaddsub_ps(a8i, b1_p, c81);
                let a10i = _mm512_set1_ps(*ap.add(21));
                c90 = _mm512_fmaddsub_ps(a9i, b0_p, c90);
                c91 = _mm512_fmaddsub_ps(a9i, b1_p, c91);
                let a11i = _mm512_set1_ps(*ap.add(23));
                c10_0 = _mm512_fmaddsub_ps(a10i, b0_p, c10_0);
                c10_1 = _mm512_fmaddsub_ps(a10i, b1_p, c10_1);
                let a0r = _mm512_set1_ps(*ap);
                c11_0 = _mm512_fmaddsub_ps(a11i, b0_p, c11_0);
                c11_1 = _mm512_fmaddsub_ps(a11i, b1_p, c11_1);

                let a1r = _mm512_set1_ps(*ap.add(2));
                c00 = _mm512_fmaddsub_ps(a0r, b0, c00);
                c01 = _mm512_fmaddsub_ps(a0r, b1, c01);
                let a2r = _mm512_set1_ps(*ap.add(4));
                c10 = _mm512_fmaddsub_ps(a1r, b0, c10);
                c11 = _mm512_fmaddsub_ps(a1r, b1, c11);
                let a3r = _mm512_set1_ps(*ap.add(6));
                c20 = _mm512_fmaddsub_ps(a2r, b0, c20);
                c21 = _mm512_fmaddsub_ps(a2r, b1, c21);
                let a4r = _mm512_set1_ps(*ap.add(8));
                c30 = _mm512_fmaddsub_ps(a3r, b0, c30);
                c31 = _mm512_fmaddsub_ps(a3r, b1, c31);
                let a5r = _mm512_set1_ps(*ap.add(10));
                c40 = _mm512_fmaddsub_ps(a4r, b0, c40);
                c41 = _mm512_fmaddsub_ps(a4r, b1, c41);
                let a6r = _mm512_set1_ps(*ap.add(12));
                c50 = _mm512_fmaddsub_ps(a5r, b0, c50);
                c51 = _mm512_fmaddsub_ps(a5r, b1, c51);
                let a7r = _mm512_set1_ps(*ap.add(14));
                c60 = _mm512_fmaddsub_ps(a6r, b0, c60);
                c61 = _mm512_fmaddsub_ps(a6r, b1, c61);
                let a8r = _mm512_set1_ps(*ap.add(16));
                c70 = _mm512_fmaddsub_ps(a7r, b0, c70);
                c71 = _mm512_fmaddsub_ps(a7r, b1, c71);
                let a9r = _mm512_set1_ps(*ap.add(18));
                c80 = _mm512_fmaddsub_ps(a8r, b0, c80);
                c81 = _mm512_fmaddsub_ps(a8r, b1, c81);
                let a10r = _mm512_set1_ps(*ap.add(20));
                c90 = _mm512_fmaddsub_ps(a9r, b0, c90);
                c91 = _mm512_fmaddsub_ps(a9r, b1, c91);
                let a11r = _mm512_set1_ps(*ap.add(22));
                c10_0 = _mm512_fmaddsub_ps(a10r, b0, c10_0);
                c10_1 = _mm512_fmaddsub_ps(a10r, b1, c10_1);
                c11_0 = _mm512_fmaddsub_ps(a11r, b0, c11_0);
                c11_1 = _mm512_fmaddsub_ps(a11r, b1, c11_1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc.saturating_sub(12);
        while k + 1 < kc_pref {
            let pa_pf = pa.add(k + 12).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            c32_step!(k);
            c32_step!(k + 1);
            k += 2;
        }
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs_f32).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(dst);
            _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
        }
        while k + 1 < kc {
            c32_step!(k);
            c32_step!(k + 1);
            k += 2;
        }
        if k < kc {
            c32_step!(k);
        }

        let unit_alpha = alpha_re == 1.0 && alpha_im == 0.0;
        let ar = _mm512_set1_ps(alpha_re);
        let ai = _mm512_set1_ps(alpha_im);

        macro_rules! scale_c32 {
            ($v:expr) => {
                if unit_alpha {
                    $v
                } else {
                    _mm512_fmaddsub_ps(ar, $v, _mm512_mul_ps(ai, _mm512_permute_ps::<0xB1>($v)))
                }
            };
        }

        if mc == AVX512_C32_MR && nr == AVX512_C32_NR {
            macro_rules! store_full_row {
                ($r:expr, $v0:ident, $v1:ident) => {{
                    let dst = c_ptr.offset(($r as isize) * c_rs_f32);
                    let s0 = scale_c32!($v0);
                    let s1 = scale_c32!($v1);
                    if add {
                        _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), s0));
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_add_ps(_mm512_loadu_ps(dst.add(16)), s1),
                        );
                    } else {
                        _mm512_storeu_ps(dst, s0);
                        _mm512_storeu_ps(dst.add(16), s1);
                    }
                }};
            }

            store_full_row!(0, c00, c01);
            store_full_row!(1, c10, c11);
            store_full_row!(2, c20, c21);
            store_full_row!(3, c30, c31);
            store_full_row!(4, c40, c41);
            store_full_row!(5, c50, c51);
            store_full_row!(6, c60, c61);
            store_full_row!(7, c70, c71);
            store_full_row!(8, c80, c81);
            store_full_row!(9, c90, c91);
            store_full_row!(10, c10_0, c10_1);
            store_full_row!(11, c11_0, c11_1);
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let lanes = nr * 2;
            let (mask0, mask1): (u16, u16) = if lanes <= 16 {
                (((1u32 << lanes) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (lanes - 16)) - 1) as u16)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs_f32);
                let s0 = scale_c32!(v0);
                let out0 = if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), s0)
                } else {
                    s0
                };
                _mm512_mask_storeu_ps(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let s1 = scale_c32!(v1);
                    let out1 = if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), s1)
                    } else {
                        s1
                    };
                    _mm512_mask_storeu_ps(dst1, mask1, out1);
                }
            }
        }
    }
}

/// In-register `8x8` `f64` transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn transpose_8x8_f64_avx512(
    a0: core::arch::x86_64::__m512d,
    a1: core::arch::x86_64::__m512d,
    a2: core::arch::x86_64::__m512d,
    a3: core::arch::x86_64::__m512d,
    a4: core::arch::x86_64::__m512d,
    a5: core::arch::x86_64::__m512d,
    a6: core::arch::x86_64::__m512d,
    a7: core::arch::x86_64::__m512d,
) -> [core::arch::x86_64::__m512d; 8] {
    use core::arch::x86_64::{_mm512_shuffle_f64x2, _mm512_unpackhi_pd, _mm512_unpacklo_pd};

    let t0 = _mm512_unpacklo_pd(a0, a1);
    let t1 = _mm512_unpackhi_pd(a0, a1);
    let t2 = _mm512_unpacklo_pd(a2, a3);
    let t3 = _mm512_unpackhi_pd(a2, a3);
    let t4 = _mm512_unpacklo_pd(a4, a5);
    let t5 = _mm512_unpackhi_pd(a4, a5);
    let t6 = _mm512_unpacklo_pd(a6, a7);
    let t7 = _mm512_unpackhi_pd(a6, a7);

    let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
    let u1 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
    let u2 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
    let u3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
    let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
    let u5 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
    let u6 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
    let u7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);

    [
        _mm512_shuffle_f64x2::<0x88>(u0, u4),
        _mm512_shuffle_f64x2::<0x88>(u2, u6),
        _mm512_shuffle_f64x2::<0x88>(u1, u5),
        _mm512_shuffle_f64x2::<0x88>(u3, u7),
        _mm512_shuffle_f64x2::<0xDD>(u0, u4),
        _mm512_shuffle_f64x2::<0xDD>(u2, u6),
        _mm512_shuffle_f64x2::<0xDD>(u1, u5),
        _mm512_shuffle_f64x2::<0xDD>(u3, u7),
    ]
}

/// In-register `4x4` `Complex<f64>` (128-bit lane) transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn transpose_4x4_c64_avx512(
    r0: core::arch::x86_64::__m512d,
    r1: core::arch::x86_64::__m512d,
    r2: core::arch::x86_64::__m512d,
    r3: core::arch::x86_64::__m512d,
) -> [core::arch::x86_64::__m512d; 4] {
    use core::arch::x86_64::_mm512_shuffle_f64x2;

    let t0 = _mm512_shuffle_f64x2::<0x44>(r0, r1);
    let t1 = _mm512_shuffle_f64x2::<0xEE>(r0, r1);
    let t2 = _mm512_shuffle_f64x2::<0x44>(r2, r3);
    let t3 = _mm512_shuffle_f64x2::<0xEE>(r2, r3);

    [
        _mm512_shuffle_f64x2::<0x88>(t0, t2),
        _mm512_shuffle_f64x2::<0xDD>(t0, t2),
        _mm512_shuffle_f64x2::<0x88>(t1, t3),
        _mm512_shuffle_f64x2::<0xDD>(t1, t3),
    ]
}

/// In-register `16x16` `f32` transpose using pure `AVX-512F`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn transpose_16x16_f32_avx512(
    r: [core::arch::x86_64::__m512; 16],
) -> [core::arch::x86_64::__m512; 16] {
    use core::arch::x86_64::{
        _mm512_castpd_ps, _mm512_castps_pd, _mm512_shuffle_f32x4, _mm512_unpackhi_pd,
        _mm512_unpackhi_ps, _mm512_unpacklo_pd, _mm512_unpacklo_ps,
    };

    macro_rules! group4 {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {{
            let t0 = _mm512_castps_pd(_mm512_unpacklo_ps($a, $b));
            let t1 = _mm512_castps_pd(_mm512_unpackhi_ps($a, $b));
            let t2 = _mm512_castps_pd(_mm512_unpacklo_ps($c, $d));
            let t3 = _mm512_castps_pd(_mm512_unpackhi_ps($c, $d));
            [
                _mm512_castpd_ps(_mm512_unpacklo_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t0, t2)),
                _mm512_castpd_ps(_mm512_unpacklo_pd(t1, t3)),
                _mm512_castpd_ps(_mm512_unpackhi_pd(t1, t3)),
            ]
        }};
    }

    let g0 = group4!(r[0], r[1], r[2], r[3]);
    let g1 = group4!(r[4], r[5], r[6], r[7]);
    let g2 = group4!(r[8], r[9], r[10], r[11]);
    let g3 = group4!(r[12], r[13], r[14], r[15]);

    macro_rules! combine_quad {
        ($m:expr) => {{
            let v0 = _mm512_shuffle_f32x4::<0x88>(g0[$m], g1[$m]);
            let v1 = _mm512_shuffle_f32x4::<0xDD>(g0[$m], g1[$m]);
            let v2 = _mm512_shuffle_f32x4::<0x88>(g2[$m], g3[$m]);
            let v3 = _mm512_shuffle_f32x4::<0xDD>(g2[$m], g3[$m]);
            (
                _mm512_shuffle_f32x4::<0x88>(v0, v2),
                _mm512_shuffle_f32x4::<0x88>(v1, v3),
                _mm512_shuffle_f32x4::<0xDD>(v0, v2),
                _mm512_shuffle_f32x4::<0xDD>(v1, v3),
            )
        }};
    }

    let (c0, c4, c8, c12) = combine_quad!(0);
    let (c1, c5, c9, c13) = combine_quad!(1);
    let (c2, c6, c10, c14) = combine_quad!(2);
    let (c3, c7, c11, c15) = combine_quad!(3);

    [
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15,
    ]
}

/// Pack a K-major `f64` micro-panel (`inner` rows of `MR` elements) using `AVX-512F`.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[r * rs + k * cs]` for
///   `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR` `f64` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_f64_avx512<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm256_loadu_pd, _mm256_permute2f128_pd, _mm256_storeu_pd, _mm256_unpackhi_pd,
        _mm256_unpacklo_pd, _mm512_loadu_pd, _mm512_mask_loadu_pd, _mm512_mask_storeu_pd,
        _mm512_maskz_loadu_pd, _mm512_set1_pd, _mm512_storeu_pd,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` logical cells, and disjoint writable `out[0..inner*MR]`.
    unsafe {
        if rs == 1 {
            let full_vec = rows / 8;
            let rem_rows = rows - full_vec * 8;
            let rem_mask = if rem_rows > 0 {
                ((1u16 << rem_rows) - 1) as u8
            } else {
                0
            };
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 8 <= rows {
                    _mm512_storeu_pd(dst.add(r), _mm512_loadu_pd(src.add(r)));
                    r += 8;
                }
                if r < MR {
                    let fill = _mm512_set1_pd(src.add(rows - 1).read());
                    if rem_mask != 0 {
                        let v = _mm512_mask_loadu_pd(fill, rem_mask, src.add(r));
                        if r + 8 <= MR {
                            _mm512_storeu_pd(dst.add(r), v);
                            r += 8;
                        } else {
                            let st_mask = ((1u16 << (MR - r)) - 1) as u8;
                            _mm512_mask_storeu_pd(dst.add(r), st_mask, v);
                            r = MR;
                        }
                    }
                    while r + 8 <= MR {
                        _mm512_storeu_pd(dst.add(r), fill);
                        r += 8;
                    }
                    if r < MR {
                        let st_mask = ((1u16 << (MR - r)) - 1) as u8;
                        _mm512_mask_storeu_pd(dst.add(r), st_mask, fill);
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let cols = transpose_8x8_f64_avx512(
                        _mm512_loadu_pd(p0.add(k)),
                        _mm512_loadu_pd(p1.add(k)),
                        _mm512_loadu_pd(p2.add(k)),
                        _mm512_loadu_pd(p3.add(k)),
                        _mm512_loadu_pd(p4.add(k)),
                        _mm512_loadu_pd(p5.add(k)),
                        _mm512_loadu_pd(p6.add(k)),
                        _mm512_loadu_pd(p7.add(k)),
                    );
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * MR + rb), col);
                    }
                    k += 8;
                }
                if k < inner {
                    let k_rem = inner - k;
                    let k_mask = ((1u16 << k_rem) - 1) as u8;
                    let cols = transpose_8x8_f64_avx512(
                        _mm512_maskz_loadu_pd(k_mask, p0.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p1.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p2.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p3.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p4.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p5.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p6.add(k)),
                        _mm512_maskz_loadu_pd(k_mask, p7.add(k)),
                    );
                    for (t, &col) in cols.iter().enumerate().take(k_rem) {
                        _mm512_storeu_pd(out.add((k + t) * MR + rb), col);
                    }
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let a0 = _mm256_loadu_pd(p0.add(k));
                    let a1 = _mm256_loadu_pd(p1.add(k));
                    let a2 = _mm256_loadu_pd(p2.add(k));
                    let a3 = _mm256_loadu_pd(p3.add(k));
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_pd(out.add(k * MR + rb), _mm256_permute2f128_pd::<0x20>(t0, t2));
                    _mm256_storeu_pd(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f32` micro-panel (`inner` rows of `MR` elements) using `AVX-512F`.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[r * rs + k * cs]` for
///   `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR` `f32` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_f32_avx512<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm_loadu_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm512_loadu_ps, _mm512_mask_loadu_ps,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` logical cells, and disjoint writable `out[0..inner*MR]`.
    unsafe {
        if rs == 1 {
            let full_vec = rows / 16;
            let rem_rows = rows - full_vec * 16;
            let rem_mask = if rem_rows > 0 {
                ((1u32 << rem_rows) - 1) as u16
            } else {
                0
            };
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 16 <= rows {
                    _mm512_storeu_ps(dst.add(r), _mm512_loadu_ps(src.add(r)));
                    r += 16;
                }
                if r < MR {
                    let fill = _mm512_set1_ps(src.add(rows - 1).read());
                    if rem_mask != 0 {
                        let v = _mm512_mask_loadu_ps(fill, rem_mask, src.add(r));
                        if r + 16 <= MR {
                            _mm512_storeu_ps(dst.add(r), v);
                            r += 16;
                        } else {
                            let st_mask = ((1u32 << (MR - r)) - 1) as u16;
                            _mm512_mask_storeu_ps(dst.add(r), st_mask, v);
                            r = MR;
                        }
                    }
                    while r + 16 <= MR {
                        _mm512_storeu_ps(dst.add(r), fill);
                        r += 16;
                    }
                    if r < MR {
                        let st_mask = ((1u32 << (MR - r)) - 1) as u16;
                        _mm512_mask_storeu_ps(dst.add(r), st_mask, fill);
                    }
                }
            }
        } else if MR == 12 {
            // Single-pass 512-bit 16x16 transpose for MR=12 (A micro-panels) using k-masked
            // 12-lane stores (`0x0FFF`) — replaces 8x8 + 4x4 dual passes and scalar K-tails!
            debug_assert_eq!(cs, 1);
            let ps: [*const f32; 12] = core::array::from_fn(|t| source.add(t.min(rows - 1) * rs));
            let z = _mm512_setzero_ps();
            let mut k = 0usize;
            while k + 16 <= inner {
                let loaded = [
                    _mm512_loadu_ps(ps[0].add(k)),
                    _mm512_loadu_ps(ps[1].add(k)),
                    _mm512_loadu_ps(ps[2].add(k)),
                    _mm512_loadu_ps(ps[3].add(k)),
                    _mm512_loadu_ps(ps[4].add(k)),
                    _mm512_loadu_ps(ps[5].add(k)),
                    _mm512_loadu_ps(ps[6].add(k)),
                    _mm512_loadu_ps(ps[7].add(k)),
                    _mm512_loadu_ps(ps[8].add(k)),
                    _mm512_loadu_ps(ps[9].add(k)),
                    _mm512_loadu_ps(ps[10].add(k)),
                    _mm512_loadu_ps(ps[11].add(k)),
                    z,
                    z,
                    z,
                    z,
                ];
                let cols = transpose_16x16_f32_avx512(loaded);
                for (t, &col) in cols.iter().enumerate() {
                    _mm512_mask_storeu_ps(out.add((k + t) * 12), 0x0FFF, col);
                }
                k += 16;
            }
            if k < inner {
                let k_rem = inner - k;
                let k_mask = ((1u32 << k_rem) - 1) as u16;
                let loaded = [
                    _mm512_maskz_loadu_ps(k_mask, ps[0].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[1].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[2].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[3].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[4].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[5].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[6].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[7].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[8].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[9].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[10].add(k)),
                    _mm512_maskz_loadu_ps(k_mask, ps[11].add(k)),
                    z,
                    z,
                    z,
                    z,
                ];
                let cols = transpose_16x16_f32_avx512(loaded);
                for (t, &col) in cols.iter().enumerate().take(k_rem) {
                    _mm512_mask_storeu_ps(out.add((k + t) * 12), 0x0FFF, col);
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 16 <= MR {
                let ps: [*const f32; 16] =
                    core::array::from_fn(|t| source.add((rb + t).min(rows - 1) * rs));
                let mut k = 0usize;
                while k + 16 <= inner {
                    let loaded = core::array::from_fn(|t| _mm512_loadu_ps(ps[t].add(k)));
                    let cols = transpose_16x16_f32_avx512(loaded);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_ps(out.add((k + t) * MR + rb), col);
                    }
                    k += 16;
                }
                if k < inner {
                    let k_rem = inner - k;
                    let k_mask = ((1u32 << k_rem) - 1) as u16;
                    let loaded =
                        core::array::from_fn(|t| _mm512_maskz_loadu_ps(k_mask, ps[t].add(k)));
                    let cols = transpose_16x16_f32_avx512(loaded);
                    for (t, &col) in cols.iter().enumerate().take(k_rem) {
                        _mm512_storeu_ps(out.add((k + t) * MR + rb), col);
                    }
                }
                rb += 16;
            }
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let r0 = _mm256_loadu_ps(p0.add(k));
                    let r1 = _mm256_loadu_ps(p1.add(k));
                    let r2 = _mm256_loadu_ps(p2.add(k));
                    let r3 = _mm256_loadu_ps(p3.add(k));
                    let r4 = _mm256_loadu_ps(p4.add(k));
                    let r5 = _mm256_loadu_ps(p5.add(k));
                    let r6 = _mm256_loadu_ps(p6.add(k));
                    let r7 = _mm256_loadu_ps(p7.add(k));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(out.add(k * MR + rb), _mm256_permute2f128_ps::<0x20>(u0, u4));
                    _mm256_storeu_ps(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u3, u7),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 4) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u0, u4),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 5) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 6) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 7) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u3, u7),
                    );
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    dst.add(4).write(p4.add(k).read());
                    dst.add(5).write(p5.add(k).read());
                    dst.add(6).write(p6.add(k).read());
                    dst.add(7).write(p7.add(k).read());
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let r0 = _mm_loadu_ps(p0.add(k));
                    let r1 = _mm_loadu_ps(p1.add(k));
                    let r2 = _mm_loadu_ps(p2.add(k));
                    let r3 = _mm_loadu_ps(p3.add(k));
                    let t0 = _mm_unpacklo_ps(r0, r1);
                    let t1 = _mm_unpackhi_ps(r0, r1);
                    let t2 = _mm_unpacklo_ps(r2, r3);
                    let t3 = _mm_unpackhi_ps(r2, r3);
                    _mm_storeu_ps(out.add(k * MR + rb), _mm_shuffle_ps::<0x44>(t0, t2));
                    _mm_storeu_ps(out.add((k + 1) * MR + rb), _mm_shuffle_ps::<0xEE>(t0, t2));
                    _mm_storeu_ps(out.add((k + 2) * MR + rb), _mm_shuffle_ps::<0x44>(t1, t3));
                    _mm_storeu_ps(out.add((k + 3) * MR + rb), _mm_shuffle_ps::<0xEE>(t1, t3));
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `Complex<f64>` micro-panel (`inner` rows of `MR` complex elements = `2*MR` `f64`s)
/// using pure `AVX-512F`, optionally conjugating on the fly.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `source` points to `Complex<f64>` laid out as `[f64; 2]` with complex strides `rs`, `cs`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[(r * rs + k * cs) * 2 .. +2]`
///   for `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR * 2` `f64` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_c64_avx512<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    conj: bool,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_loadu_pd, _mm512_set_epi64,
        _mm512_storeu_pd, _mm512_xor_si512,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` complex cells, and disjoint writable `out[0..inner*MR*2]`.
    unsafe {
        let conj_mask = _mm512_set_epi64(i64::MIN, 0, i64::MIN, 0, i64::MIN, 0, i64::MIN, 0);
        let rs2 = rs * 2;
        let cs2 = cs * 2;
        let mr2 = MR * 2;

        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs2);
                let dst = out.add(k * mr2);
                let mut r = 0usize;
                while r + 4 <= rows {
                    let mut v = _mm512_loadu_pd(src.add(r * 2));
                    if conj {
                        v = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(v),
                            conj_mask,
                        ));
                    }
                    _mm512_storeu_pd(dst.add(r * 2), v);
                    r += 4;
                }
                while r < rows {
                    let re = src.add(r * 2).read();
                    let im = src.add(r * 2 + 1).read();
                    dst.add(r * 2).write(re);
                    dst.add(r * 2 + 1).write(if conj { -im } else { im });
                    r += 1;
                }
                if rows < MR {
                    let last_re = src.add((rows - 1) * 2).read();
                    let last_im = src.add((rows - 1) * 2 + 1).read();
                    let last_im = if conj { -last_im } else { last_im };
                    while r < MR {
                        dst.add(r * 2).write(last_re);
                        dst.add(r * 2 + 1).write(last_im);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let mut r0 = _mm512_loadu_pd(p0.add(k * 2));
                    let mut r1 = _mm512_loadu_pd(p1.add(k * 2));
                    let mut r2 = _mm512_loadu_pd(p2.add(k * 2));
                    let mut r3 = _mm512_loadu_pd(p3.add(k * 2));
                    if conj {
                        r0 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r0),
                            conj_mask,
                        ));
                        r1 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r1),
                            conj_mask,
                        ));
                        r2 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r2),
                            conj_mask,
                        ));
                        r3 = _mm512_castsi512_pd(_mm512_xor_si512(
                            _mm512_castpd_si512(r3),
                            conj_mask,
                        ));
                    }
                    let cols = transpose_4x4_c64_avx512(r0, r1, r2, r3);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * mr2 + rb * 2), col);
                    }
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs2);
                for k in 0..inner {
                    let re = pr.add(k * 2).read();
                    let im = pr.add(k * 2 + 1).read();
                    let dst = out.add(k * mr2 + rb * 2);
                    dst.write(re);
                    dst.add(1).write(if conj { -im } else { im });
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `Complex<f32>` micro-panel (`inner` rows of `MR` complex elements = `2*MR` `f32`s)
/// using pure `AVX-512F`, optionally conjugating on the fly.
///
/// # Safety
/// - The executing CPU must support `avx512f`.
/// - `source` points to `Complex<f32>` laid out as `[f32; 2]` with complex strides `rs`, `cs`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, and every `source[(r * rs + k * cs) * 2 .. +2]`
///   for `r < rows, k < inner` must be readable.
/// - `out` must be disjoint and writable for `inner * MR * 2` `f32` elements.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn pack_c32_avx512<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    conj: bool,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_ps, _mm256_permute2f128_pd,
        _mm256_set_epi32, _mm256_storeu_ps, _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm256_xor_ps,
        _mm512_castpd_si512, _mm512_castps_pd, _mm512_castsi512_pd, _mm512_castsi512_ps,
        _mm512_loadu_pd, _mm512_loadu_ps, _mm512_set_epi32, _mm512_storeu_pd, _mm512_storeu_ps,
        _mm512_xor_si512,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx512f`, valid non-negative strides (`rs == 1 || cs == 1`),
    // readable `[0..rows, 0..inner]` complex cells, and disjoint writable `out[0..inner*MR*2]`.
    unsafe {
        let conj_mask = _mm512_set_epi32(
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
        );
        let conj_mask_256 = core::arch::x86_64::_mm256_castsi256_ps(_mm256_set_epi32(
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
            i32::MIN,
            0,
        ));
        let rs2 = rs * 2;
        let cs2 = cs * 2;
        let mr2 = MR * 2;

        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs2);
                let dst = out.add(k * mr2);
                let mut r = 0usize;
                while r + 8 <= rows {
                    let mut v = _mm512_loadu_ps(src.add(r * 2));
                    if conj {
                        v = _mm512_castsi512_ps(_mm512_xor_si512(
                            _mm512_castpd_si512(_mm512_castps_pd(v)),
                            conj_mask,
                        ));
                    }
                    _mm512_storeu_ps(dst.add(r * 2), v);
                    r += 8;
                }
                if r + 4 <= rows {
                    let mut v = _mm256_loadu_ps(src.add(r * 2));
                    if conj {
                        v = _mm256_xor_ps(v, conj_mask_256);
                    }
                    _mm256_storeu_ps(dst.add(r * 2), v);
                    r += 4;
                }
                while r < rows {
                    let re = src.add(r * 2).read();
                    let im = src.add(r * 2 + 1).read();
                    dst.add(r * 2).write(re);
                    dst.add(r * 2 + 1).write(if conj { -im } else { im });
                    r += 1;
                }
                if rows < MR {
                    let last_re = src.add((rows - 1) * 2).read();
                    let last_im = src.add((rows - 1) * 2 + 1).read();
                    let last_im = if conj { -last_im } else { last_im };
                    while r < MR {
                        dst.add(r * 2).write(last_re);
                        dst.add(r * 2 + 1).write(last_im);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            // Each Complex<f32> is 64 bits, so 8x8 Complex<f32> transpose reuses `transpose_8x8_f64_avx512`.
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let p4 = source.add((rb + 4).min(rows - 1) * rs2);
                let p5 = source.add((rb + 5).min(rows - 1) * rs2);
                let p6 = source.add((rb + 6).min(rows - 1) * rs2);
                let p7 = source.add((rb + 7).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 8 <= inner {
                    macro_rules! load_c32_row {
                        ($p:expr) => {{
                            let v = _mm512_loadu_pd($p.add(k * 2).cast::<f64>());
                            if conj {
                                _mm512_castsi512_pd(_mm512_xor_si512(
                                    _mm512_castpd_si512(v),
                                    conj_mask,
                                ))
                            } else {
                                v
                            }
                        }};
                    }
                    let cols = transpose_8x8_f64_avx512(
                        load_c32_row!(p0),
                        load_c32_row!(p1),
                        load_c32_row!(p2),
                        load_c32_row!(p3),
                        load_c32_row!(p4),
                        load_c32_row!(p5),
                        load_c32_row!(p6),
                        load_c32_row!(p7),
                    );
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_storeu_pd(out.add((k + t) * mr2 + rb * 2).cast::<f64>(), col);
                    }
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3, p4, p5, p6, p7].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs2);
                let p1 = source.add((rb + 1).min(rows - 1) * rs2);
                let p2 = source.add((rb + 2).min(rows - 1) * rs2);
                let p3 = source.add((rb + 3).min(rows - 1) * rs2);
                let mut k = 0usize;
                while k + 4 <= inner {
                    macro_rules! load_c32_row4 {
                        ($p:expr) => {{
                            let v = _mm256_loadu_ps($p.add(k * 2));
                            _mm256_castps_pd(if conj {
                                _mm256_xor_ps(v, conj_mask_256)
                            } else {
                                v
                            })
                        }};
                    }
                    let a0 = load_c32_row4!(p0);
                    let a1 = load_c32_row4!(p1);
                    let a2 = load_c32_row4!(p2);
                    let a3 = load_c32_row4!(p3);
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_ps(
                        out.add(k * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t0, t2)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 1) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x20>(t1, t3)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t0, t2)),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * mr2 + rb * 2),
                        _mm256_castpd_ps(_mm256_permute2f128_pd::<0x31>(t1, t3)),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * mr2 + rb * 2);
                    for (t, p) in [p0, p1, p2, p3].into_iter().enumerate() {
                        let re = p.add(k * 2).read();
                        let im = p.add(k * 2 + 1).read();
                        dst.add(t * 2).write(re);
                        dst.add(t * 2 + 1).write(if conj { -im } else { im });
                    }
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs2);
                for k in 0..inner {
                    let re = pr.add(k * 2).read();
                    let im = pr.add(k * 2 + 1).read();
                    let dst = out.add(k * mr2 + rb * 2);
                    dst.write(re);
                    dst.add(1).write(if conj { -im } else { im });
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f64` micro-panel using `AVX2` (fallback when `AVX-512F` is absent).
///
/// # Safety
/// - The executing CPU must support `avx2`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, readable `[0..rows, 0..inner]`, writable `out`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_f64_avx2<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    use core::arch::x86_64::{
        _mm256_loadu_pd, _mm256_permute2f128_pd, _mm256_storeu_pd, _mm256_unpackhi_pd,
        _mm256_unpacklo_pd,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx2`, valid non-negative strides, and bounds.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 4 <= rows {
                    _mm256_storeu_pd(dst.add(r), _mm256_loadu_pd(src.add(r)));
                    r += 4;
                }
                while r < rows {
                    dst.add(r).write(src.add(r).read());
                    r += 1;
                }
                if rows < MR {
                    let last = src.add(rows - 1).read();
                    while r < MR {
                        dst.add(r).write(last);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let a0 = _mm256_loadu_pd(p0.add(k));
                    let a1 = _mm256_loadu_pd(p1.add(k));
                    let a2 = _mm256_loadu_pd(p2.add(k));
                    let a3 = _mm256_loadu_pd(p3.add(k));
                    let t0 = _mm256_unpacklo_pd(a0, a1);
                    let t1 = _mm256_unpackhi_pd(a0, a1);
                    let t2 = _mm256_unpacklo_pd(a2, a3);
                    let t3 = _mm256_unpackhi_pd(a2, a3);
                    _mm256_storeu_pd(out.add(k * MR + rb), _mm256_permute2f128_pd::<0x20>(t0, t2));
                    _mm256_storeu_pd(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                    );
                    _mm256_storeu_pd(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                    );
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

/// Pack a K-major `f32` micro-panel using `AVX2` (fallback when `AVX-512F` is absent).
///
/// # Safety
/// - The executing CPU must support `avx2`.
/// - `0 < rows <= MR`, `rs == 1 || cs == 1`, readable `[0..rows, 0..inner]`, writable `out`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pack_f32_avx2<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    use core::arch::x86_64::{
        _mm_loadu_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };

    if inner == 0 {
        return;
    }

    // SAFETY: Caller guarantees `avx2`, valid non-negative strides, and bounds.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0usize;
                while r + 8 <= rows {
                    _mm256_storeu_ps(dst.add(r), _mm256_loadu_ps(src.add(r)));
                    r += 8;
                }
                if r + 4 <= rows {
                    _mm_storeu_ps(dst.add(r), _mm_loadu_ps(src.add(r)));
                    r += 4;
                }
                while r < rows {
                    dst.add(r).write(src.add(r).read());
                    r += 1;
                }
                if rows < MR {
                    let last = src.add(rows - 1).read();
                    while r < MR {
                        dst.add(r).write(last);
                        r += 1;
                    }
                }
            }
        } else {
            debug_assert_eq!(cs, 1);
            let mut rb = 0usize;
            while rb + 8 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let p4 = source.add((rb + 4).min(rows - 1) * rs);
                let p5 = source.add((rb + 5).min(rows - 1) * rs);
                let p6 = source.add((rb + 6).min(rows - 1) * rs);
                let p7 = source.add((rb + 7).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 8 <= inner {
                    let r0 = _mm256_loadu_ps(p0.add(k));
                    let r1 = _mm256_loadu_ps(p1.add(k));
                    let r2 = _mm256_loadu_ps(p2.add(k));
                    let r3 = _mm256_loadu_ps(p3.add(k));
                    let r4 = _mm256_loadu_ps(p4.add(k));
                    let r5 = _mm256_loadu_ps(p5.add(k));
                    let r6 = _mm256_loadu_ps(p6.add(k));
                    let r7 = _mm256_loadu_ps(p7.add(k));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(out.add(k * MR + rb), _mm256_permute2f128_ps::<0x20>(u0, u4));
                    _mm256_storeu_ps(
                        out.add((k + 1) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 2) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 3) * MR + rb),
                        _mm256_permute2f128_ps::<0x20>(u3, u7),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 4) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u0, u4),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 5) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u1, u5),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 6) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u2, u6),
                    );
                    _mm256_storeu_ps(
                        out.add((k + 7) * MR + rb),
                        _mm256_permute2f128_ps::<0x31>(u3, u7),
                    );
                    k += 8;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    dst.add(4).write(p4.add(k).read());
                    dst.add(5).write(p5.add(k).read());
                    dst.add(6).write(p6.add(k).read());
                    dst.add(7).write(p7.add(k).read());
                    k += 1;
                }
                rb += 8;
            }
            while rb + 4 <= MR {
                let p0 = source.add(rb.min(rows - 1) * rs);
                let p1 = source.add((rb + 1).min(rows - 1) * rs);
                let p2 = source.add((rb + 2).min(rows - 1) * rs);
                let p3 = source.add((rb + 3).min(rows - 1) * rs);
                let mut k = 0usize;
                while k + 4 <= inner {
                    let r0 = _mm_loadu_ps(p0.add(k));
                    let r1 = _mm_loadu_ps(p1.add(k));
                    let r2 = _mm_loadu_ps(p2.add(k));
                    let r3 = _mm_loadu_ps(p3.add(k));
                    let t0 = _mm_unpacklo_ps(r0, r1);
                    let t1 = _mm_unpackhi_ps(r0, r1);
                    let t2 = _mm_unpacklo_ps(r2, r3);
                    let t3 = _mm_unpackhi_ps(r2, r3);
                    _mm_storeu_ps(out.add(k * MR + rb), _mm_shuffle_ps::<0x44>(t0, t2));
                    _mm_storeu_ps(out.add((k + 1) * MR + rb), _mm_shuffle_ps::<0xEE>(t0, t2));
                    _mm_storeu_ps(out.add((k + 2) * MR + rb), _mm_shuffle_ps::<0x44>(t1, t3));
                    _mm_storeu_ps(out.add((k + 3) * MR + rb), _mm_shuffle_ps::<0xEE>(t1, t3));
                    k += 4;
                }
                while k < inner {
                    let dst = out.add(k * MR + rb);
                    dst.write(p0.add(k).read());
                    dst.add(1).write(p1.add(k).read());
                    dst.add(2).write(p2.add(k).read());
                    dst.add(3).write(p3.add(k).read());
                    k += 1;
                }
                rb += 4;
            }
            while rb < MR {
                let pr = source.add(rb.min(rows - 1) * rs);
                for k in 0..inner {
                    out.add(k * MR + rb).write(pr.add(k).read());
                }
                rb += 1;
            }
        }
    }
}

// ============================================================================
// Native Zen 5 `AVX-512 BF16` (`vdpbf16ps`) Hardware BF16 -> FP32 GEMM
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[repr(C, align(64))]
struct AlignedBuf<T, const N: usize>([core::mem::MaybeUninit<T>; N]);

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512bf16_tail_f32<const ROWS: usize, const TWO_COLS: bool>(
    pa: *const [u32; AVX512_BF16_MR],
    pb: *const [u32; AVX512_BF16_NR],
    kc2: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        __m512bh, _MM_HINT_T0, _mm_prefetch, _mm256_add_ps, _mm256_fmadd_ps, _mm256_mask_storeu_ps,
        _mm256_maskz_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm512_add_ps,
        _mm512_castps512_ps256, _mm512_dpbf16_ps, _mm512_fmadd_ps, _mm512_loadu_si512,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps,
    };

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl + avx512bf16`, `1 <= mc <= ROWS <= 12`,
    // `1 <= nr <= 32` (`nr <= 16` when `!TWO_COLS`), `kc2` readable VNNI-2 panels, and writable `c_ptr`.
    unsafe {
        let z = _mm512_setzero_ps();
        let mut c0 = [z; ROWS];
        let mut c1 = [z; ROWS];

        macro_rules! step_bf16_tail {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<i32>();
                let bp = pb.add($idx).cast::<core::arch::x86_64::__m512i>();
                let b0: __m512bh = core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                    _mm512_loadu_si512(bp),
                );
                let b1: __m512bh = if TWO_COLS {
                    core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                        _mm512_loadu_si512(bp.add(1)),
                    )
                } else {
                    b0
                };
                let mut r = 0usize;
                while r < ROWS {
                    let a: __m512bh = core::mem::transmute::<core::arch::x86_64::__m512i, __m512bh>(
                        _mm512_set1_epi32(*ap.add(r)),
                    );
                    c0[r] = _mm512_dpbf16_ps(c0[r], a, b0);
                    if TWO_COLS {
                        c1[r] = _mm512_dpbf16_ps(c1[r], a, b1);
                    }
                    r += 1;
                }
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc2.saturating_sub(12);
        while k + 3 < kc_pref {
            _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 12).cast::<i8>());
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 12).cast::<i8>());
            step_bf16_tail!(k);
            step_bf16_tail!(k + 1);
            step_bf16_tail!(k + 2);
            step_bf16_tail!(k + 3);
            k += 4;
        }
        while k + 1 < kc2 {
            step_bf16_tail!(k);
            step_bf16_tail!(k + 1);
            k += 2;
        }
        if k < kc2 {
            step_bf16_tail!(k);
        }

        let unit_alpha = alpha == 1.0;
        if !TWO_COLS && nr <= 8 {
            // AVX-512VL 256-bit k-masked store avoids 512-bit split-cacheline overhead on narrow tails.
            let va256 = _mm256_set1_ps(alpha);
            let mask8 = ((1u16 << nr) - 1) as u8;
            for (r, &cv) in c0.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let v0 = _mm512_castps512_ps256(cv);
                let out0 = if unit_alpha {
                    if add {
                        _mm256_add_ps(_mm256_maskz_loadu_ps(mask8, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm256_fmadd_ps(va256, v0, _mm256_maskz_loadu_ps(mask8, dst))
                } else {
                    _mm256_mul_ps(va256, v0)
                };
                _mm256_mask_storeu_ps(dst, mask8, out0);
            }
            return;
        }

        let va = _mm512_set1_ps(alpha);
        let (mask0, mask1): (u16, u16) = if nr <= 16 {
            (((1u32 << nr) - 1) as u16, 0)
        } else {
            (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
        };
        for r in 0..mc {
            let dst = c_ptr.offset((r as isize) * c_rs);
            let out0 = if unit_alpha {
                if add {
                    _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), c0[r])
                } else {
                    c0[r]
                }
            } else if add {
                _mm512_fmadd_ps(va, c0[r], _mm512_maskz_loadu_ps(mask0, dst))
            } else {
                _mm512_mul_ps(va, c0[r])
            };
            _mm512_mask_storeu_ps(dst, mask0, out0);
            if TWO_COLS && mask1 != 0 {
                let dst1 = dst.add(16);
                let out1 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), c1[r])
                    } else {
                        c1[r]
                    }
                } else if add {
                    _mm512_fmadd_ps(va, c1[r], _mm512_maskz_loadu_ps(mask1, dst1))
                } else {
                    _mm512_mul_ps(va, c1[r])
                };
                _mm512_mask_storeu_ps(dst1, mask1, out1);
            }
        }
    }
}

/// Register-blocked 4x K-pair-unrolled (`8` BF16 K-steps/iter) `12x32` `AVX-512 BF16`
/// (`vdpbf16ps`) microkernel (`24` `__m512` `f32` accumulators out of 32 ZMM registers,
/// 3-ZMM sliding A-broadcast pipeline, `0` register spills, lean `ROWS = 1, 2, 4, 8, 12`
/// tail dispatch with `AVX-512VL` `k`-masked epilogue).
///
/// # Safety
/// - The executing CPU must support `avx512f`, `avx512bw`, `avx512vl`, and `avx512bf16`.
/// - `pa` must point to at least `kc2` initialized `[u32; 12]` VNNI-2 BF16 pairs.
/// - `pb` must point to at least `kc2` initialized `[u32; 32]` VNNI-2 BF16 pairs.
/// - `1 <= mc <= 12`, `1 <= nr <= 32`, and `[0..mc, 0..nr]` at `(c_ptr, c_rs, 1)` must be writable
///   (and readable when `add == true`).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn avx512bf16_12x32_f32(
    pa: *const [u32; AVX512_BF16_MR],
    pb: *const [u32; AVX512_BF16_NR],
    kc2: usize,
    c_ptr: *mut f32,
    c_rs: isize,
    mc: usize,
    nr: usize,
    add: bool,
    alpha: f32,
) {
    use core::arch::x86_64::{
        __m512bh, __m512i, _MM_HINT_T0, _MM_HINT_T1, _mm_prefetch, _mm512_add_ps, _mm512_dpbf16_ps,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mask_storeu_ps,
        _mm512_maskz_loadu_ps, _mm512_mul_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512bf16` CPU availability, `kc2` readable VNNI-2 panels
    // `pa`/`pb`, and writable destination rows `[0..mc, 0..nr]`.
    unsafe {
        if mc != AVX512_BF16_MR || nr != AVX512_BF16_NR {
            if nr <= 16 {
                if mc == 1 {
                    avx512bf16_tail_f32::<1, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc == 2 {
                    avx512bf16_tail_f32::<2, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 4 {
                    avx512bf16_tail_f32::<4, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                if mc <= 8 {
                    avx512bf16_tail_f32::<8, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                    return;
                }
                avx512bf16_tail_f32::<12, false>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 1 {
                avx512bf16_tail_f32::<1, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc == 2 {
                avx512bf16_tail_f32::<2, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 4 {
                avx512bf16_tail_f32::<4, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
            if mc <= 8 {
                avx512bf16_tail_f32::<8, true>(pa, pb, kc2, c_ptr, c_rs, mc, nr, add, alpha);
                return;
            }
        }

        let z = _mm512_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);
        let (mut c80, mut c81) = (z, z);
        let (mut c90, mut c91) = (z, z);
        let (mut c10_0, mut c10_1) = (z, z);
        let (mut c11_0, mut c11_1) = (z, z);

        // 24 ZMM accumulators + 2 B vectors + 3 sliding A-pair broadcasts = 29 <= 32 ZMMs (0 spills!).
        macro_rules! bf16_step {
            ($idx:expr) => {{
                let ap = pa.add($idx).cast::<i32>();
                let bp = pb.add($idx).cast::<__m512i>();
                let b0 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bp));
                let b1 = core::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(bp.add(1)));

                let a0 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap));
                let a1 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(1)));
                let a2 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(2)));
                c00 = _mm512_dpbf16_ps(c00, a0, b0);
                c01 = _mm512_dpbf16_ps(c01, a0, b1);
                let a3 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(3)));
                c10 = _mm512_dpbf16_ps(c10, a1, b0);
                c11 = _mm512_dpbf16_ps(c11, a1, b1);
                let a4 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(4)));
                c20 = _mm512_dpbf16_ps(c20, a2, b0);
                c21 = _mm512_dpbf16_ps(c21, a2, b1);
                let a5 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(5)));
                c30 = _mm512_dpbf16_ps(c30, a3, b0);
                c31 = _mm512_dpbf16_ps(c31, a3, b1);
                let a6 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(6)));
                c40 = _mm512_dpbf16_ps(c40, a4, b0);
                c41 = _mm512_dpbf16_ps(c41, a4, b1);
                let a7 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(7)));
                c50 = _mm512_dpbf16_ps(c50, a5, b0);
                c51 = _mm512_dpbf16_ps(c51, a5, b1);
                let a8 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(8)));
                c60 = _mm512_dpbf16_ps(c60, a6, b0);
                c61 = _mm512_dpbf16_ps(c61, a6, b1);
                let a9 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(9)));
                c70 = _mm512_dpbf16_ps(c70, a7, b0);
                c71 = _mm512_dpbf16_ps(c71, a7, b1);
                let a10 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(10)));
                c80 = _mm512_dpbf16_ps(c80, a8, b0);
                c81 = _mm512_dpbf16_ps(c81, a8, b1);
                let a11 = core::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*ap.add(11)));
                c90 = _mm512_dpbf16_ps(c90, a9, b0);
                c91 = _mm512_dpbf16_ps(c91, a9, b1);
                c10_0 = _mm512_dpbf16_ps(c10_0, a10, b0);
                c10_1 = _mm512_dpbf16_ps(c10_1, a10, b1);
                c11_0 = _mm512_dpbf16_ps(c11_0, a11, b0);
                c11_1 = _mm512_dpbf16_ps(c11_1, a11, b1);
            }};
        }

        let mut k = 0usize;
        let kc_pref = kc2.saturating_sub(16);
        while k + 3 < kc_pref {
            let pa_pf = pa.add(k + 16).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pa_pf);
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(64));
            _mm_prefetch::<_MM_HINT_T0>(pa_pf.add(128));
            bf16_step!(k);
            bf16_step!(k + 1);
            _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 16).cast::<i8>());
            bf16_step!(k + 2);
            bf16_step!(k + 3);
            k += 4;
        }
        if (c_rs.unsigned_abs() & 1023) != 0 {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T0>(dst);
                _mm_prefetch::<_MM_HINT_T0>(dst.add(64));
            }
        } else {
            for r in 0..mc {
                let dst = c_ptr.offset((r as isize) * c_rs).cast::<i8>();
                _mm_prefetch::<_MM_HINT_T1>(dst);
                _mm_prefetch::<_MM_HINT_T1>(dst.add(64));
            }
        }
        while k + 3 < kc2 {
            bf16_step!(k);
            bf16_step!(k + 1);
            bf16_step!(k + 2);
            bf16_step!(k + 3);
            k += 4;
        }
        while k < kc2 {
            bf16_step!(k);
            k += 1;
        }

        let unit_alpha = alpha == 1.0;
        let va = _mm512_set1_ps(alpha);

        if mc == AVX512_BF16_MR && nr == AVX512_BF16_NR {
            macro_rules! store_all_full {
                ($body:ident) => {{
                    $body!(0, c00, c01);
                    $body!(1, c10, c11);
                    $body!(2, c20, c21);
                    $body!(3, c30, c31);
                    $body!(4, c40, c41);
                    $body!(5, c50, c51);
                    $body!(6, c60, c61);
                    $body!(7, c70, c71);
                    $body!(8, c80, c81);
                    $body!(9, c90, c91);
                    $body!(10, c10_0, c10_1);
                    $body!(11, c11_0, c11_1);
                }};
            }
            if unit_alpha {
                if add {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), $v0));
                            _mm512_storeu_ps(
                                dst.add(16),
                                _mm512_add_ps(_mm512_loadu_ps(dst.add(16)), $v1),
                            );
                        }};
                    }
                    store_all_full!(st);
                } else {
                    macro_rules! st {
                        ($r:expr, $v0:ident, $v1:ident) => {{
                            let dst = c_ptr.offset(($r as isize) * c_rs);
                            _mm512_storeu_ps(dst, $v0);
                            _mm512_storeu_ps(dst.add(16), $v1);
                        }};
                    }
                    store_all_full!(st);
                }
            } else if add {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, $v0, _mm512_loadu_ps(dst)));
                        _mm512_storeu_ps(
                            dst.add(16),
                            _mm512_fmadd_ps(va, $v1, _mm512_loadu_ps(dst.add(16))),
                        );
                    }};
                }
                store_all_full!(st);
            } else {
                macro_rules! st {
                    ($r:expr, $v0:ident, $v1:ident) => {{
                        let dst = c_ptr.offset(($r as isize) * c_rs);
                        _mm512_storeu_ps(dst, _mm512_mul_ps(va, $v0));
                        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(va, $v1));
                    }};
                }
                store_all_full!(st);
            }
        } else {
            let rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
                (c80, c81),
                (c90, c91),
                (c10_0, c10_1),
                (c11_0, c11_1),
            ];
            let (mask0, mask1): (u16, u16) = if nr <= 16 {
                (((1u32 << nr) - 1) as u16, 0)
            } else {
                (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
            };
            for (r, &(v0, v1)) in rows.iter().enumerate().take(mc) {
                let dst = c_ptr.offset((r as isize) * c_rs);
                let out0 = if unit_alpha {
                    if add {
                        _mm512_add_ps(_mm512_maskz_loadu_ps(mask0, dst), v0)
                    } else {
                        v0
                    }
                } else if add {
                    _mm512_fmadd_ps(va, v0, _mm512_maskz_loadu_ps(mask0, dst))
                } else {
                    _mm512_mul_ps(va, v0)
                };
                _mm512_mask_storeu_ps(dst, mask0, out0);
                if mask1 != 0 {
                    let dst1 = dst.add(16);
                    let out1 = if unit_alpha {
                        if add {
                            _mm512_add_ps(_mm512_maskz_loadu_ps(mask1, dst1), v1)
                        } else {
                            v1
                        }
                    } else if add {
                        _mm512_fmadd_ps(va, v1, _mm512_maskz_loadu_ps(mask1, dst1))
                    } else {
                        _mm512_mul_ps(va, v1)
                    };
                    _mm512_mask_storeu_ps(dst1, mask1, out1);
                }
            }
        }
    }
}

/// Pack `A[row0..row0+mr, pc..pc+kc]` (`u16` BF16 bits) into VNNI-2 `[kc2][12]` `u32` words
/// (zero-padding unused rows `mr..12` and any odd trailing `k` half-word).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_a_vnni2(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    row0: usize,
    pc: usize,
    mr: usize,
    kc: usize,
    out: *mut [u32; AVX512_BF16_MR],
) {
    use core::arch::x86_64::{
        _mm256_maskz_loadu_epi16, _mm512_cvtepu16_epi32, _mm512_loadu_ps, _mm512_mask_storeu_epi32,
        _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_or_si512, _mm512_setzero_ps,
        _mm512_slli_epi32,
    };

    let full_pairs = kc / 2;
    let odd_k = (kc & 1) != 0;
    let out_f32 = out.cast::<f32>();

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl`, `1 <= mr <= 12`, `row0 + mr <= a.nrows()`,
    // `pc + kc <= a.ncols()`, and writable `out[0..kc.div_ceil(2)]`.
    unsafe {
        if a_bits.layout().is_non_negative_strides() {
            let (rs, cs) = a_bits.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let base = a_bits.as_ptr().add(row0 * rs + pc * cs);

            if cs == 1 {
                // Row-major A: pairs `(a[r, 2p], a[r, 2p+1])` are already contiguous `u32` words!
                let z = _mm512_setzero_ps();
                let mut ps = [core::ptr::null::<f32>(); 12];
                for (r, slot) in ps.iter_mut().enumerate().take(mr) {
                    *slot = base.add(r * rs).cast::<f32>();
                }
                let mut p = 0usize;
                while p + 16 <= full_pairs {
                    let mut rows_v = [z; 16];
                    for r in 0..mr {
                        rows_v[r] = _mm512_loadu_ps(ps[r].add(p));
                    }
                    let cols = transpose_16x16_f32_avx512(rows_v);
                    for (t, &col) in cols.iter().enumerate() {
                        _mm512_mask_storeu_ps(out_f32.add((p + t) * AVX512_BF16_MR), 0x0FFF, col);
                    }
                    p += 16;
                }
                if p < full_pairs {
                    let rem = full_pairs - p;
                    let mask = ((1u32 << rem) - 1) as u16;
                    let mut rows_v = [z; 16];
                    for r in 0..mr {
                        rows_v[r] = _mm512_maskz_loadu_ps(mask, ps[r].add(p));
                    }
                    let cols = transpose_16x16_f32_avx512(rows_v);
                    for (t, &col) in cols.iter().enumerate().take(rem) {
                        _mm512_mask_storeu_ps(out_f32.add((p + t) * AVX512_BF16_MR), 0x0FFF, col);
                    }
                }
                if odd_k {
                    let last_k = kc - 1;
                    let dst = out.add(full_pairs).cast::<u32>();
                    for r in 0..mr {
                        dst.add(r)
                            .write(u32::from(base.add(r * rs + last_k).read()));
                    }
                    for r in mr..AVX512_BF16_MR {
                        dst.add(r).write(0);
                    }
                }
                return;
            }

            if rs == 1 {
                // Column-major A: interleave `col(2p)` and `col(2p+1)` in 4 AVX-512 ops per K-pair.
                let mr_mask = ((1u32 << mr) - 1) as u16;
                for p in 0..full_pairs {
                    let c0 = base.add((2 * p) * cs).cast::<i16>();
                    let c1 = base.add((2 * p + 1) * cs).cast::<i16>();
                    let lo = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c0));
                    let hi = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c1));
                    let pk = _mm512_or_si512(lo, _mm512_slli_epi32::<16>(hi));
                    _mm512_mask_storeu_epi32(out.add(p).cast::<i32>(), 0x0FFF, pk);
                }
                if odd_k {
                    let c0 = base.add((kc - 1) * cs).cast::<i16>();
                    let lo = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mr_mask, c0));
                    _mm512_mask_storeu_epi32(out.add(full_pairs).cast::<i32>(), 0x0FFF, lo);
                }
                return;
            }
        }

        // General / negative-stride fallback.
        for p in 0..full_pairs {
            let dst = out.add(p).cast::<u32>();
            let k0 = pc + 2 * p;
            let k1 = k0 + 1;
            for r in 0..mr {
                let lo = u32::from(a_bits[(row0 + r, k0)]);
                let hi = u32::from(a_bits[(row0 + r, k1)]);
                dst.add(r).write(lo | (hi << 16));
            }
            for r in mr..AVX512_BF16_MR {
                dst.add(r).write(0);
            }
        }
        if odd_k {
            let dst = out.add(full_pairs).cast::<u32>();
            let k0 = pc + kc - 1;
            for r in 0..mr {
                dst.add(r).write(u32::from(a_bits[(row0 + r, k0)]));
            }
            for r in mr..AVX512_BF16_MR {
                dst.add(r).write(0);
            }
        }
    }
}

/// Pack `B[pc..pc+kc, col0..col0+nr]` (`u16` BF16 bits) into VNNI-2 `[kc2][32]` `u32` words
/// (zero-padding unused columns `nr..32` and any odd trailing `k` half-word).
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_bf16_b_vnni2(
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    pc: usize,
    col0: usize,
    kc: usize,
    nr: usize,
    out: *mut [u32; AVX512_BF16_NR],
) {
    use core::arch::x86_64::{
        __m512i, _mm256_maskz_loadu_epi16, _mm512_cvtepu16_epi32, _mm512_loadu_ps,
        _mm512_maskz_loadu_ps, _mm512_or_si512, _mm512_setzero_ps, _mm512_setzero_si512,
        _mm512_slli_epi32, _mm512_storeu_ps, _mm512_storeu_si512,
    };

    let full_pairs = kc / 2;
    let odd_k = (kc & 1) != 0;

    // SAFETY: Caller guarantees `avx512f + avx512bw + avx512vl`, `1 <= nr <= 32`, `pc + kc <= b.nrows()`,
    // `col0 + nr <= b.ncols()`, and writable `out[0..kc.div_ceil(2)]`.
    unsafe {
        if b_bits.layout().is_non_negative_strides() {
            let (rs, cs) = b_bits.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let base = b_bits.as_ptr().add(pc * rs + col0 * cs);

            if cs == 1 {
                // Row-major B: interleave `row(2p)` and `row(2p+1)` across 32 columns using
                // fault-safe `avx512vl` k-masked 256-bit loads + `vpmovzxwd`.
                let (m0, m1): (u16, u16) = if nr <= 16 {
                    (((1u32 << nr) - 1) as u16, 0)
                } else {
                    (0xFFFF, ((1u32 << (nr - 16)) - 1) as u16)
                };
                let zero_i = _mm512_setzero_si512();
                for p in 0..full_pairs {
                    let r0 = base.add((2 * p) * rs).cast::<i16>();
                    let r1 = base.add((2 * p + 1) * rs).cast::<i16>();
                    let dst = out.add(p).cast::<__m512i>();
                    let lo0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r0));
                    let hi0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r1));
                    _mm512_storeu_si512(dst, _mm512_or_si512(lo0, _mm512_slli_epi32::<16>(hi0)));
                    if m1 != 0 {
                        let lo1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r0.add(16)));
                        let hi1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r1.add(16)));
                        _mm512_storeu_si512(
                            dst.add(1),
                            _mm512_or_si512(lo1, _mm512_slli_epi32::<16>(hi1)),
                        );
                    } else {
                        _mm512_storeu_si512(dst.add(1), zero_i);
                    }
                }
                if odd_k {
                    let r0 = base.add((kc - 1) * rs).cast::<i16>();
                    let dst = out.add(full_pairs).cast::<__m512i>();
                    let lo0 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m0, r0));
                    _mm512_storeu_si512(dst, lo0);
                    if m1 != 0 {
                        let lo1 = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m1, r0.add(16)));
                        _mm512_storeu_si512(dst.add(1), lo1);
                    } else {
                        _mm512_storeu_si512(dst.add(1), zero_i);
                    }
                }
                return;
            }

            if rs == 1 {
                // Column-major B: pairs `(b[2p, j], b[2p+1, j])` are contiguous `u32` words!
                let z = _mm512_setzero_ps();
                let out_f32 = out.cast::<f32>();
                for half in 0..2usize {
                    let col_off = half * 16;
                    let active = nr.saturating_sub(col_off).min(16);
                    if active == 0 {
                        for p in 0..full_pairs {
                            _mm512_storeu_ps(out_f32.add(p * AVX512_BF16_NR + col_off), z);
                        }
                        continue;
                    }
                    let mut ps = [core::ptr::null::<f32>(); 16];
                    for (j, slot) in ps.iter_mut().enumerate().take(active) {
                        *slot = base.add((col_off + j) * cs).cast::<f32>();
                    }
                    let mut p = 0usize;
                    while p + 16 <= full_pairs {
                        let mut rows_v = [z; 16];
                        for j in 0..active {
                            rows_v[j] = _mm512_loadu_ps(ps[j].add(p));
                        }
                        let cols = transpose_16x16_f32_avx512(rows_v);
                        for (t, &col) in cols.iter().enumerate() {
                            _mm512_storeu_ps(out_f32.add((p + t) * AVX512_BF16_NR + col_off), col);
                        }
                        p += 16;
                    }
                    if p < full_pairs {
                        let rem = full_pairs - p;
                        let mask = ((1u32 << rem) - 1) as u16;
                        let mut rows_v = [z; 16];
                        for j in 0..active {
                            rows_v[j] = _mm512_maskz_loadu_ps(mask, ps[j].add(p));
                        }
                        let cols = transpose_16x16_f32_avx512(rows_v);
                        for (t, &col) in cols.iter().enumerate().take(rem) {
                            _mm512_storeu_ps(out_f32.add((p + t) * AVX512_BF16_NR + col_off), col);
                        }
                    }
                }
                if odd_k {
                    let last_k = kc - 1;
                    let dst = out.add(full_pairs).cast::<u32>();
                    for j in 0..nr {
                        dst.add(j)
                            .write(u32::from(base.add(last_k + j * cs).read()));
                    }
                    for j in nr..AVX512_BF16_NR {
                        dst.add(j).write(0);
                    }
                }
                return;
            }
        }

        // General / negative-stride fallback.
        for p in 0..full_pairs {
            let dst = out.add(p).cast::<u32>();
            let k0 = pc + 2 * p;
            let k1 = k0 + 1;
            for j in 0..nr {
                let lo = u32::from(b_bits[(k0, col0 + j)]);
                let hi = u32::from(b_bits[(k1, col0 + j)]);
                dst.add(j).write(lo | (hi << 16));
            }
            for j in nr..AVX512_BF16_NR {
                dst.add(j).write(0);
            }
        }
        if odd_k {
            let dst = out.add(full_pairs).cast::<u32>();
            let k0 = pc + kc - 1;
            for j in 0..nr {
                dst.add(j).write(u32::from(b_bits[(k0, col0 + j)]));
            }
            for j in nr..AVX512_BF16_NR {
                dst.add(j).write(0);
            }
        }
    }
}

/// Zero-allocation stack-panel BLIS driver for native `AVX-512 BF16` (`vdpbf16ps`) GEMM.
///
/// Uses `220 KiB` of 64-byte-aligned stack scratch (`PA = 60 KiB`, `PB = 160 KiB`, both fitting
/// cleanly inside Zen 5's `1 MiB` L2 cache and safely inside Windows' `1 MiB` thread stack)
/// with `0` heap allocations and unit-column-stride direct `C` epilogue stores.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn gemm_bf16_avx512_serial(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    mut c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
) {
    // Transpose column-major outputs (`rs == 1, cs != 1`) so the hot epilogue writes contiguous rows.
    if c.strides().0 == 1 && c.strides().1 != 1 {
        gemm_bf16_avx512_serial_oriented(
            b_bits.transpose(),
            a_bits.transpose(),
            c.into_transpose(),
            accum,
            alpha,
        );
        return;
    }
    gemm_bf16_avx512_serial_oriented(a_bits, b_bits, c.reborrow(), accum, alpha);
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(never)]
fn gemm_bf16_avx512_serial_oriented(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    mut c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
) {
    use core::mem::MaybeUninit;

    const MR: usize = AVX512_BF16_MR; // 12
    const NR: usize = AVX512_BF16_NR; // 32
    const KC2: usize = 256; // 512 BF16 K-steps -> 32 KiB B micro-panel in 48 KiB L1d (2 K-passes at 1024, 4 at 2048)
    const KC: usize = KC2 * 2;
    const PB_STRIDE_MAX: usize = KC2 + 1; // +128B anti-aliasing offset when kc2 % 32 == 0
    const MC_PANELS: usize = 6; // MC = 72 -> PA = 72 KiB
    const NC_PANELS: usize = 8; // NC = 256 -> PB = 257 KiB (total 329 KiB stack, L2-resident)
    const MC: usize = MC_PANELS * MR;
    const NC: usize = NC_PANELS * NR;

    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    // Small-tile fast path avoids probing 220 KiB of stack for tiny matrices.
    if m <= MR && n <= NR && k <= 64 {
        let mut pa = AlignedBuf::<[u32; MR], 32>([MaybeUninit::uninit(); 32]);
        let mut pb = AlignedBuf::<[u32; NR], 32>([MaybeUninit::uninit(); 32]);
        let kc2 = k.div_ceil(2);
        let (c_rs, c_cs) = c.strides();
        let add = accum == crate::Accum::Add;
        // SAFETY: `has_avx512_bf16()` checked by caller `gemm_bf16_avx512`; `kc2 <= 32`.
        unsafe {
            pack_bf16_a_vnni2(a_bits, 0, 0, m, k, pa.0.as_mut_ptr().cast());
            pack_bf16_b_vnni2(b_bits, 0, 0, k, n, pb.0.as_mut_ptr().cast());
            if c_cs == 1 {
                avx512bf16_12x32_f32(
                    pa.0.as_ptr().cast(),
                    pb.0.as_ptr().cast(),
                    kc2,
                    c.as_mut_ptr(),
                    c_rs,
                    m,
                    n,
                    add,
                    alpha,
                );
            } else {
                let mut tile = [[0.0_f32; NR]; MR];
                avx512bf16_12x32_f32(
                    pa.0.as_ptr().cast(),
                    pb.0.as_ptr().cast(),
                    kc2,
                    tile.as_mut_ptr().cast(),
                    NR as isize,
                    m,
                    n,
                    false,
                    alpha,
                );
                crate::portable::scatter::tile(&mut c, 0, 0, &tile, m, n, add);
            }
        }
        return;
    }

    let mut pa_buf =
        AlignedBuf::<[u32; MR], { MC_PANELS * KC2 }>([MaybeUninit::uninit(); MC_PANELS * KC2]);
    let mut pb_buf = AlignedBuf::<[u32; NR], { NC_PANELS * PB_STRIDE_MAX }>(
        [MaybeUninit::uninit(); NC_PANELS * PB_STRIDE_MAX],
    );

    let (c_rs, c_cs) = c.strides();
    let direct_c = c_cs == 1;

    // Balanced block partitioning keeps edge panels even.
    let n_blocks = n.div_ceil(NC);
    let nc_step = n.div_ceil(n_blocks).next_multiple_of(NR).min(NC);
    let k_blocks = k.div_ceil(KC);
    let kc_step = k.div_ceil(k_blocks).next_multiple_of(2).min(KC);
    let m_blocks = m.div_ceil(MC);
    let mc_step = m.div_ceil(m_blocks).next_multiple_of(MR).min(MC);

    for jc in (0..n).step_by(nc_step) {
        let nc = nc_step.min(n - jc);
        for pc in (0..k).step_by(kc_step) {
            let kc = kc_step.min(k - pc);
            let kc2 = kc.div_ceil(2);
            let pb_stride = kc2 + usize::from((kc2 & 31) == 0);
            let add_output = accum == crate::Accum::Add || pc != 0;

            let n_panels = nc.div_ceil(NR);
            for jp in 0..n_panels {
                let j = jp * NR;
                let nr = NR.min(nc - j);
                // SAFETY: `jp < NC_PANELS`, `pb_stride <= PB_STRIDE_MAX`, `has_avx512_bf16()` checked.
                unsafe {
                    pack_bf16_b_vnni2(
                        b_bits,
                        pc,
                        jc + j,
                        kc,
                        nr,
                        pb_buf.0.as_mut_ptr().add(jp * pb_stride).cast(),
                    );
                }
            }

            for ic in (0..m).step_by(mc_step) {
                let mc = mc_step.min(m - ic);
                let m_panels = mc.div_ceil(MR);
                for ip in 0..m_panels {
                    let i = ip * MR;
                    let mr = MR.min(mc - i);
                    // SAFETY: `ip < MC_PANELS`, `kc2 <= KC2`, `has_avx512_bf16()` checked by caller.
                    unsafe {
                        pack_bf16_a_vnni2(
                            a_bits,
                            ic + i,
                            pc,
                            mr,
                            kc,
                            pa_buf.0.as_mut_ptr().add(ip * kc2).cast(),
                        );
                    }
                }

                for jp in 0..n_panels {
                    let j = jp * NR;
                    let nr = NR.min(nc - j);
                    // SAFETY: `pb_buf[jp * pb_stride..]` initialized above.
                    let pb_ptr =
                        unsafe { pb_buf.0.as_ptr().add(jp * pb_stride).cast::<[u32; NR]>() };

                    for ip in 0..m_panels {
                        let i = ip * MR;
                        let mr = MR.min(mc - i);
                        // SAFETY: `pa_buf[ip * kc2..]` initialized above.
                        let pa_ptr = unsafe { pa_buf.0.as_ptr().add(ip * kc2).cast::<[u32; MR]>() };

                        if direct_c {
                            // SAFETY: `ic + i + mr <= m`, `jc + j + nr <= n`, `c_cs == 1`, and
                            // `c` provides exclusive mutable access to every output cell.
                            unsafe {
                                let c_ptr = c
                                    .as_mut_ptr()
                                    .offset(((ic + i) as isize) * c_rs + ((jc + j) as isize));
                                avx512bf16_12x32_f32(
                                    pa_ptr, pb_ptr, kc2, c_ptr, c_rs, mr, nr, add_output, alpha,
                                );
                            }
                        } else {
                            let mut tile = [[0.0_f32; NR]; MR];
                            // SAFETY: `tile` is a valid contiguous `12 x 32` buffer.
                            unsafe {
                                avx512bf16_12x32_f32(
                                    pa_ptr,
                                    pb_ptr,
                                    kc2,
                                    tile.as_mut_ptr().cast(),
                                    NR as isize,
                                    mr,
                                    nr,
                                    false,
                                    alpha,
                                );
                            }
                            crate::portable::scatter::tile(
                                &mut c,
                                ic + i,
                                jc + j,
                                &tile,
                                mr,
                                nr,
                                add_output,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Safe public-facing entry point for native `x86_64` `AVX-512 BF16` (`vdpbf16ps`) widening GEMM
/// (`u16` BF16 bits × `u16` BF16 bits -> `f32` accumulation) with zero heap allocations and
/// automatic 2D multi-lane parallelism via `exec.fission_for_each`.
///
/// Returns `true` if executed via hardware `vdpbf16ps`, or `false` if unsupported on this host.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) fn gemm_bf16_avx512(
    a_bits: gemmstone_core::MatrixView<'_, u16>,
    b_bits: gemmstone_core::MatrixView<'_, u16>,
    c: gemmstone_core::MatrixViewMut<'_, f32>,
    accum: crate::Accum,
    alpha: f32,
    exec: gemmstone_core::Executor<'_>,
) -> bool {
    if !has_avx512_bf16() {
        return false;
    }

    #[cfg(feature = "std")]
    {
        const MAX_TILES: usize = 64;
        type Bf16Tile<'a> = std::sync::Mutex<
            Option<(
                gemmstone_core::MatrixView<'a, u16>,
                gemmstone_core::MatrixView<'a, u16>,
                gemmstone_core::MatrixViewMut<'a, f32>,
            )>,
        >;

        let (m, k) = a_bits.shape();
        let n = b_bits.ncols();
        // Per-core AVX-512 BF16 units scale linearly across all physical cores (do not cap at
        // shared-matrix-unit `max_intra_lanes`, which defaults to 4 for Apple SME2 contention).
        let lanes = exec.lanes().min(MAX_TILES);
        let work = m.saturating_mul(n).saturating_mul(k);
        let min_par = exec.coprocessor_thresholds().intra_min_flops.max(131_072);

        if lanes > 1 && work >= min_par && (m >= 48 || n >= 64) {
            // Over-decompose into 2x-4x dynamic work-stealing tiles on large matrices so SMT
            // sibling scheduling on Linux/WSL2/Windows never stalls a barrier behind one core.
            let target_tiles = if m >= 512 && n >= 512 {
                (lanes * 4).min(MAX_TILES)
            } else if m >= 192 && n >= 192 {
                (lanes * 2).min(MAX_TILES)
            } else {
                lanes
            };

            // Choose balanced 2D `(gm, gn)` grid minimizing packing perimeter `m/gm + n/gn`.
            let col_major_c = c.strides().0 == 1 && c.strides().1 != 1;
            let (mut best_gm, mut best_gn) = (1usize, 1usize);
            let mut best_tiles = 1usize;
            let mut best_perim = usize::MAX;
            for gm in 1..=m.min(target_tiles).max(1) {
                if !target_tiles.is_multiple_of(gm) {
                    continue;
                }
                let gn = (target_tiles / gm).min(n.max(1));
                if gm > 1 && m / gm < 24 {
                    continue;
                }
                if gn > 1 && n / gn < 64 {
                    continue;
                }
                let tiles = gm * gn;
                let perim = m.div_ceil(gm) + n.div_ceil(gn);
                let prefer_tie = perim == best_perim
                    && ((!col_major_c && gm > best_gm) || (col_major_c && gn > best_gn));
                if tiles > best_tiles || (tiles == best_tiles && (perim < best_perim || prefer_tie))
                {
                    best_gm = gm;
                    best_gn = gn;
                    best_tiles = tiles;
                    best_perim = perim;
                }
            }
            if best_tiles == 1 {
                for gm in 1..=m.min(lanes).max(1) {
                    if !lanes.is_multiple_of(gm) {
                        continue;
                    }
                    let gn = (lanes / gm).min(n.max(1));
                    if gm > 1 && m / gm < 12 {
                        continue;
                    }
                    if gn > 1 && n / gn < 32 {
                        continue;
                    }
                    let tiles = gm * gn;
                    let perim = m.div_ceil(gm) + n.div_ceil(gn);
                    let prefer_tie = perim == best_perim
                        && ((!col_major_c && gm > best_gm) || (col_major_c && gn > best_gn));
                    if tiles > best_tiles
                        || (tiles == best_tiles && (perim < best_perim || prefer_tie))
                    {
                        best_gm = gm;
                        best_gn = gn;
                        best_tiles = tiles;
                        best_perim = perim;
                    }
                }
            }
            if best_tiles > 1 {
                let mut row_cuts = [0usize; MAX_TILES + 1];
                let mut col_cuts = [0usize; MAX_TILES + 1];
                let (r_align, c_align) = if col_major_c { (32, 12) } else { (12, 32) };
                let fill_cuts = |dim: usize, parts: usize, align: usize, out: &mut [usize]| {
                    out[0] = 0;
                    out[parts] = dim;
                    let eff = if dim >= parts.saturating_mul(align).saturating_mul(4) {
                        align
                    } else {
                        1
                    };
                    if eff > 1 {
                        let chunks = dim / eff;
                        let base = chunks / parts;
                        let rem = chunks % parts;
                        let mut pos = 0usize;
                        for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
                            pos += (base + usize::from(i <= rem)) * eff;
                            *slot = pos.clamp(i, dim - (parts - i));
                        }
                    } else {
                        let base = dim / parts;
                        let rem = dim % parts;
                        let mut pos = 0usize;
                        for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
                            pos += base + usize::from(i <= rem);
                            *slot = pos;
                        }
                    }
                };
                fill_cuts(m, best_gm, r_align, &mut row_cuts);
                fill_cuts(n, best_gn, c_align, &mut col_cuts);

                let slots: [Bf16Tile<'_>; MAX_TILES] =
                    core::array::from_fn(|_| std::sync::Mutex::new(None));

                let mut rem_a = a_bits;
                let mut rem_c = c;
                for ri in 0..best_gm {
                    let rows = row_cuts[ri + 1] - row_cuts[ri];
                    let (a_row, a_rest) = if ri + 1 == best_gm {
                        (rem_a, rem_a)
                    } else {
                        rem_a.split_at_rows(rows).expect("interior row split")
                    };
                    let (mut c_row, c_rest) = if ri + 1 == best_gm {
                        (
                            rem_c,
                            gemmstone_core::MatrixViewMut::from_row_major(&mut [], 0, 0).unwrap(),
                        )
                    } else {
                        rem_c.split_at_rows(rows).expect("interior row split")
                    };
                    rem_a = a_rest;
                    rem_c = c_rest;

                    let mut rem_b = b_bits;
                    for ci in 0..best_gn {
                        let cols = col_cuts[ci + 1] - col_cuts[ci];
                        let (b_col, b_rest) = if ci + 1 == best_gn {
                            (rem_b, rem_b)
                        } else {
                            rem_b.split_at_columns(cols).expect("interior col split")
                        };
                        let (c_tile, c_col_rest) = if ci + 1 == best_gn {
                            (
                                c_row,
                                gemmstone_core::MatrixViewMut::from_row_major(&mut [], 0, 0)
                                    .unwrap(),
                            )
                        } else {
                            c_row.split_at_columns(cols).expect("interior col split")
                        };
                        rem_b = b_rest;
                        c_row = c_col_rest;

                        *slots[ri * best_gn + ci]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some((a_row, b_col, c_tile));
                    }
                }

                let empty_stack = gemmstone_core::MemStack::new(&mut []);
                exec.fission_for_each(
                    best_tiles,
                    empty_stack,
                    |tile_idx, _sub_exec, _sub_stack| {
                        let (a_t, b_t, c_t) = slots[tile_idx]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                            .expect("unique bf16 tile ownership");
                        gemm_bf16_avx512_serial(a_t, b_t, c_t, accum, alpha);
                    },
                );
                return true;
            }
        }
    }

    let _ = exec;
    gemm_bf16_avx512_serial(a_bits, b_bits, c, accum, alpha);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Accum, Conj, GemmBackendPolicy, GemmDispatchOptions, gemm_conj_with_options,
        gemm_scratch_req, gemm_with_options, pack_numeric,
        portable::{pb_panel_offset, scatter},
    };
    use core::mem::MaybeUninit;
    use gemmstone_core::{
        Complex, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut,
        MemBuffer, MemStack, StackReq,
    };

    fn scalar_ref_microtile<S: KernelScalar, const MR: usize, const NR: usize>(
        pa: &[[S; MR]],
        pb: &[[S; NR]],
        c: &mut [[S; NR]; MR],
    ) {
        for (a_row, b_row) in pa.iter().zip(pb) {
            for r in 0..MR {
                for col in 0..NR {
                    c[r][col] =
                        gemmstone_core::Arithmetic::mul_add(a_row[r], b_row[col], c[r][col]);
                }
            }
        }
    }

    fn verify_packed_tile_geometry<S: KernelScalar, const MR: usize, const NR: usize>(
        a_vals: &[S],
        b_vals: &[S],
        m: usize,
        k: usize,
        n: usize,
        tol: f64,
    ) {
        const NC: usize = 32;
        const KC: usize = 16;

        const {
            assert!(NC.is_multiple_of(NR));
        }

        let av = MatrixView::from_row_major(a_vals, m, k)
            .unwrap()
            .reverse_rows()
            .reverse_cols();
        let bv = MatrixView::from_row_major(b_vals, k, n)
            .unwrap()
            .reverse_rows();

        let sentinel = S::from_real(S::Real::from_f64(-777.0));
        let mut actual = vec![sentinel; m * (n + 3)];
        let mut out = MatrixViewMut::from_strided(&mut actual, m, n, (n + 3) as isize, 1).unwrap();

        let req = StackReq::new_aligned::<[S; MR]>(KC, LANE_ALIGN)
            .and(StackReq::new_aligned::<S>(KC * NC, LANE_ALIGN));
        let mut buf = MemBuffer::new(req);
        let stack = MemStack::new(&mut buf);
        let (pa_buf, stack) = stack.make_aligned_uninit::<[S; MR]>(KC, LANE_ALIGN);
        let (pb_buf, _) = stack.make_aligned_uninit::<S>(KC * NC, LANE_ALIGN);

        for jc in (0..n).step_by(NC) {
            let nc = NC.min(n - jc);
            for pc in (0..k).step_by(KC) {
                let kc = KC.min(k - pc);
                let add_out = pc != 0;

                for j in (0..nc).step_by(NR) {
                    let start = pb_panel_offset(j, kc);
                    assert!(start + kc * NR <= pb_buf.len());
                    // SAFETY: disjoint sub-panel of `kc * NR` elements inside `pb_buf`.
                    let panel = unsafe {
                        core::slice::from_raw_parts_mut(
                            pb_buf[start..start + kc * NR]
                                .as_mut_ptr()
                                .cast::<MaybeUninit<[S; NR]>>(),
                            kc,
                        )
                    };
                    pack_numeric::left(
                        bv.transpose(),
                        jc + j,
                        pc,
                        NR.min(nc - j),
                        kc,
                        panel,
                        |x| x,
                    );
                }

                for ic in (0..m).step_by(MR) {
                    let mc = MR.min(m - ic);
                    let pa = pack_numeric::left(av, ic, pc, mc, kc, pa_buf, |x| x);
                    for j in (0..nc).step_by(NR) {
                        let nr = NR.min(nc - j);
                        let start = pb_panel_offset(j, kc);
                        // SAFETY: initialized by the packing loop above.
                        let pb = unsafe {
                            core::slice::from_raw_parts(
                                pb_buf.as_ptr().add(start).cast::<[S; NR]>(),
                                kc,
                            )
                        };
                        let mut c_tile = [[S::ZERO; NR]; MR];
                        scalar_ref_microtile(pa, pb, &mut c_tile);
                        scatter::tile(&mut out, ic, jc + j, &c_tile, mc, nr, add_out);
                    }
                }
            }
        }

        for r in 0..m {
            for col in 0..n {
                let mut expected = S::ZERO;
                for p in 0..k {
                    expected =
                        gemmstone_core::Arithmetic::mul_add(av[(r, p)], bv[(p, col)], expected);
                }
                let got = actual[r * (n + 3) + col];
                let diff = got - expected;
                let tol_r = S::Real::from_f64(tol);
                assert!(
                    diff.real().abs() <= tol_r && diff.imag().abs() <= tol_r,
                    "panel {MR}x{NR} mismatch at ({r}, {col}): got={got:?} expected={expected:?}"
                );
            }
            for pad in n..n + 3 {
                assert_eq!(actual[r * (n + 3) + pad], sentinel);
            }
        }
    }

    #[test]
    fn x86_avx2_and_avx512_tile_geometry_and_panel_indexing_invariants() {
        const {
            assert!(AVX2_F64_NR.is_multiple_of(4));
            assert!(AVX2_F32_MR.is_multiple_of(4));
            assert!(AVX2_F32_NR.is_multiple_of(4));
            assert!(AVX2_C64_MR.is_multiple_of(4));
            assert!(AVX2_C64_NR.is_multiple_of(4));
            assert!(AVX2_C32_MR.is_multiple_of(4));
            assert!(AVX2_C32_NR.is_multiple_of(4));
            assert!(AVX512_F64_MR == 12);
            assert!(AVX512_F64_NR == 16);
            assert!(AVX512_F32_MR == 12);
            assert!(AVX512_F32_NR == 32);
            assert!(AVX512_C64_MR == 12);
            assert!(AVX512_C64_NR == 8);
            assert!(AVX512_C32_MR == 12);
            assert!(AVX512_C32_NR == 16);
            assert!(128usize.is_multiple_of(AVX2_F64_NR));
            assert!(128usize.is_multiple_of(AVX2_F32_NR));
            assert!(128usize.is_multiple_of(AVX2_C64_NR));
            assert!(128usize.is_multiple_of(AVX2_C32_NR));
            assert!(256usize.is_multiple_of(AVX512_F64_NR));
            assert!(256usize.is_multiple_of(AVX512_F32_NR));
            assert!(128usize.is_multiple_of(AVX512_C64_NR));
            assert!(256usize.is_multiple_of(AVX512_C32_NR));
        }

        let (m, k, n) = if cfg!(miri) {
            (9usize, 11usize, 17usize)
        } else {
            (19usize, 21usize, 35usize)
        };
        let a64: Vec<f64> = (0..m * k)
            .map(|i| ((i * 7 + 3) % 31) as f64 * 0.125 - 1.75)
            .collect();
        let b64: Vec<f64> = (0..k * n)
            .map(|i| ((i * 11 + 5) % 29) as f64 * 0.125 - 1.25)
            .collect();
        let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
        let ac64: Vec<Complex<f64>> = a64
            .iter()
            .enumerate()
            .map(|(i, &re)| Complex::from_cartesian(re, ((i * 3 + 1) % 13) as f64 * 0.25 - 1.25))
            .collect();
        let bc64: Vec<Complex<f64>> = b64
            .iter()
            .enumerate()
            .map(|(i, &re)| Complex::from_cartesian(re, -(((i * 5 + 2) % 11) as f64 * 0.25 - 1.0)))
            .collect();
        let ac32: Vec<Complex<f32>> = ac64
            .iter()
            .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
            .collect();
        let bc32: Vec<Complex<f32>> = bc64
            .iter()
            .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
            .collect();

        // Verify all 4 AVX2+FMA tile geometries.
        verify_packed_tile_geometry::<f64, AVX2_F64_MR, AVX2_F64_NR>(&a64, &b64, m, k, n, 1e-12);
        verify_packed_tile_geometry::<f32, AVX2_F32_MR, AVX2_F32_NR>(&a32, &b32, m, k, n, 1e-4);
        verify_packed_tile_geometry::<Complex<f64>, AVX2_C64_MR, AVX2_C64_NR>(
            &ac64, &bc64, m, k, n, 1e-11,
        );
        verify_packed_tile_geometry::<Complex<f32>, AVX2_C32_MR, AVX2_C32_NR>(
            &ac32, &bc32, m, k, n, 1e-4,
        );

        // Verify all 4 AVX-512F 24-ZMM tile geometries.
        verify_packed_tile_geometry::<f64, AVX512_F64_MR, AVX512_F64_NR>(
            &a64, &b64, m, k, n, 1e-12,
        );
        verify_packed_tile_geometry::<f32, AVX512_F32_MR, AVX512_F32_NR>(&a32, &b32, m, k, n, 1e-4);
        verify_packed_tile_geometry::<Complex<f64>, AVX512_C64_MR, AVX512_C64_NR>(
            &ac64, &bc64, m, k, n, 1e-11,
        );
        verify_packed_tile_geometry::<Complex<f32>, AVX512_C32_MR, AVX512_C32_NR>(
            &ac32, &bc32, m, k, n, 1e-4,
        );
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn avx512_and_avx2_packers_match_scalar_bit_for_bit() {
        let data64: Vec<f64> = (0..8192)
            .map(|i| f64::from_bits((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .collect();
        let data32: Vec<f32> = (0..8192)
            .map(|i| f32::from_bits((i as u32).wrapping_mul(0x9e37_79b9)))
            .collect();
        let datac64: Vec<Complex<f64>> = (0..4096)
            .map(|i| {
                Complex::from_cartesian(
                    ((i * 13 + 7) % 97) as f64 * 0.125 - 6.0,
                    ((i * 17 + 3) % 89) as f64 * 0.25 - 11.0,
                )
            })
            .collect();
        let datac32: Vec<Complex<f32>> = datac64
            .iter()
            .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
            .collect();

        if has_avx512f() {
            for src in [
                MatrixView::from_strided(&data64[5..], 40, 25, 29, 1).unwrap(),
                MatrixView::from_strided(&data64[5..], 40, 25, 1, 45).unwrap(),
                MatrixView::from_strided(&data64[5..], 40, 25, 0, 1).unwrap(),
                MatrixView::from_strided(&data64[5..], 40, 25, 1, 0).unwrap(),
            ] {
                let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                for rows in [1, 3, 8, 11, 12] {
                    for inner in [0, 1, 3, 7, 8, 13, 19] {
                        let mut got = [MaybeUninit::<[f64; 12]>::uninit(); 21];
                        let mut exp = [MaybeUninit::<[f64; 12]>::uninit(); 21];
                        // SAFETY: `has_avx512f()` checked; view bounds checked.
                        unsafe {
                            pack_f64_avx512::<12>(
                                src.as_ptr().add(2 * rs + 3 * cs),
                                rs,
                                cs,
                                rows,
                                inner,
                                got.as_mut_ptr().cast(),
                            );
                        }
                        let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |x| x);
                        for k in 0..inner {
                            // SAFETY: `pack_f64_avx512` initialized `got[0..inner]`.
                            let g = unsafe { got[k].assume_init_ref() };
                            for r in 0..12 {
                                assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                            }
                        }
                    }
                }
            }

            for src in [
                MatrixView::from_strided(&data32[5..], 40, 25, 29, 1).unwrap(),
                MatrixView::from_strided(&data32[5..], 40, 25, 1, 45).unwrap(),
            ] {
                let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                for rows in [1, 5, 12, 17, 31, 32] {
                    for inner in [0, 1, 4, 9, 16, 21] {
                        let mut got = [MaybeUninit::<[f32; 32]>::uninit(); 23];
                        let mut exp = [MaybeUninit::<[f32; 32]>::uninit(); 23];
                        // SAFETY: `has_avx512f()` checked; view bounds checked.
                        unsafe {
                            pack_f32_avx512::<32>(
                                src.as_ptr().add(2 * rs + 3 * cs),
                                rs,
                                cs,
                                rows,
                                inner,
                                got.as_mut_ptr().cast(),
                            );
                        }
                        let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |x| x);
                        for k in 0..inner {
                            // SAFETY: `pack_f32_avx512` initialized `got[0..inner]`.
                            let g = unsafe { got[k].assume_init_ref() };
                            for r in 0..32 {
                                assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                            }
                        }
                    }
                }
            }

            for conj in [false, true] {
                for src in [
                    MatrixView::from_strided(&datac64[3..], 24, 19, 23, 1).unwrap(),
                    MatrixView::from_strided(&datac64[3..], 24, 19, 1, 29).unwrap(),
                ] {
                    let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                    for rows in [1, 3, 4, 7, 11, 12] {
                        for inner in [0, 1, 3, 4, 9] {
                            let mut got = [MaybeUninit::<[Complex<f64>; 12]>::uninit(); 11];
                            let mut exp = [MaybeUninit::<[Complex<f64>; 12]>::uninit(); 11];
                            // SAFETY: `has_avx512f()` checked; `Complex<f64>` is `repr(C) [f64; 2]`.
                            unsafe {
                                pack_c64_avx512::<12>(
                                    src.as_ptr().add(2 * rs + 3 * cs).cast::<f64>(),
                                    rs,
                                    cs,
                                    rows,
                                    inner,
                                    conj,
                                    got.as_mut_ptr().cast::<f64>(),
                                );
                            }
                            let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |z| {
                                if conj { z.conj() } else { z }
                            });
                            for k in 0..inner {
                                // SAFETY: `pack_c64_avx512` initialized `got[0..inner]`.
                                let g = unsafe { got[k].assume_init_ref() };
                                for r in 0..12 {
                                    assert_eq!(g[r].re.to_bits(), exp_s[k][r].re.to_bits());
                                    assert_eq!(g[r].im.to_bits(), exp_s[k][r].im.to_bits());
                                }
                            }
                        }
                    }
                }

                for src in [
                    MatrixView::from_strided(&datac32[3..], 24, 19, 23, 1).unwrap(),
                    MatrixView::from_strided(&datac32[3..], 24, 19, 1, 29).unwrap(),
                ] {
                    let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                    for rows in [1, 3, 8, 12, 15, 16] {
                        for inner in [0, 1, 3, 8, 11] {
                            let mut got = [MaybeUninit::<[Complex<f32>; 16]>::uninit(); 13];
                            let mut exp = [MaybeUninit::<[Complex<f32>; 16]>::uninit(); 13];
                            // SAFETY: `has_avx512f()` checked; `Complex<f32>` is `repr(C) [f32; 2]`.
                            unsafe {
                                pack_c32_avx512::<16>(
                                    src.as_ptr().add(2 * rs + 3 * cs).cast::<f32>(),
                                    rs,
                                    cs,
                                    rows,
                                    inner,
                                    conj,
                                    got.as_mut_ptr().cast::<f32>(),
                                );
                            }
                            let exp_s = pack_numeric::left(src, 2, 3, rows, inner, &mut exp, |z| {
                                if conj { z.conj() } else { z }
                            });
                            for k in 0..inner {
                                // SAFETY: `pack_c32_avx512` initialized `got[0..inner]`.
                                let g = unsafe { got[k].assume_init_ref() };
                                for r in 0..16 {
                                    assert_eq!(g[r].re.to_bits(), exp_s[k][r].re.to_bits());
                                    assert_eq!(g[r].im.to_bits(), exp_s[k][r].im.to_bits());
                                }
                            }
                        }
                    }
                }
            }
        }

        if has_avx2_fma() {
            for src in [
                MatrixView::from_strided(&data64[5..], 20, 17, 19, 1).unwrap(),
                MatrixView::from_strided(&data64[5..], 20, 17, 1, 23).unwrap(),
            ] {
                let (rs, cs) = (src.strides().0 as usize, src.strides().1 as usize);
                for rows in [1, 4, 5, 6] {
                    for inner in [0, 1, 4, 9] {
                        let mut got = [MaybeUninit::<[f64; 6]>::uninit(); 11];
                        let mut exp = [MaybeUninit::<[f64; 6]>::uninit(); 11];
                        // SAFETY: `has_avx2_fma()` checked; view bounds checked.
                        unsafe {
                            pack_f64_avx2::<6>(
                                src.as_ptr().add(rs + cs),
                                rs,
                                cs,
                                rows,
                                inner,
                                got.as_mut_ptr().cast(),
                            );
                        }
                        let exp_s = pack_numeric::left(src, 1, 1, rows, inner, &mut exp, |x| x);
                        for k in 0..inner {
                            // SAFETY: initialized `got[0..inner]`.
                            let g = unsafe { got[k].assume_init_ref() };
                            for r in 0..6 {
                                assert_eq!(g[r].to_bits(), exp_s[k][r].to_bits());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn force_scalar_matches_portable_simd_and_auto_across_all_fields() {
        let dims: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(9, 11, 13)]
        } else {
            &[(13, 17, 19), (35, 67, 37)]
        };

        for &(m, k, n) in dims {
            let a64: Vec<f64> = (0..m * k)
                .map(|i| ((i * 9 + 1) % 23) as f64 * 0.25 - 2.5)
                .collect();
            let b64: Vec<f64> = (0..k * n)
                .map(|i| ((i * 5 + 7) % 19) as f64 * 0.25 - 2.0)
                .collect();
            let mut c_scalar = vec![0.5_f64; m * n];
            let mut c_simd = vec![0.5_f64; m * n];
            let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));

            for &(accum, alpha) in &[
                (Accum::Replace, 1.5_f64),
                (Accum::Add, -0.75_f64),
                (Accum::Replace, 0.0_f64),
            ] {
                gemm_with_options(
                    MatrixView::from_row_major(&a64, m, k).unwrap(),
                    MatrixView::from_row_major(&b64, k, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_scalar, m, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceScalar,
                        ..Default::default()
                    },
                    MemStack::new(&mut buf),
                )
                .unwrap();
                gemm_with_options(
                    MatrixView::from_row_major(&a64, m, k).unwrap(),
                    MatrixView::from_row_major(&b64, k, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_simd, m, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceVector,
                        ..Default::default()
                    },
                    MemStack::new(&mut buf),
                )
                .unwrap();
                for (x, y) in c_scalar.iter().zip(&c_simd) {
                    assert!(
                        (x - y).abs() <= 1e-12 * (1.0 + x.abs()),
                        "f64 ForceScalar vs ForceVector mismatch: {x} vs {y}"
                    );
                }
            }

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let mut c32_scalar = vec![0.25_f32; m * n];
            let mut c32_simd = vec![0.25_f32; m * n];
            let mut buf32 = MemBuffer::new(gemm_scratch_req::<f32>(m, k, n, Executor::Seq));
            gemm_with_options(
                MatrixView::from_row_major(&a32, m, k).unwrap(),
                MatrixView::from_row_major(&b32, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c32_scalar, m, n).unwrap(),
                Accum::Add,
                -1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceScalar,
                    ..Default::default()
                },
                MemStack::new(&mut buf32),
            )
            .unwrap();
            gemm_with_options(
                MatrixView::from_row_major(&a32, m, k).unwrap(),
                MatrixView::from_row_major(&b32, k, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c32_simd, m, n).unwrap(),
                Accum::Add,
                -1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut buf32),
            )
            .unwrap();
            for (x, y) in c32_scalar.iter().zip(&c32_simd) {
                assert!(
                    (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                    "f32 ForceScalar vs ForceVector mismatch: {x} vs {y}"
                );
            }

            let ac: Vec<Complex<f64>> = a64
                .iter()
                .enumerate()
                .map(|(i, &re)| Complex::from_cartesian(re, ((i * 3) % 11) as f64 * 0.25 - 1.0))
                .collect();
            let bc: Vec<Complex<f64>> = b64
                .iter()
                .enumerate()
                .map(|(i, &re)| Complex::from_cartesian(re, -(((i * 7) % 13) as f64 * 0.25 - 1.5)))
                .collect();
            let mut bufc = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));
            let alpha_c = Complex::from_cartesian(0.75, -0.5);
            for (conj_l, conj_r) in [
                (Conj::No, Conj::No),
                (Conj::Yes, Conj::No),
                (Conj::No, Conj::Yes),
                (Conj::Yes, Conj::Yes),
            ] {
                let mut cc_scalar = vec![Complex::from_cartesian(0.5, -0.25); m * n];
                let mut cc_vector = vec![Complex::from_cartesian(0.5, -0.25); m * n];
                gemm_conj_with_options(
                    MatrixView::from_row_major(&ac, m, k).unwrap(),
                    conj_l,
                    MatrixView::from_row_major(&bc, k, n).unwrap(),
                    conj_r,
                    MatrixViewMut::from_row_major(&mut cc_scalar, m, n).unwrap(),
                    Accum::Add,
                    alpha_c,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceScalar,
                        ..Default::default()
                    },
                    MemStack::new(&mut bufc),
                )
                .unwrap();
                gemm_conj_with_options(
                    MatrixView::from_row_major(&ac, m, k).unwrap(),
                    conj_l,
                    MatrixView::from_row_major(&bc, k, n).unwrap(),
                    conj_r,
                    MatrixViewMut::from_row_major(&mut cc_vector, m, n).unwrap(),
                    Accum::Add,
                    alpha_c,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceVector,
                        ..Default::default()
                    },
                    MemStack::new(&mut bufc),
                )
                .unwrap();
                for (x, y) in cc_scalar.iter().zip(&cc_vector) {
                    assert!(
                        (x.re - y.re).abs() <= 1e-11 * (1.0 + x.re.abs())
                            && (x.im - y.im).abs() <= 1e-11 * (1.0 + x.im.abs()),
                        "Complex<f64> ({conj_l:?},{conj_r:?}) ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                    );
                }
            }

            let ac32: Vec<Complex<f32>> = ac
                .iter()
                .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
                .collect();
            let bc32: Vec<Complex<f32>> = bc
                .iter()
                .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
                .collect();
            let mut bufc32 =
                MemBuffer::new(gemm_scratch_req::<Complex<f32>>(m, k, n, Executor::Seq));
            let alpha_c32 = Complex::from_cartesian(0.75_f32, -0.5_f32);
            for (conj_l, conj_r) in [
                (Conj::No, Conj::No),
                (Conj::Yes, Conj::No),
                (Conj::No, Conj::Yes),
                (Conj::Yes, Conj::Yes),
            ] {
                let mut cc32_scalar = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
                let mut cc32_vector = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
                gemm_conj_with_options(
                    MatrixView::from_row_major(&ac32, m, k).unwrap(),
                    conj_l,
                    MatrixView::from_row_major(&bc32, k, n).unwrap(),
                    conj_r,
                    MatrixViewMut::from_row_major(&mut cc32_scalar, m, n).unwrap(),
                    Accum::Add,
                    alpha_c32,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceScalar,
                        ..Default::default()
                    },
                    MemStack::new(&mut bufc32),
                )
                .unwrap();
                gemm_conj_with_options(
                    MatrixView::from_row_major(&ac32, m, k).unwrap(),
                    conj_l,
                    MatrixView::from_row_major(&bc32, k, n).unwrap(),
                    conj_r,
                    MatrixViewMut::from_row_major(&mut cc32_vector, m, n).unwrap(),
                    Accum::Add,
                    alpha_c32,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceVector,
                        ..Default::default()
                    },
                    MemStack::new(&mut bufc32),
                )
                .unwrap();
                for (x, y) in cc32_scalar.iter().zip(&cc32_vector) {
                    assert!(
                        (x.re - y.re).abs() <= 1e-4 * (1.0 + x.re.abs())
                            && (x.im - y.im).abs() <= 1e-4 * (1.0 + x.im.abs()),
                        "Complex<f32> ({conj_l:?},{conj_r:?}) ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                    );
                }
            }
        }
    }
}
