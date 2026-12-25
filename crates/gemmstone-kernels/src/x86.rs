//! Runtime-detected `x86_64` `AVX2 + FMA` and `AVX-512F` packed microkernels across all four
//! kernel scalar fields (`f64`, `f32`, `Complex<f64>`, `Complex<f32>`) for `portable::multiply`,
//! with portable tile-packing and indexing invariants verified across all host architectures.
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

/// Packed microtile row height for `x86_64` `AVX-512F` `f64` (`8` rows × `16` columns = 16 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX-512F` `f64` (`2 × __m512d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512F` `f32` (`16` rows × `16` columns = 16 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_MR: usize = 16;

/// Packed microtile column width for `x86_64` `AVX-512F` `f32` (`1 × __m512`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f64>` (`8` rows × `8` columns = 16 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f64>` (`2 × __m512d` holding 8 complex `f64`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f32>` (`8` rows × `16` columns = 16 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f32>` (`2 × __m512` holding 16 complex `f32`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_NR: usize = 16;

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
                let ok = std::arch::is_x86_feature_detected!("avx512f");
                CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx512f")
    }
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
/// 2 interleaved `Complex<f64>` values per YMM register, zero register spills).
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
        _MM_HINT_T0, _mm_prefetch, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_permute_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_xor_pd,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable interleaved
    // complex panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let sign_arr = [-0.0_f64, 0.0, -0.0, 0.0];
        let sign = _mm256_loadu_pd(sign_arr.as_ptr());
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
            let b0_rot = _mm256_xor_pd(_mm256_permute_pd::<0b0101>(b0), sign);
            let b1 = _mm256_loadu_pd(bp.add(4));
            let b1_rot = _mm256_xor_pd(_mm256_permute_pd::<0b0101>(b1), sign);

            let a0_re = _mm256_set1_pd(*ap);
            let a0_im = _mm256_set1_pd(*ap.add(1));
            c00 = _mm256_fmadd_pd(a0_re, b0, c00);
            c00 = _mm256_fmadd_pd(a0_im, b0_rot, c00);
            c01 = _mm256_fmadd_pd(a0_re, b1, c01);
            c01 = _mm256_fmadd_pd(a0_im, b1_rot, c01);

            let a1_re = _mm256_set1_pd(*ap.add(2));
            let a1_im = _mm256_set1_pd(*ap.add(3));
            c10 = _mm256_fmadd_pd(a1_re, b0, c10);
            c10 = _mm256_fmadd_pd(a1_im, b0_rot, c10);
            c11 = _mm256_fmadd_pd(a1_re, b1, c11);
            c11 = _mm256_fmadd_pd(a1_im, b1_rot, c11);

            let a2_re = _mm256_set1_pd(*ap.add(4));
            let a2_im = _mm256_set1_pd(*ap.add(5));
            c20 = _mm256_fmadd_pd(a2_re, b0, c20);
            c20 = _mm256_fmadd_pd(a2_im, b0_rot, c20);
            c21 = _mm256_fmadd_pd(a2_re, b1, c21);
            c21 = _mm256_fmadd_pd(a2_im, b1_rot, c21);

            let a3_re = _mm256_set1_pd(*ap.add(6));
            let a3_im = _mm256_set1_pd(*ap.add(7));
            c30 = _mm256_fmadd_pd(a3_re, b0, c30);
            c30 = _mm256_fmadd_pd(a3_im, b0_rot, c30);
            c31 = _mm256_fmadd_pd(a3_re, b1, c31);
            c31 = _mm256_fmadd_pd(a3_im, b1_rot, c31);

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
/// 4 interleaved `Complex<f32>` values per YMM register, zero register spills).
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
        _MM_HINT_T0, _mm_prefetch, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_permute_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_xor_ps,
    };

    // SAFETY: Caller guarantees `avx2` + `fma` CPU availability, `kc` readable interleaved
    // complex panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let sign_arr = [-0.0_f32, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0];
        let sign = _mm256_loadu_ps(sign_arr.as_ptr());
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
            let b0_rot = _mm256_xor_ps(_mm256_permute_ps::<0xB1>(b0), sign);
            let b1 = _mm256_loadu_ps(bp.add(8));
            let b1_rot = _mm256_xor_ps(_mm256_permute_ps::<0xB1>(b1), sign);

            let a0_re = _mm256_set1_ps(*ap);
            let a0_im = _mm256_set1_ps(*ap.add(1));
            c00 = _mm256_fmadd_ps(a0_re, b0, c00);
            c00 = _mm256_fmadd_ps(a0_im, b0_rot, c00);
            c01 = _mm256_fmadd_ps(a0_re, b1, c01);
            c01 = _mm256_fmadd_ps(a0_im, b1_rot, c01);

            let a1_re = _mm256_set1_ps(*ap.add(2));
            let a1_im = _mm256_set1_ps(*ap.add(3));
            c10 = _mm256_fmadd_ps(a1_re, b0, c10);
            c10 = _mm256_fmadd_ps(a1_im, b0_rot, c10);
            c11 = _mm256_fmadd_ps(a1_re, b1, c11);
            c11 = _mm256_fmadd_ps(a1_im, b1_rot, c11);

            let a2_re = _mm256_set1_ps(*ap.add(4));
            let a2_im = _mm256_set1_ps(*ap.add(5));
            c20 = _mm256_fmadd_ps(a2_re, b0, c20);
            c20 = _mm256_fmadd_ps(a2_im, b0_rot, c20);
            c21 = _mm256_fmadd_ps(a2_re, b1, c21);
            c21 = _mm256_fmadd_ps(a2_im, b1_rot, c21);

            let a3_re = _mm256_set1_ps(*ap.add(6));
            let a3_im = _mm256_set1_ps(*ap.add(7));
            c30 = _mm256_fmadd_ps(a3_re, b0, c30);
            c30 = _mm256_fmadd_ps(a3_im, b0_rot, c30);
            c31 = _mm256_fmadd_ps(a3_re, b1, c31);
            c31 = _mm256_fmadd_ps(a3_im, b1_rot, c31);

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

/// Register-blocked 2x K-unrolled `8x16` `f64` `AVX-512F` microkernel (`16` `__m512d` accumulators
/// out of 32 ZMM registers, zero register spills, software prefetching).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 8]` rows.
/// - `pb` must point to at least `kc` initialized `[f64; 16]` rows.
/// - `c` must point to a valid writable `[[f64; 16]; 8]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512f_8x16_f64(
    pa: *const [f64; AVX512_F64_MR],
    pb: *const [f64; AVX512_F64_NR],
    kc: usize,
    c: *mut [[f64; AVX512_F64_NR]; AVX512_F64_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_set1_pd,
        _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // a valid writable destination `c`.
    unsafe {
        let z = _mm512_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();
            let b0 = _mm512_loadu_pd(bp);
            let b1 = _mm512_loadu_pd(bp.add(8));

            let a0 = _mm512_set1_pd(*ap);
            c00 = _mm512_fmadd_pd(a0, b0, c00);
            c01 = _mm512_fmadd_pd(a0, b1, c01);
            let a1 = _mm512_set1_pd(*ap.add(1));
            c10 = _mm512_fmadd_pd(a1, b0, c10);
            c11 = _mm512_fmadd_pd(a1, b1, c11);
            let a2 = _mm512_set1_pd(*ap.add(2));
            c20 = _mm512_fmadd_pd(a2, b0, c20);
            c21 = _mm512_fmadd_pd(a2, b1, c21);
            let a3 = _mm512_set1_pd(*ap.add(3));
            c30 = _mm512_fmadd_pd(a3, b0, c30);
            c31 = _mm512_fmadd_pd(a3, b1, c31);
            let a4 = _mm512_set1_pd(*ap.add(4));
            c40 = _mm512_fmadd_pd(a4, b0, c40);
            c41 = _mm512_fmadd_pd(a4, b1, c41);
            let a5 = _mm512_set1_pd(*ap.add(5));
            c50 = _mm512_fmadd_pd(a5, b0, c50);
            c51 = _mm512_fmadd_pd(a5, b1, c51);
            let a6 = _mm512_set1_pd(*ap.add(6));
            c60 = _mm512_fmadd_pd(a6, b0, c60);
            c61 = _mm512_fmadd_pd(a6, b1, c61);
            let a7 = _mm512_set1_pd(*ap.add(7));
            c70 = _mm512_fmadd_pd(a7, b0, c70);
            c71 = _mm512_fmadd_pd(a7, b1, c71);

            k += 1;
        }

        let cp = c.cast::<f64>();
        _mm512_storeu_pd(cp, c00);
        _mm512_storeu_pd(cp.add(8), c01);
        _mm512_storeu_pd(cp.add(16), c10);
        _mm512_storeu_pd(cp.add(24), c11);
        _mm512_storeu_pd(cp.add(32), c20);
        _mm512_storeu_pd(cp.add(40), c21);
        _mm512_storeu_pd(cp.add(48), c30);
        _mm512_storeu_pd(cp.add(56), c31);
        _mm512_storeu_pd(cp.add(64), c40);
        _mm512_storeu_pd(cp.add(72), c41);
        _mm512_storeu_pd(cp.add(80), c50);
        _mm512_storeu_pd(cp.add(88), c51);
        _mm512_storeu_pd(cp.add(96), c60);
        _mm512_storeu_pd(cp.add(104), c61);
        _mm512_storeu_pd(cp.add(112), c70);
        _mm512_storeu_pd(cp.add(120), c71);
    }
}

/// Register-blocked `16x16` `f32` `AVX-512F` microkernel (`16` `__m512` accumulators out of 32
/// ZMM registers, zero register spills, software prefetching).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 16]` rows.
/// - `pb` must point to at least `kc` initialized `[f32; 16]` rows.
/// - `c` must point to a valid writable `[[f32; 16]; 16]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512f_16x16_f32(
    pa: *const [f32; AVX512_F32_MR],
    pb: *const [f32; AVX512_F32_NR],
    kc: usize,
    c: *mut [[f32; AVX512_F32_NR]; AVX512_F32_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable panels `pa`/`pb`, and
    // a valid writable destination `c`.
    unsafe {
        let z = _mm512_setzero_ps();
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
        let (mut c8, mut c9, mut c10, mut c11) = (z, z, z, z);
        let (mut c12, mut c13, mut c14, mut c15) = (z, z, z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();
            let b = _mm512_loadu_ps(bp);

            c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap), b, c0);
            c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(1)), b, c1);
            c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(2)), b, c2);
            c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(3)), b, c3);
            c4 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(4)), b, c4);
            c5 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(5)), b, c5);
            c6 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(6)), b, c6);
            c7 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(7)), b, c7);
            c8 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(8)), b, c8);
            c9 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(9)), b, c9);
            c10 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(10)), b, c10);
            c11 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(11)), b, c11);
            c12 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(12)), b, c12);
            c13 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(13)), b, c13);
            c14 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(14)), b, c14);
            c15 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(15)), b, c15);

            k += 1;
        }

        let cp = c.cast::<f32>();
        _mm512_storeu_ps(cp, c0);
        _mm512_storeu_ps(cp.add(16), c1);
        _mm512_storeu_ps(cp.add(32), c2);
        _mm512_storeu_ps(cp.add(48), c3);
        _mm512_storeu_ps(cp.add(64), c4);
        _mm512_storeu_ps(cp.add(80), c5);
        _mm512_storeu_ps(cp.add(96), c6);
        _mm512_storeu_ps(cp.add(112), c7);
        _mm512_storeu_ps(cp.add(128), c8);
        _mm512_storeu_ps(cp.add(144), c9);
        _mm512_storeu_ps(cp.add(160), c10);
        _mm512_storeu_ps(cp.add(176), c11);
        _mm512_storeu_ps(cp.add(192), c12);
        _mm512_storeu_ps(cp.add(208), c13);
        _mm512_storeu_ps(cp.add(224), c14);
        _mm512_storeu_ps(cp.add(240), c15);
    }
}

/// Register-blocked `8x8` `Complex<f64>` `AVX-512F` microkernel (`16` `__m512d` accumulators,
/// 4 interleaved `Complex<f64>` values per ZMM register, pure base `avx512f`).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f64; 16]` (8 interleaved `Complex<f64>`s).
/// - `pb` must point to at least `kc` initialized `[f64; 16]` (8 interleaved `Complex<f64>`s).
/// - `c` must point to a valid writable `[[f64; 16]; 8]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512f_8x8_c64(
    pa: *const [f64; AVX512_C64_MR * 2],
    pb: *const [f64; AVX512_C64_NR * 2],
    kc: usize,
    c: *mut [[f64; AVX512_C64_NR * 2]; AVX512_C64_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mul_pd,
        _mm512_permute_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let sign_arr = [-1.0_f64, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
        let sign = _mm512_loadu_pd(sign_arr.as_ptr());
        let z = _mm512_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();

            let b0 = _mm512_loadu_pd(bp);
            let b0_rot = _mm512_mul_pd(_mm512_permute_pd::<0x55>(b0), sign);
            let b1 = _mm512_loadu_pd(bp.add(8));
            let b1_rot = _mm512_mul_pd(_mm512_permute_pd::<0x55>(b1), sign);

            macro_rules! row_step {
                ($r:expr, $acc0:ident, $acc1:ident) => {
                    let ar = _mm512_set1_pd(*ap.add($r * 2));
                    let ai = _mm512_set1_pd(*ap.add($r * 2 + 1));
                    $acc0 = _mm512_fmadd_pd(ar, b0, $acc0);
                    $acc0 = _mm512_fmadd_pd(ai, b0_rot, $acc0);
                    $acc1 = _mm512_fmadd_pd(ar, b1, $acc1);
                    $acc1 = _mm512_fmadd_pd(ai, b1_rot, $acc1);
                };
            }

            row_step!(0, c00, c01);
            row_step!(1, c10, c11);
            row_step!(2, c20, c21);
            row_step!(3, c30, c31);
            row_step!(4, c40, c41);
            row_step!(5, c50, c51);
            row_step!(6, c60, c61);
            row_step!(7, c70, c71);

            k += 1;
        }

        let cp = c.cast::<f64>();
        _mm512_storeu_pd(cp, c00);
        _mm512_storeu_pd(cp.add(8), c01);
        _mm512_storeu_pd(cp.add(16), c10);
        _mm512_storeu_pd(cp.add(24), c11);
        _mm512_storeu_pd(cp.add(32), c20);
        _mm512_storeu_pd(cp.add(40), c21);
        _mm512_storeu_pd(cp.add(48), c30);
        _mm512_storeu_pd(cp.add(56), c31);
        _mm512_storeu_pd(cp.add(64), c40);
        _mm512_storeu_pd(cp.add(72), c41);
        _mm512_storeu_pd(cp.add(80), c50);
        _mm512_storeu_pd(cp.add(88), c51);
        _mm512_storeu_pd(cp.add(96), c60);
        _mm512_storeu_pd(cp.add(104), c61);
        _mm512_storeu_pd(cp.add(112), c70);
        _mm512_storeu_pd(cp.add(120), c71);
    }
}

/// Register-blocked `8x16` `Complex<f32>` `AVX-512F` microkernel (`16` `__m512` accumulators,
/// 8 interleaved `Complex<f32>` values per ZMM register, pure base `avx512f`).
///
/// # Safety
/// - The executing CPU must support `avx512f` (`has_avx512f() == true`).
/// - `pa` must point to at least `kc` initialized `[f32; 16]` (8 interleaved `Complex<f32>`s).
/// - `pb` must point to at least `kc` initialized `[f32; 32]` (16 interleaved `Complex<f32>`s).
/// - `c` must point to a valid writable `[[f32; 32]; 8]` tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn avx512f_8x16_c32(
    pa: *const [f32; AVX512_C32_MR * 2],
    pb: *const [f32; AVX512_C32_NR * 2],
    kc: usize,
    c: *mut [[f32; AVX512_C32_NR * 2]; AVX512_C32_MR],
) {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps,
        _mm512_permute_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    // SAFETY: Caller guarantees `avx512f` CPU availability, `kc` readable interleaved complex
    // panels `pa`/`pb`, and writable destination `c`.
    unsafe {
        let sign_arr = [
            -1.0_f32, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
            1.0,
        ];
        let sign = _mm512_loadu_ps(sign_arr.as_ptr());
        let z = _mm512_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k < kc {
            if k + 8 < kc {
                _mm_prefetch::<_MM_HINT_T0>(pa.add(k + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pb.add(k + 8).cast::<i8>());
            }

            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();

            let b0 = _mm512_loadu_ps(bp);
            let b0_rot = _mm512_mul_ps(_mm512_permute_ps::<0xB1>(b0), sign);
            let b1 = _mm512_loadu_ps(bp.add(16));
            let b1_rot = _mm512_mul_ps(_mm512_permute_ps::<0xB1>(b1), sign);

            macro_rules! row_step {
                ($r:expr, $acc0:ident, $acc1:ident) => {
                    let ar = _mm512_set1_ps(*ap.add($r * 2));
                    let ai = _mm512_set1_ps(*ap.add($r * 2 + 1));
                    $acc0 = _mm512_fmadd_ps(ar, b0, $acc0);
                    $acc0 = _mm512_fmadd_ps(ai, b0_rot, $acc0);
                    $acc1 = _mm512_fmadd_ps(ar, b1, $acc1);
                    $acc1 = _mm512_fmadd_ps(ai, b1_rot, $acc1);
                };
            }

            row_step!(0, c00, c01);
            row_step!(1, c10, c11);
            row_step!(2, c20, c21);
            row_step!(3, c30, c31);
            row_step!(4, c40, c41);
            row_step!(5, c50, c51);
            row_step!(6, c60, c61);
            row_step!(7, c70, c71);

            k += 1;
        }

        let cp = c.cast::<f32>();
        _mm512_storeu_ps(cp, c00);
        _mm512_storeu_ps(cp.add(16), c01);
        _mm512_storeu_ps(cp.add(32), c10);
        _mm512_storeu_ps(cp.add(48), c11);
        _mm512_storeu_ps(cp.add(64), c20);
        _mm512_storeu_ps(cp.add(80), c21);
        _mm512_storeu_ps(cp.add(96), c30);
        _mm512_storeu_ps(cp.add(112), c31);
        _mm512_storeu_ps(cp.add(128), c40);
        _mm512_storeu_ps(cp.add(144), c41);
        _mm512_storeu_ps(cp.add(160), c50);
        _mm512_storeu_ps(cp.add(176), c51);
        _mm512_storeu_ps(cp.add(192), c60);
        _mm512_storeu_ps(cp.add(208), c61);
        _mm512_storeu_ps(cp.add(224), c70);
        _mm512_storeu_ps(cp.add(240), c71);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
        pack_numeric,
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
            assert!(AVX512_F64_MR.is_multiple_of(8));
            assert!(AVX512_F64_NR.is_multiple_of(16));
            assert!(AVX512_F32_MR.is_multiple_of(16));
            assert!(AVX512_F32_NR.is_multiple_of(16));
            assert!(AVX512_C64_MR.is_multiple_of(8));
            assert!(AVX512_C64_NR.is_multiple_of(8));
            assert!(AVX512_C32_MR.is_multiple_of(8));
            assert!(AVX512_C32_NR.is_multiple_of(16));
            assert!(128usize.is_multiple_of(AVX2_F64_NR));
            assert!(128usize.is_multiple_of(AVX2_F32_NR));
            assert!(128usize.is_multiple_of(AVX2_C64_NR));
            assert!(128usize.is_multiple_of(AVX2_C32_NR));
            assert!(128usize.is_multiple_of(AVX512_F64_NR));
            assert!(128usize.is_multiple_of(AVX512_F32_NR));
            assert!(128usize.is_multiple_of(AVX512_C64_NR));
            assert!(128usize.is_multiple_of(AVX512_C32_NR));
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

        // Verify all 4 AVX-512F tile geometries.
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

            for &(accum, alpha) in &[(Accum::Replace, 1.5_f64), (Accum::Add, -0.75_f64)] {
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
            let mut cc_scalar = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            let mut cc_vector = vec![Complex::from_cartesian(0.5, -0.25); m * n];
            let mut bufc = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));
            let alpha_c = Complex::from_cartesian(0.75, -0.5);
            gemm_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                MatrixView::from_row_major(&bc, k, n).unwrap(),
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
            gemm_with_options(
                MatrixView::from_row_major(&ac, m, k).unwrap(),
                MatrixView::from_row_major(&bc, k, n).unwrap(),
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
                    "Complex<f64> ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                );
            }

            let ac32: Vec<Complex<f32>> = ac
                .iter()
                .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
                .collect();
            let bc32: Vec<Complex<f32>> = bc
                .iter()
                .map(|z| Complex::from_cartesian(z.re as f32, z.im as f32))
                .collect();
            let mut cc32_scalar = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
            let mut cc32_vector = vec![Complex::from_cartesian(0.25_f32, -0.5_f32); m * n];
            let mut bufc32 =
                MemBuffer::new(gemm_scratch_req::<Complex<f32>>(m, k, n, Executor::Seq));
            let alpha_c32 = Complex::from_cartesian(0.75_f32, -0.5_f32);
            gemm_with_options(
                MatrixView::from_row_major(&ac32, m, k).unwrap(),
                MatrixView::from_row_major(&bc32, k, n).unwrap(),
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
            gemm_with_options(
                MatrixView::from_row_major(&ac32, m, k).unwrap(),
                MatrixView::from_row_major(&bc32, k, n).unwrap(),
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
                    "Complex<f32> ForceScalar vs ForceVector mismatch: {x:?} vs {y:?}"
                );
            }
        }
    }
}
