//! Register-blocked `x86_64` `AVX2 + FMA` packed microkernels across all four scalar fields.

use super::{
    AVX2_C32_MR, AVX2_C32_NR, AVX2_C64_MR, AVX2_C64_NR, AVX2_F32_MR, AVX2_F32_NR, AVX2_F64_MR,
    AVX2_F64_NR,
};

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
