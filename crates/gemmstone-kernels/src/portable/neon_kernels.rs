//! Register-blocked ARMv8.0 NEON `fmla` microkernels for `f64`, `f32`, `Complex<f64>`,
//! and `Complex<f32>`.

#[inline(always)]
unsafe fn prefetch_l1<T>(ptr: *const T) {
    // SAFETY: `prfm pldl1keep` is a non-faulting L1 read-prefetch hint with no architectural state change.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

/// Register-blocked 2x K-unrolled 8x4 `f64` NEON `fmla.2d` microkernel
/// (16 vector accumulators, 0 spills, L1 prefetching).
///
/// # Safety
/// `pa` and `pb` must each point to `kc` initialized `[f64; 8]` and `[f64; 4]` rows respectively,
/// and `c` must point to a valid writable `[[f64; 4]; 8]` accumulator tile.
#[inline(always)]
pub(super) unsafe fn neon_fmla_8x4_f64(
    pa: *const [f64; 8],
    pb: *const [f64; 4],
    kc: usize,
    c: *mut [[f64; 4]; 8],
) {
    use core::arch::aarch64::*;
    // SAFETY: Caller guarantees `kc` readable `pa`/`pb` panels and writable `c`.
    unsafe {
        let z = vdupq_n_f64(0.0);
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                prefetch_l1(pa.add(k + 8));
                prefetch_l1(pb.add(k + 8));
            }
            let ap0 = pa.add(k).cast::<f64>();
            let bp0 = pb.add(k).cast::<f64>();
            let ap1 = pa.add(k + 1).cast::<f64>();
            let bp1 = pb.add(k + 1).cast::<f64>();

            let b0_0 = vld1q_f64(bp0);
            let b1_0 = vld1q_f64(bp0.add(2));
            let a01_0 = vld1q_f64(ap0);
            let a23_0 = vld1q_f64(ap0.add(2));
            let a45_0 = vld1q_f64(ap0.add(4));
            let a67_0 = vld1q_f64(ap0.add(6));

            let b0_1 = vld1q_f64(bp1);
            let b1_1 = vld1q_f64(bp1.add(2));

            c00 = vfmaq_laneq_f64::<0>(c00, b0_0, a01_0);
            c01 = vfmaq_laneq_f64::<0>(c01, b1_0, a01_0);
            c10 = vfmaq_laneq_f64::<1>(c10, b0_0, a01_0);
            c11 = vfmaq_laneq_f64::<1>(c11, b1_0, a01_0);

            c20 = vfmaq_laneq_f64::<0>(c20, b0_0, a23_0);
            c21 = vfmaq_laneq_f64::<0>(c21, b1_0, a23_0);
            c30 = vfmaq_laneq_f64::<1>(c30, b0_0, a23_0);
            c31 = vfmaq_laneq_f64::<1>(c31, b1_0, a23_0);

            let a01_1 = vld1q_f64(ap1);
            let a23_1 = vld1q_f64(ap1.add(2));

            c40 = vfmaq_laneq_f64::<0>(c40, b0_0, a45_0);
            c41 = vfmaq_laneq_f64::<0>(c41, b1_0, a45_0);
            c50 = vfmaq_laneq_f64::<1>(c50, b0_0, a45_0);
            c51 = vfmaq_laneq_f64::<1>(c51, b1_0, a45_0);

            c60 = vfmaq_laneq_f64::<0>(c60, b0_0, a67_0);
            c61 = vfmaq_laneq_f64::<0>(c61, b1_0, a67_0);
            c70 = vfmaq_laneq_f64::<1>(c70, b0_0, a67_0);
            c71 = vfmaq_laneq_f64::<1>(c71, b1_0, a67_0);

            let a45_1 = vld1q_f64(ap1.add(4));
            let a67_1 = vld1q_f64(ap1.add(6));

            c00 = vfmaq_laneq_f64::<0>(c00, b0_1, a01_1);
            c01 = vfmaq_laneq_f64::<0>(c01, b1_1, a01_1);
            c10 = vfmaq_laneq_f64::<1>(c10, b0_1, a01_1);
            c11 = vfmaq_laneq_f64::<1>(c11, b1_1, a01_1);

            c20 = vfmaq_laneq_f64::<0>(c20, b0_1, a23_1);
            c21 = vfmaq_laneq_f64::<0>(c21, b1_1, a23_1);
            c30 = vfmaq_laneq_f64::<1>(c30, b0_1, a23_1);
            c31 = vfmaq_laneq_f64::<1>(c31, b1_1, a23_1);

            c40 = vfmaq_laneq_f64::<0>(c40, b0_1, a45_1);
            c41 = vfmaq_laneq_f64::<0>(c41, b1_1, a45_1);
            c50 = vfmaq_laneq_f64::<1>(c50, b0_1, a45_1);
            c51 = vfmaq_laneq_f64::<1>(c51, b1_1, a45_1);

            c60 = vfmaq_laneq_f64::<0>(c60, b0_1, a67_1);
            c61 = vfmaq_laneq_f64::<0>(c61, b1_1, a67_1);
            c70 = vfmaq_laneq_f64::<1>(c70, b0_1, a67_1);
            c71 = vfmaq_laneq_f64::<1>(c71, b1_1, a67_1);

            k += 2;
        }
        if k < kc {
            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();
            let b0 = vld1q_f64(bp);
            let b1 = vld1q_f64(bp.add(2));

            let a01 = vld1q_f64(ap);
            let a23 = vld1q_f64(ap.add(2));
            let a45 = vld1q_f64(ap.add(4));
            let a67 = vld1q_f64(ap.add(6));

            c00 = vfmaq_laneq_f64::<0>(c00, b0, a01);
            c01 = vfmaq_laneq_f64::<0>(c01, b1, a01);
            c10 = vfmaq_laneq_f64::<1>(c10, b0, a01);
            c11 = vfmaq_laneq_f64::<1>(c11, b1, a01);

            c20 = vfmaq_laneq_f64::<0>(c20, b0, a23);
            c21 = vfmaq_laneq_f64::<0>(c21, b1, a23);
            c30 = vfmaq_laneq_f64::<1>(c30, b0, a23);
            c31 = vfmaq_laneq_f64::<1>(c31, b1, a23);

            c40 = vfmaq_laneq_f64::<0>(c40, b0, a45);
            c41 = vfmaq_laneq_f64::<0>(c41, b1, a45);
            c50 = vfmaq_laneq_f64::<1>(c50, b0, a45);
            c51 = vfmaq_laneq_f64::<1>(c51, b1, a45);

            c60 = vfmaq_laneq_f64::<0>(c60, b0, a67);
            c61 = vfmaq_laneq_f64::<0>(c61, b1, a67);
            c70 = vfmaq_laneq_f64::<1>(c70, b0, a67);
            c71 = vfmaq_laneq_f64::<1>(c71, b1, a67);
        }

        let cp = c.cast::<f64>();
        vst1q_f64(cp.add(0), c00);
        vst1q_f64(cp.add(2), c01);
        vst1q_f64(cp.add(4), c10);
        vst1q_f64(cp.add(6), c11);
        vst1q_f64(cp.add(8), c20);
        vst1q_f64(cp.add(10), c21);
        vst1q_f64(cp.add(12), c30);
        vst1q_f64(cp.add(14), c31);
        vst1q_f64(cp.add(16), c40);
        vst1q_f64(cp.add(18), c41);
        vst1q_f64(cp.add(20), c50);
        vst1q_f64(cp.add(22), c51);
        vst1q_f64(cp.add(24), c60);
        vst1q_f64(cp.add(26), c61);
        vst1q_f64(cp.add(28), c70);
        vst1q_f64(cp.add(30), c71);
    }
}

/// Register-blocked 2x K-unrolled 8x8 `f32` NEON `fmla.4s` microkernel
/// (16 vector accumulators, 0 spills, 4.0 FLOPs/load).
///
/// # Safety
/// `pa` and `pb` must each point to `kc` initialized `[f32; 8]` rows, and `c` must point to a
/// valid writable `[[f32; 8]; 8]` accumulator tile.
#[inline(always)]
pub(super) unsafe fn neon_fmla_8x8_f32(
    pa: *const [f32; 8],
    pb: *const [f32; 8],
    kc: usize,
    c: *mut [[f32; 8]; 8],
) {
    use core::arch::aarch64::*;
    // SAFETY: Caller guarantees `kc` readable `pa`/`pb` panels and writable `c`.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                prefetch_l1(pa.add(k + 8));
                prefetch_l1(pb.add(k + 8));
            }
            let ap0 = pa.add(k).cast::<f32>();
            let bp0 = pb.add(k).cast::<f32>();
            let ap1 = pa.add(k + 1).cast::<f32>();
            let bp1 = pb.add(k + 1).cast::<f32>();

            let b0_0 = vld1q_f32(bp0);
            let b1_0 = vld1q_f32(bp0.add(4));
            let a03_0 = vld1q_f32(ap0);
            let a47_0 = vld1q_f32(ap0.add(4));

            let b0_1 = vld1q_f32(bp1);
            let b1_1 = vld1q_f32(bp1.add(4));
            let a03_1 = vld1q_f32(ap1);
            let a47_1 = vld1q_f32(ap1.add(4));

            c00 = vfmaq_laneq_f32::<0>(c00, b0_0, a03_0);
            c01 = vfmaq_laneq_f32::<0>(c01, b1_0, a03_0);
            c10 = vfmaq_laneq_f32::<1>(c10, b0_0, a03_0);
            c11 = vfmaq_laneq_f32::<1>(c11, b1_0, a03_0);
            c20 = vfmaq_laneq_f32::<2>(c20, b0_0, a03_0);
            c21 = vfmaq_laneq_f32::<2>(c21, b1_0, a03_0);
            c30 = vfmaq_laneq_f32::<3>(c30, b0_0, a03_0);
            c31 = vfmaq_laneq_f32::<3>(c31, b1_0, a03_0);

            c40 = vfmaq_laneq_f32::<0>(c40, b0_0, a47_0);
            c41 = vfmaq_laneq_f32::<0>(c41, b1_0, a47_0);
            c50 = vfmaq_laneq_f32::<1>(c50, b0_0, a47_0);
            c51 = vfmaq_laneq_f32::<1>(c51, b1_0, a47_0);
            c60 = vfmaq_laneq_f32::<2>(c60, b0_0, a47_0);
            c61 = vfmaq_laneq_f32::<2>(c61, b1_0, a47_0);
            c70 = vfmaq_laneq_f32::<3>(c70, b0_0, a47_0);
            c71 = vfmaq_laneq_f32::<3>(c71, b1_0, a47_0);

            c00 = vfmaq_laneq_f32::<0>(c00, b0_1, a03_1);
            c01 = vfmaq_laneq_f32::<0>(c01, b1_1, a03_1);
            c10 = vfmaq_laneq_f32::<1>(c10, b0_1, a03_1);
            c11 = vfmaq_laneq_f32::<1>(c11, b1_1, a03_1);
            c20 = vfmaq_laneq_f32::<2>(c20, b0_1, a03_1);
            c21 = vfmaq_laneq_f32::<2>(c21, b1_1, a03_1);
            c30 = vfmaq_laneq_f32::<3>(c30, b0_1, a03_1);
            c31 = vfmaq_laneq_f32::<3>(c31, b1_1, a03_1);

            c40 = vfmaq_laneq_f32::<0>(c40, b0_1, a47_1);
            c41 = vfmaq_laneq_f32::<0>(c41, b1_1, a47_1);
            c50 = vfmaq_laneq_f32::<1>(c50, b0_1, a47_1);
            c51 = vfmaq_laneq_f32::<1>(c51, b1_1, a47_1);
            c60 = vfmaq_laneq_f32::<2>(c60, b0_1, a47_1);
            c61 = vfmaq_laneq_f32::<2>(c61, b1_1, a47_1);
            c70 = vfmaq_laneq_f32::<3>(c70, b0_1, a47_1);
            c71 = vfmaq_laneq_f32::<3>(c71, b1_1, a47_1);

            k += 2;
        }
        if k < kc {
            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let a03 = vld1q_f32(ap);
            let a47 = vld1q_f32(ap.add(4));

            c00 = vfmaq_laneq_f32::<0>(c00, b0, a03);
            c01 = vfmaq_laneq_f32::<0>(c01, b1, a03);
            c10 = vfmaq_laneq_f32::<1>(c10, b0, a03);
            c11 = vfmaq_laneq_f32::<1>(c11, b1, a03);
            c20 = vfmaq_laneq_f32::<2>(c20, b0, a03);
            c21 = vfmaq_laneq_f32::<2>(c21, b1, a03);
            c30 = vfmaq_laneq_f32::<3>(c30, b0, a03);
            c31 = vfmaq_laneq_f32::<3>(c31, b1, a03);

            c40 = vfmaq_laneq_f32::<0>(c40, b0, a47);
            c41 = vfmaq_laneq_f32::<0>(c41, b1, a47);
            c50 = vfmaq_laneq_f32::<1>(c50, b0, a47);
            c51 = vfmaq_laneq_f32::<1>(c51, b1, a47);
            c60 = vfmaq_laneq_f32::<2>(c60, b0, a47);
            c61 = vfmaq_laneq_f32::<2>(c61, b1, a47);
            c70 = vfmaq_laneq_f32::<3>(c70, b0, a47);
            c71 = vfmaq_laneq_f32::<3>(c71, b1, a47);
        }

        let cp = c.cast::<f32>();
        vst1q_f32(cp.add(0), c00);
        vst1q_f32(cp.add(4), c01);
        vst1q_f32(cp.add(8), c10);
        vst1q_f32(cp.add(12), c11);
        vst1q_f32(cp.add(16), c20);
        vst1q_f32(cp.add(20), c21);
        vst1q_f32(cp.add(24), c30);
        vst1q_f32(cp.add(28), c31);
        vst1q_f32(cp.add(32), c40);
        vst1q_f32(cp.add(36), c41);
        vst1q_f32(cp.add(40), c50);
        vst1q_f32(cp.add(44), c51);
        vst1q_f32(cp.add(48), c60);
        vst1q_f32(cp.add(52), c61);
        vst1q_f32(cp.add(56), c70);
        vst1q_f32(cp.add(60), c71);
    }
}

/// Register-blocked 4x4 `Complex<f64>` baseline ARMv8.0 NEON microkernel
/// (16 `float64x2_t` complex accumulators, 0 spills).
///
/// # Safety
/// `pa` and `pb` must each point to `kc` initialized `[f64; 8]` (4 interleaved complex `f64`s),
/// and `c` must point to a valid writable `[[f64; 8]; 4]` tile.
#[inline(always)]
pub(super) unsafe fn neon_fmla_4x4_c64(
    pa: *const [f64; 8],
    pb: *const [f64; 8],
    kc: usize,
    c: *mut [[f64; 8]; 4],
) {
    use core::arch::aarch64::*;
    // SAFETY: Caller guarantees `kc` readable `pa`/`pb` panels and writable `c`.
    unsafe {
        let z = vdupq_n_f64(0.0);
        let sign = vld1q_f64([-1.0_f64, 1.0].as_ptr());
        let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
        let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
        let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
        let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                prefetch_l1(pa.add(k + 8));
                prefetch_l1(pb.add(k + 8));
            }

            macro_rules! c64_step {
                ($idx:expr) => {
                    let ap = pa.add($idx).cast::<f64>();
                    let bp = pb.add($idx).cast::<f64>();

                    let b0 = vld1q_f64(bp);
                    let b1 = vld1q_f64(bp.add(2));
                    let b2 = vld1q_f64(bp.add(4));
                    let b3 = vld1q_f64(bp.add(6));

                    let br0 = vmulq_f64(vextq_f64::<1>(b0, b0), sign);
                    let br1 = vmulq_f64(vextq_f64::<1>(b1, b1), sign);
                    let br2 = vmulq_f64(vextq_f64::<1>(b2, b2), sign);
                    let br3 = vmulq_f64(vextq_f64::<1>(b3, b3), sign);

                    let a0 = vld1q_f64(ap);
                    c00 = vfmaq_laneq_f64::<0>(c00, b0, a0);
                    c00 = vfmaq_laneq_f64::<1>(c00, br0, a0);
                    c01 = vfmaq_laneq_f64::<0>(c01, b1, a0);
                    c01 = vfmaq_laneq_f64::<1>(c01, br1, a0);
                    c02 = vfmaq_laneq_f64::<0>(c02, b2, a0);
                    c02 = vfmaq_laneq_f64::<1>(c02, br2, a0);
                    c03 = vfmaq_laneq_f64::<0>(c03, b3, a0);
                    c03 = vfmaq_laneq_f64::<1>(c03, br3, a0);

                    let a1 = vld1q_f64(ap.add(2));
                    c10 = vfmaq_laneq_f64::<0>(c10, b0, a1);
                    c10 = vfmaq_laneq_f64::<1>(c10, br0, a1);
                    c11 = vfmaq_laneq_f64::<0>(c11, b1, a1);
                    c11 = vfmaq_laneq_f64::<1>(c11, br1, a1);
                    c12 = vfmaq_laneq_f64::<0>(c12, b2, a1);
                    c12 = vfmaq_laneq_f64::<1>(c12, br2, a1);
                    c13 = vfmaq_laneq_f64::<0>(c13, b3, a1);
                    c13 = vfmaq_laneq_f64::<1>(c13, br3, a1);

                    let a2 = vld1q_f64(ap.add(4));
                    c20 = vfmaq_laneq_f64::<0>(c20, b0, a2);
                    c20 = vfmaq_laneq_f64::<1>(c20, br0, a2);
                    c21 = vfmaq_laneq_f64::<0>(c21, b1, a2);
                    c21 = vfmaq_laneq_f64::<1>(c21, br1, a2);
                    c22 = vfmaq_laneq_f64::<0>(c22, b2, a2);
                    c22 = vfmaq_laneq_f64::<1>(c22, br2, a2);
                    c23 = vfmaq_laneq_f64::<0>(c23, b3, a2);
                    c23 = vfmaq_laneq_f64::<1>(c23, br3, a2);

                    let a3 = vld1q_f64(ap.add(6));
                    c30 = vfmaq_laneq_f64::<0>(c30, b0, a3);
                    c30 = vfmaq_laneq_f64::<1>(c30, br0, a3);
                    c31 = vfmaq_laneq_f64::<0>(c31, b1, a3);
                    c31 = vfmaq_laneq_f64::<1>(c31, br1, a3);
                    c32 = vfmaq_laneq_f64::<0>(c32, b2, a3);
                    c32 = vfmaq_laneq_f64::<1>(c32, br2, a3);
                    c33 = vfmaq_laneq_f64::<0>(c33, b3, a3);
                    c33 = vfmaq_laneq_f64::<1>(c33, br3, a3);
                };
            }

            c64_step!(k);
            c64_step!(k + 1);
            k += 2;
        }
        if k < kc {
            let ap = pa.add(k).cast::<f64>();
            let bp = pb.add(k).cast::<f64>();

            let b0 = vld1q_f64(bp);
            let b1 = vld1q_f64(bp.add(2));
            let b2 = vld1q_f64(bp.add(4));
            let b3 = vld1q_f64(bp.add(6));

            let br0 = vmulq_f64(vextq_f64::<1>(b0, b0), sign);
            let br1 = vmulq_f64(vextq_f64::<1>(b1, b1), sign);
            let br2 = vmulq_f64(vextq_f64::<1>(b2, b2), sign);
            let br3 = vmulq_f64(vextq_f64::<1>(b3, b3), sign);

            let a0 = vld1q_f64(ap);
            c00 = vfmaq_laneq_f64::<0>(c00, b0, a0);
            c00 = vfmaq_laneq_f64::<1>(c00, br0, a0);
            c01 = vfmaq_laneq_f64::<0>(c01, b1, a0);
            c01 = vfmaq_laneq_f64::<1>(c01, br1, a0);
            c02 = vfmaq_laneq_f64::<0>(c02, b2, a0);
            c02 = vfmaq_laneq_f64::<1>(c02, br2, a0);
            c03 = vfmaq_laneq_f64::<0>(c03, b3, a0);
            c03 = vfmaq_laneq_f64::<1>(c03, br3, a0);

            let a1 = vld1q_f64(ap.add(2));
            c10 = vfmaq_laneq_f64::<0>(c10, b0, a1);
            c10 = vfmaq_laneq_f64::<1>(c10, br0, a1);
            c11 = vfmaq_laneq_f64::<0>(c11, b1, a1);
            c11 = vfmaq_laneq_f64::<1>(c11, br1, a1);
            c12 = vfmaq_laneq_f64::<0>(c12, b2, a1);
            c12 = vfmaq_laneq_f64::<1>(c12, br2, a1);
            c13 = vfmaq_laneq_f64::<0>(c13, b3, a1);
            c13 = vfmaq_laneq_f64::<1>(c13, br3, a1);

            let a2 = vld1q_f64(ap.add(4));
            c20 = vfmaq_laneq_f64::<0>(c20, b0, a2);
            c20 = vfmaq_laneq_f64::<1>(c20, br0, a2);
            c21 = vfmaq_laneq_f64::<0>(c21, b1, a2);
            c21 = vfmaq_laneq_f64::<1>(c21, br1, a2);
            c22 = vfmaq_laneq_f64::<0>(c22, b2, a2);
            c22 = vfmaq_laneq_f64::<1>(c22, br2, a2);
            c23 = vfmaq_laneq_f64::<0>(c23, b3, a2);
            c23 = vfmaq_laneq_f64::<1>(c23, br3, a2);

            let a3 = vld1q_f64(ap.add(6));
            c30 = vfmaq_laneq_f64::<0>(c30, b0, a3);
            c30 = vfmaq_laneq_f64::<1>(c30, br0, a3);
            c31 = vfmaq_laneq_f64::<0>(c31, b1, a3);
            c31 = vfmaq_laneq_f64::<1>(c31, br1, a3);
            c32 = vfmaq_laneq_f64::<0>(c32, b2, a3);
            c32 = vfmaq_laneq_f64::<1>(c32, br2, a3);
            c33 = vfmaq_laneq_f64::<0>(c33, b3, a3);
            c33 = vfmaq_laneq_f64::<1>(c33, br3, a3);
        }

        let cp = c.cast::<f64>();
        vst1q_f64(cp.add(0), c00);
        vst1q_f64(cp.add(2), c01);
        vst1q_f64(cp.add(4), c02);
        vst1q_f64(cp.add(6), c03);
        vst1q_f64(cp.add(8), c10);
        vst1q_f64(cp.add(10), c11);
        vst1q_f64(cp.add(12), c12);
        vst1q_f64(cp.add(14), c13);
        vst1q_f64(cp.add(16), c20);
        vst1q_f64(cp.add(18), c21);
        vst1q_f64(cp.add(20), c22);
        vst1q_f64(cp.add(22), c23);
        vst1q_f64(cp.add(24), c30);
        vst1q_f64(cp.add(26), c31);
        vst1q_f64(cp.add(28), c32);
        vst1q_f64(cp.add(30), c33);
    }
}

/// Register-blocked 8x4 `Complex<f32>` baseline ARMv8.0 NEON microkernel
/// (16 `float32x4_t` accumulators holding 2 complex values each, 128 real FMAs/step, 0 spills).
///
/// # Safety
/// `pa` must point to `kc` initialized `[f32; 16]` (8 interleaved complex `f32`s),
/// `pb` must point to `kc` initialized `[f32; 8]` (4 interleaved complex `f32`s), and `c` must
/// point to a valid writable `[[f32; 8]; 8]` tile.
#[inline(always)]
pub(super) unsafe fn neon_fmla_8x4_c32(
    pa: *const [f32; 16],
    pb: *const [f32; 8],
    kc: usize,
    c: *mut [[f32; 8]; 8],
) {
    use core::arch::aarch64::*;
    // SAFETY: Caller guarantees `kc` readable `pa`/`pb` panels and writable `c`.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let sign = vld1q_f32([-1.0_f32, 1.0, -1.0, 1.0].as_ptr());
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);
        let (mut c60, mut c61) = (z, z);
        let (mut c70, mut c71) = (z, z);

        let mut k = 0usize;
        while k + 1 < kc {
            if k + 8 < kc {
                prefetch_l1(pa.add(k + 8));
                prefetch_l1(pb.add(k + 8));
            }

            macro_rules! c32_step {
                ($idx:expr) => {
                    let ap = pa.add($idx).cast::<f32>();
                    let bp = pb.add($idx).cast::<f32>();

                    let b01 = vld1q_f32(bp);
                    let b23 = vld1q_f32(bp.add(4));
                    let b01_rot = vmulq_f32(vrev64q_f32(b01), sign);
                    let b23_rot = vmulq_f32(vrev64q_f32(b23), sign);

                    let a01 = vld1q_f32(ap);
                    c00 = vfmaq_laneq_f32::<0>(c00, b01, a01);
                    c00 = vfmaq_laneq_f32::<1>(c00, b01_rot, a01);
                    c01 = vfmaq_laneq_f32::<0>(c01, b23, a01);
                    c01 = vfmaq_laneq_f32::<1>(c01, b23_rot, a01);
                    c10 = vfmaq_laneq_f32::<2>(c10, b01, a01);
                    c10 = vfmaq_laneq_f32::<3>(c10, b01_rot, a01);
                    c11 = vfmaq_laneq_f32::<2>(c11, b23, a01);
                    c11 = vfmaq_laneq_f32::<3>(c11, b23_rot, a01);

                    let a23 = vld1q_f32(ap.add(4));
                    c20 = vfmaq_laneq_f32::<0>(c20, b01, a23);
                    c20 = vfmaq_laneq_f32::<1>(c20, b01_rot, a23);
                    c21 = vfmaq_laneq_f32::<0>(c21, b23, a23);
                    c21 = vfmaq_laneq_f32::<1>(c21, b23_rot, a23);
                    c30 = vfmaq_laneq_f32::<2>(c30, b01, a23);
                    c30 = vfmaq_laneq_f32::<3>(c30, b01_rot, a23);
                    c31 = vfmaq_laneq_f32::<2>(c31, b23, a23);
                    c31 = vfmaq_laneq_f32::<3>(c31, b23_rot, a23);

                    let a45 = vld1q_f32(ap.add(8));
                    c40 = vfmaq_laneq_f32::<0>(c40, b01, a45);
                    c40 = vfmaq_laneq_f32::<1>(c40, b01_rot, a45);
                    c41 = vfmaq_laneq_f32::<0>(c41, b23, a45);
                    c41 = vfmaq_laneq_f32::<1>(c41, b23_rot, a45);
                    c50 = vfmaq_laneq_f32::<2>(c50, b01, a45);
                    c50 = vfmaq_laneq_f32::<3>(c50, b01_rot, a45);
                    c51 = vfmaq_laneq_f32::<2>(c51, b23, a45);
                    c51 = vfmaq_laneq_f32::<3>(c51, b23_rot, a45);

                    let a67 = vld1q_f32(ap.add(12));
                    c60 = vfmaq_laneq_f32::<0>(c60, b01, a67);
                    c60 = vfmaq_laneq_f32::<1>(c60, b01_rot, a67);
                    c61 = vfmaq_laneq_f32::<0>(c61, b23, a67);
                    c61 = vfmaq_laneq_f32::<1>(c61, b23_rot, a67);
                    c70 = vfmaq_laneq_f32::<2>(c70, b01, a67);
                    c70 = vfmaq_laneq_f32::<3>(c70, b01_rot, a67);
                    c71 = vfmaq_laneq_f32::<2>(c71, b23, a67);
                    c71 = vfmaq_laneq_f32::<3>(c71, b23_rot, a67);
                };
            }

            c32_step!(k);
            c32_step!(k + 1);
            k += 2;
        }
        if k < kc {
            let ap = pa.add(k).cast::<f32>();
            let bp = pb.add(k).cast::<f32>();

            let b01 = vld1q_f32(bp);
            let b23 = vld1q_f32(bp.add(4));
            let b01_rot = vmulq_f32(vrev64q_f32(b01), sign);
            let b23_rot = vmulq_f32(vrev64q_f32(b23), sign);

            let a01 = vld1q_f32(ap);
            c00 = vfmaq_laneq_f32::<0>(c00, b01, a01);
            c00 = vfmaq_laneq_f32::<1>(c00, b01_rot, a01);
            c01 = vfmaq_laneq_f32::<0>(c01, b23, a01);
            c01 = vfmaq_laneq_f32::<1>(c01, b23_rot, a01);
            c10 = vfmaq_laneq_f32::<2>(c10, b01, a01);
            c10 = vfmaq_laneq_f32::<3>(c10, b01_rot, a01);
            c11 = vfmaq_laneq_f32::<2>(c11, b23, a01);
            c11 = vfmaq_laneq_f32::<3>(c11, b23_rot, a01);

            let a23 = vld1q_f32(ap.add(4));
            c20 = vfmaq_laneq_f32::<0>(c20, b01, a23);
            c20 = vfmaq_laneq_f32::<1>(c20, b01_rot, a23);
            c21 = vfmaq_laneq_f32::<0>(c21, b23, a23);
            c21 = vfmaq_laneq_f32::<1>(c21, b23_rot, a23);
            c30 = vfmaq_laneq_f32::<2>(c30, b01, a23);
            c30 = vfmaq_laneq_f32::<3>(c30, b01_rot, a23);
            c31 = vfmaq_laneq_f32::<2>(c31, b23, a23);
            c31 = vfmaq_laneq_f32::<3>(c31, b23_rot, a23);

            let a45 = vld1q_f32(ap.add(8));
            c40 = vfmaq_laneq_f32::<0>(c40, b01, a45);
            c40 = vfmaq_laneq_f32::<1>(c40, b01_rot, a45);
            c41 = vfmaq_laneq_f32::<0>(c41, b23, a45);
            c41 = vfmaq_laneq_f32::<1>(c41, b23_rot, a45);
            c50 = vfmaq_laneq_f32::<2>(c50, b01, a45);
            c50 = vfmaq_laneq_f32::<3>(c50, b01_rot, a45);
            c51 = vfmaq_laneq_f32::<2>(c51, b23, a45);
            c51 = vfmaq_laneq_f32::<3>(c51, b23_rot, a45);

            let a67 = vld1q_f32(ap.add(12));
            c60 = vfmaq_laneq_f32::<0>(c60, b01, a67);
            c60 = vfmaq_laneq_f32::<1>(c60, b01_rot, a67);
            c61 = vfmaq_laneq_f32::<0>(c61, b23, a67);
            c61 = vfmaq_laneq_f32::<1>(c61, b23_rot, a67);
            c70 = vfmaq_laneq_f32::<2>(c70, b01, a67);
            c70 = vfmaq_laneq_f32::<3>(c70, b01_rot, a67);
            c71 = vfmaq_laneq_f32::<2>(c71, b23, a67);
            c71 = vfmaq_laneq_f32::<3>(c71, b23_rot, a67);
        }

        let cp = c.cast::<f32>();
        vst1q_f32(cp.add(0), c00);
        vst1q_f32(cp.add(4), c01);
        vst1q_f32(cp.add(8), c10);
        vst1q_f32(cp.add(12), c11);
        vst1q_f32(cp.add(16), c20);
        vst1q_f32(cp.add(20), c21);
        vst1q_f32(cp.add(24), c30);
        vst1q_f32(cp.add(28), c31);
        vst1q_f32(cp.add(32), c40);
        vst1q_f32(cp.add(36), c41);
        vst1q_f32(cp.add(40), c50);
        vst1q_f32(cp.add(44), c51);
        vst1q_f32(cp.add(48), c60);
        vst1q_f32(cp.add(52), c61);
        vst1q_f32(cp.add(56), c70);
        vst1q_f32(cp.add(60), c71);
    }
}
