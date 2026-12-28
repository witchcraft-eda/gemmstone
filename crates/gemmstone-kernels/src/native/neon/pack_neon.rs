//! Bit-preserving scalar panel packing. Every memory read selects a logical
//! input cell; vector loads are used only along a unit stride.
use core::arch::aarch64::*;

#[inline(always)]
unsafe fn load4<const UNIT: bool>(p: *const f32, stride: usize) -> float32x4_t {
    // SAFETY: the caller supplies four selected logical input columns.
    unsafe {
        if UNIT {
            vld1q_f32(p)
        } else {
            let v = vld1q_lane_f32::<0>(p, vdupq_n_f32(0.0));
            let v = vld1q_lane_f32::<1>(p.add(stride), v);
            let v = vld1q_lane_f32::<2>(p.add(2 * stride), v);
            vld1q_lane_f32::<3>(p.add(3 * stride), v)
        }
    }
}

#[inline(always)]
unsafe fn load2<const UNIT: bool>(p: *const f64, stride: usize) -> float64x2_t {
    // SAFETY: the caller supplies two selected logical input columns.
    unsafe {
        if UNIT {
            vld1q_f64(p)
        } else {
            let v = vld1q_lane_f64::<0>(p, vdupq_n_f64(0.0));
            vld1q_lane_f64::<1>(p.add(stride), v)
        }
    }
}

#[inline]
unsafe fn transpose32<const MR: usize, const UNIT: bool>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    // SAFETY: pack_f32's contract bounds all selected rows and depth values.
    // Each four-column load is wholly within inner; tail columns use scalar reads.
    unsafe {
        for rb in (0..MR).step_by(4) {
            let a = source.add(rb.min(rows - 1) * rs);
            let b = source.add((rb + 1).min(rows - 1) * rs);
            let c = source.add((rb + 2).min(rows - 1) * rs);
            let d = source.add((rb + 3).min(rows - 1) * rs);
            let mut k = 0;
            while inner - k >= 4 {
                let av = load4::<UNIT>(a.add(k * cs), cs);
                let bv = load4::<UNIT>(b.add(k * cs), cs);
                let cv = load4::<UNIT>(c.add(k * cs), cs);
                let dv = load4::<UNIT>(d.add(k * cs), cs);
                let ab0 = vreinterpretq_f64_f32(vtrn1q_f32(av, bv));
                let ab1 = vreinterpretq_f64_f32(vtrn2q_f32(av, bv));
                let cd0 = vreinterpretq_f64_f32(vtrn1q_f32(cv, dv));
                let cd1 = vreinterpretq_f64_f32(vtrn2q_f32(cv, dv));
                vst1q_f32(
                    out.add(k * MR + rb),
                    vreinterpretq_f32_f64(vzip1q_f64(ab0, cd0)),
                );
                vst1q_f32(
                    out.add((k + 1) * MR + rb),
                    vreinterpretq_f32_f64(vzip1q_f64(ab1, cd1)),
                );
                vst1q_f32(
                    out.add((k + 2) * MR + rb),
                    vreinterpretq_f32_f64(vzip2q_f64(ab0, cd0)),
                );
                vst1q_f32(
                    out.add((k + 3) * MR + rb),
                    vreinterpretq_f32_f64(vzip2q_f64(ab1, cd1)),
                );
                k += 4;
            }
            while k < inner {
                let dst = out.add(k * MR + rb);
                dst.write(a.add(k * cs).read());
                dst.add(1).write(b.add(k * cs).read());
                dst.add(2).write(c.add(k * cs).read());
                dst.add(3).write(d.add(k * cs).read());
                k += 1;
            }
        }
    }
}

#[inline]
unsafe fn transpose64<const MR: usize, const UNIT: bool>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    // SAFETY: pack_f64's contract bounds all selected rows and depth values.
    unsafe {
        for rb in (0..MR).step_by(4) {
            let a = source.add(rb.min(rows - 1) * rs);
            let b = source.add((rb + 1).min(rows - 1) * rs);
            let c = source.add((rb + 2).min(rows - 1) * rs);
            let d = source.add((rb + 3).min(rows - 1) * rs);
            let mut k = 0;
            while inner - k >= 2 {
                let av = load2::<UNIT>(a.add(k * cs), cs);
                let bv = load2::<UNIT>(b.add(k * cs), cs);
                let cv = load2::<UNIT>(c.add(k * cs), cs);
                let dv = load2::<UNIT>(d.add(k * cs), cs);
                vst1q_f64(out.add(k * MR + rb), vzip1q_f64(av, bv));
                vst1q_f64(out.add(k * MR + rb + 2), vzip1q_f64(cv, dv));
                vst1q_f64(out.add((k + 1) * MR + rb), vzip2q_f64(av, bv));
                vst1q_f64(out.add((k + 1) * MR + rb + 2), vzip2q_f64(cv, dv));
                k += 2;
            }
            if k < inner {
                let dst = out.add(k * MR + rb);
                dst.write(a.add(k * cs).read());
                dst.add(1).write(b.add(k * cs).read());
                dst.add(2).write(c.add(k * cs).read());
                dst.add(3).write(d.add(k * cs).read());
            }
        }
    }
}

/// Initialize inner K-major rows of MR lanes, replicating missing logical rows.
///
/// # Safety
/// NEON is available, MR is a positive multiple of four, 0<rows<=MR, and every
/// source[r*rs+k*cs] for r<rows,k<inner is readable. Arithmetic fits usize and
/// these pointers' allocations. The disjoint destination holds inner*MR scalars.
pub(super) unsafe fn pack_f32<const MR: usize>(
    source: *const f32,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f32,
) {
    if inner == 0 {
        return;
    }
    // SAFETY: all loads/stores below are covered by the function's contract.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0;
                while rows - r >= 4 {
                    vst1q_f32(dst.add(r), vld1q_f32(src.add(r)));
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
        } else if cs == 1 {
            transpose32::<MR, true>(source, rs, cs, rows, inner, out);
        } else {
            transpose32::<MR, false>(source, rs, cs, rows, inner, out);
        }
    }
}

/// Same initialized-panel contract as pack_f32, with f64 scalars.
///
/// # Safety
/// See pack_f32; source/destination here contain f64 values.
pub(super) unsafe fn pack_f64<const MR: usize>(
    source: *const f64,
    rs: usize,
    cs: usize,
    rows: usize,
    inner: usize,
    out: *mut f64,
) {
    if inner == 0 {
        return;
    }
    // SAFETY: all loads/stores below are covered by the function's contract.
    unsafe {
        if rs == 1 {
            for k in 0..inner {
                let src = source.add(k * cs);
                let dst = out.add(k * MR);
                let mut r = 0;
                while rows - r >= 2 {
                    vst1q_f64(dst.add(r), vld1q_f64(src.add(r)));
                    r += 2;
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
        } else if cs == 1 {
            transpose64::<MR, true>(source, rs, cs, rows, inner, out);
        } else {
            transpose64::<MR, false>(source, rs, cs, rows, inner, out);
        }
    }
}

/// Scale a contiguous packed panel buffer in place by `alpha` using NEON (`vnegq` for `-1.0`).
///
/// # Safety
/// `ptr` must point to `len` initialized writable `f32` elements where `len` is a multiple of 4.
#[cfg(any(test, all(target_os = "macos", feature = "std")))]
#[inline]
pub unsafe fn scale_f32(ptr: *mut f32, len: usize, alpha: f32) {
    debug_assert!(len.is_multiple_of(4));
    // SAFETY: caller guarantees `len` writable `f32` elements in multiples of 4.
    unsafe {
        let mut i = 0usize;
        if alpha == -1.0 {
            while i + 4 <= len {
                let p = ptr.add(i);
                vst1q_f32(p, vnegq_f32(vld1q_f32(p)));
                i += 4;
            }
        } else {
            while i + 4 <= len {
                let p = ptr.add(i);
                vst1q_f32(p, vmulq_n_f32(vld1q_f32(p), alpha));
                i += 4;
            }
        }
    }
}

/// Scale a contiguous packed panel buffer in place by `alpha` using NEON (`vnegq` for `-1.0`).
///
/// # Safety
/// `ptr` must point to `len` initialized writable `f64` elements where `len` is a multiple of 4.
#[cfg(any(test, all(target_os = "macos", feature = "std")))]
#[inline]
pub unsafe fn scale_f64(ptr: *mut f64, len: usize, alpha: f64) {
    debug_assert!(len.is_multiple_of(4));
    // SAFETY: caller guarantees `len` writable `f64` elements in multiples of 4.
    unsafe {
        let mut i = 0usize;
        if alpha == -1.0 {
            while i + 2 <= len {
                let p = ptr.add(i);
                vst1q_f64(p, vnegq_f64(vld1q_f64(p)));
                i += 2;
            }
        } else {
            while i + 2 <= len {
                let p = ptr.add(i);
                vst1q_f64(p, vmulq_n_f64(vld1q_f64(p), alpha));
                i += 2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    macro_rules! check {
        ($name:ident,$ty:ty,$bits:ty,$seed:expr,$pack:ident,$mr:literal) => {
            #[test]
            fn $name() {
                use core::mem::MaybeUninit;
                use gemmstone_core::MatrixView;
                let data: Vec<$ty> = (0..20000)
                    .map(|i| <$ty>::from_bits((i as $bits).wrapping_mul($seed)))
                    .collect();
                for source in [
                    MatrixView::from_strided(&data[7..], 40, 13, 13, 1).unwrap(),
                    MatrixView::from_strided(&data[7..], 40, 13, 1, 40).unwrap(),
                    MatrixView::from_strided(&data[7..], 40, 13, 94, 3).unwrap(),
                    MatrixView::from_strided(&data[7..], 40, 13, 0, 3).unwrap(),
                    MatrixView::from_strided(&data[7..], 40, 13, 94, 0).unwrap(),
                ] {
                    for rows in [1, 3, $mr - 1, $mr] {
                        for inner in [0, 1, 2, 4, 9] {
                            let mut scratch = [MaybeUninit::<[$ty; $mr]>::uninit(); 11];
                            let (rs, cs) = source.strides();
                            let rs = rs as usize;
                            let cs = cs as usize;
                            // SAFETY: the checked view contains this selected
                            // rectangle; scratch is disjoint and large enough.
                            unsafe {
                                super::$pack::<$mr>(
                                    source.as_ptr().add(2 * rs + 3 * cs),
                                    rs,
                                    cs,
                                    rows,
                                    inner,
                                    scratch.as_mut_ptr().cast(),
                                );
                            }
                            for k in 0..inner {
                                // SAFETY: the kernel initialized this entire row.
                                let actual = unsafe { scratch[k].assume_init_ref() };
                                for r in 0..$mr {
                                    assert_eq!(
                                        actual[r].to_bits(),
                                        source[(2 + r.min(rows - 1), 3 + k)].to_bits()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    check!(f32_panels, f32, u32, 0x9e37_79b9, pack_f32, 32);
    check!(f64_panels, f64, u64, 0x9e37_79b9_7f4a_7c15, pack_f64, 32);
    check!(
        f64_rhs_panels,
        f64,
        u64,
        0x9e37_79b9_7f4a_7c15,
        pack_f64,
        16
    );
}
