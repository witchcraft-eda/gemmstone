//! On-the-fly `(re, im)` de-interleaving and re-interleaving packers for complex GEMM.
//!
//! Uses AArch64 NEON `vld2q` / `vst2q` vector instructions along unit-stride forward rows
//! (guarded by `layout.is_non_negative_strides()` and `cs == 1`) with a portable signed-stride
//! fallback for arbitrary/negative strides and non-aarch64/Miri targets.
use crate::Accum;
use core::mem::MaybeUninit;
use gemmstone_core::{Complex, KernelReal, KernelScalar, MatrixView, MatrixViewMut};

/// De-interleave `src[row..row+rows, col..col+cols]` into uninitialized contiguous row-major
/// `re` and `im` slices, optionally conjugating (`im = -v.im`), and return the initialized prefixes.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn deinterleave<'a, R: KernelReal>(
    src: MatrixView<'_, Complex<R>>,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
    conj: bool,
    re: &'a mut [MaybeUninit<R>],
    im: &'a mut [MaybeUninit<R>],
) -> (&'a [R], &'a [R]) {
    let len = rows * cols;
    debug_assert!(re.len() >= len && im.len() >= len);
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        if src.layout().is_non_negative_strides() && src.strides().1 == 1 {
            let rs = src.strides().0 as usize;
            if core::any::TypeId::of::<R>() == core::any::TypeId::of::<f32>() {
                // SAFETY: TypeId proves `R == f32`, `cs == 1`, non-negative strides, checked bounds.
                unsafe {
                    deinterleave_neon_f32(
                        src.as_ptr().add(row * rs + col).cast::<f32>(),
                        rs,
                        rows,
                        cols,
                        conj,
                        re.as_mut_ptr().cast::<f32>(),
                        im.as_mut_ptr().cast::<f32>(),
                    );
                    return (
                        core::slice::from_raw_parts(re.as_ptr().cast::<R>(), len),
                        core::slice::from_raw_parts(im.as_ptr().cast::<R>(), len),
                    );
                }
            }
            if core::any::TypeId::of::<R>() == core::any::TypeId::of::<f64>() {
                // SAFETY: TypeId proves `R == f64`, `cs == 1`, non-negative strides, checked bounds.
                unsafe {
                    deinterleave_neon_f64(
                        src.as_ptr().add(row * rs + col).cast::<f64>(),
                        rs,
                        rows,
                        cols,
                        conj,
                        re.as_mut_ptr().cast::<f64>(),
                        im.as_mut_ptr().cast::<f64>(),
                    );
                    return (
                        core::slice::from_raw_parts(re.as_ptr().cast::<R>(), len),
                        core::slice::from_raw_parts(im.as_ptr().cast::<R>(), len),
                    );
                }
            }
        }
    }

    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            let v = src[(row + r, col + c)];
            re[base + c].write(v.re);
            im[base + c].write(if conj { -v.im } else { v.im });
        }
    }
    // SAFETY: loop above wrote every index in `0..len`.
    unsafe {
        (
            core::slice::from_raw_parts(re.as_ptr().cast::<R>(), len),
            core::slice::from_raw_parts(im.as_ptr().cast::<R>(), len),
        )
    }
}

/// Re-interleave planar `(re, im)` (`rows × cols`) with complex `alpha` and `Accum::{Replace, Add}`
/// into `dst[row..row+rows, col..col+cols]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn reinterleave<R: KernelReal>(
    re: &[R],
    im: &[R],
    mut dst: MatrixViewMut<'_, Complex<R>>,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
    accum: Accum,
    alpha: Complex<R>,
) where
    Complex<R>: KernelScalar,
{
    debug_assert!(re.len() >= rows * cols && im.len() >= rows * cols);
    let pos_unit_alpha = alpha == Complex::<R>::ONE;
    let neg_unit_alpha = alpha == -Complex::<R>::ONE;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        if (pos_unit_alpha || neg_unit_alpha)
            && dst.layout().is_non_negative_strides()
            && dst.strides().1 == 1
        {
            let rs = dst.strides().0 as usize;
            let add = accum == Accum::Add;
            let neg = neg_unit_alpha;
            if core::any::TypeId::of::<R>() == core::any::TypeId::of::<f32>() {
                // SAFETY: TypeId proves `R == f32`, `cs == 1`, non-negative strides, checked bounds.
                unsafe {
                    reinterleave_neon_f32(
                        re.as_ptr().cast::<f32>(),
                        im.as_ptr().cast::<f32>(),
                        dst.as_mut_ptr().add(row * rs + col).cast::<f32>(),
                        rs,
                        rows,
                        cols,
                        add,
                        neg,
                    );
                }
                return;
            }
            if core::any::TypeId::of::<R>() == core::any::TypeId::of::<f64>() {
                // SAFETY: TypeId proves `R == f64`, `cs == 1`, non-negative strides, checked bounds.
                unsafe {
                    reinterleave_neon_f64(
                        re.as_ptr().cast::<f64>(),
                        im.as_ptr().cast::<f64>(),
                        dst.as_mut_ptr().add(row * rs + col).cast::<f64>(),
                        rs,
                        rows,
                        cols,
                        add,
                        neg,
                    );
                }
                return;
            }
        }
    }

    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            let prod = Complex::from_cartesian(re[base + c], im[base + c]);
            let val = if pos_unit_alpha {
                prod
            } else if neg_unit_alpha {
                -prod
            } else {
                KernelScalar::mul_fast(alpha, prod)
            };
            if accum == Accum::Add {
                dst[(row + r, col + c)] += val;
            } else {
                dst[(row + r, col + c)] = val;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn deinterleave_neon_f32(
    src: *const f32,
    rs_complex: usize,
    rows: usize,
    cols: usize,
    conj: bool,
    re: *mut f32,
    im: *mut f32,
) {
    use core::arch::aarch64::{vld2q_f32, vnegq_f32, vst1q_f32};
    let rs_f32 = rs_complex * 2;
    for r in 0..rows {
        // SAFETY: caller guarantees `rows` rows of `cols` contiguous Complex<f32> (2*cols f32s).
        unsafe {
            let row_src = src.add(r * rs_f32);
            let row_re = re.add(r * cols);
            let row_im = im.add(r * cols);
            let mut c = 0usize;
            while c + 4 <= cols {
                let pair = vld2q_f32(row_src.add(c * 2));
                vst1q_f32(row_re.add(c), pair.0);
                vst1q_f32(row_im.add(c), if conj { vnegq_f32(pair.1) } else { pair.1 });
                c += 4;
            }
            while c < cols {
                row_re.add(c).write(row_src.add(c * 2).read());
                let iv = row_src.add(c * 2 + 1).read();
                row_im.add(c).write(if conj { -iv } else { iv });
                c += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn deinterleave_neon_f64(
    src: *const f64,
    rs_complex: usize,
    rows: usize,
    cols: usize,
    conj: bool,
    re: *mut f64,
    im: *mut f64,
) {
    use core::arch::aarch64::{vld2q_f64, vnegq_f64, vst1q_f64};
    let rs_f64 = rs_complex * 2;
    for r in 0..rows {
        // SAFETY: caller guarantees `rows` rows of `cols` contiguous Complex<f64> (2*cols f64s).
        unsafe {
            let row_src = src.add(r * rs_f64);
            let row_re = re.add(r * cols);
            let row_im = im.add(r * cols);
            let mut c = 0usize;
            while c + 2 <= cols {
                let pair = vld2q_f64(row_src.add(c * 2));
                vst1q_f64(row_re.add(c), pair.0);
                vst1q_f64(row_im.add(c), if conj { vnegq_f64(pair.1) } else { pair.1 });
                c += 2;
            }
            while c < cols {
                row_re.add(c).write(row_src.add(c * 2).read());
                let iv = row_src.add(c * 2 + 1).read();
                row_im.add(c).write(if conj { -iv } else { iv });
                c += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
unsafe fn reinterleave_neon_f32(
    re: *const f32,
    im: *const f32,
    dst: *mut f32,
    rs_complex: usize,
    rows: usize,
    cols: usize,
    add: bool,
    neg: bool,
) {
    use core::arch::aarch64::{
        float32x4x2_t, vaddq_f32, vld1q_f32, vld2q_f32, vnegq_f32, vst2q_f32, vsubq_f32,
    };
    let rs_f32 = rs_complex * 2;
    for r in 0..rows {
        // SAFETY: caller guarantees writable contiguous rows of Complex<f32>.
        unsafe {
            let row_re = re.add(r * cols);
            let row_im = im.add(r * cols);
            let row_dst = dst.add(r * rs_f32);
            let mut c = 0usize;
            while c + 4 <= cols {
                let vr = vld1q_f32(row_re.add(c));
                let vi = vld1q_f32(row_im.add(c));
                let out = match (add, neg) {
                    (true, false) => {
                        let cur = vld2q_f32(row_dst.add(c * 2));
                        float32x4x2_t(vaddq_f32(cur.0, vr), vaddq_f32(cur.1, vi))
                    }
                    (true, true) => {
                        let cur = vld2q_f32(row_dst.add(c * 2));
                        float32x4x2_t(vsubq_f32(cur.0, vr), vsubq_f32(cur.1, vi))
                    }
                    (false, false) => float32x4x2_t(vr, vi),
                    (false, true) => float32x4x2_t(vnegq_f32(vr), vnegq_f32(vi)),
                };
                vst2q_f32(row_dst.add(c * 2), out);
                c += 4;
            }
            while c < cols {
                let pr = row_dst.add(c * 2);
                let pi = row_dst.add(c * 2 + 1);
                let rv = row_re.add(c).read();
                let iv = row_im.add(c).read();
                match (add, neg) {
                    (true, false) => {
                        pr.write(pr.read() + rv);
                        pi.write(pi.read() + iv);
                    }
                    (true, true) => {
                        pr.write(pr.read() - rv);
                        pi.write(pi.read() - iv);
                    }
                    (false, false) => {
                        pr.write(rv);
                        pi.write(iv);
                    }
                    (false, true) => {
                        pr.write(-rv);
                        pi.write(-iv);
                    }
                }
                c += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[allow(clippy::too_many_arguments)]
unsafe fn reinterleave_neon_f64(
    re: *const f64,
    im: *const f64,
    dst: *mut f64,
    rs_complex: usize,
    rows: usize,
    cols: usize,
    add: bool,
    neg: bool,
) {
    use core::arch::aarch64::{
        float64x2x2_t, vaddq_f64, vld1q_f64, vld2q_f64, vnegq_f64, vst2q_f64, vsubq_f64,
    };
    let rs_f64 = rs_complex * 2;
    for r in 0..rows {
        // SAFETY: caller guarantees writable contiguous rows of Complex<f64>.
        unsafe {
            let row_re = re.add(r * cols);
            let row_im = im.add(r * cols);
            let row_dst = dst.add(r * rs_f64);
            let mut c = 0usize;
            while c + 2 <= cols {
                let vr = vld1q_f64(row_re.add(c));
                let vi = vld1q_f64(row_im.add(c));
                let out = match (add, neg) {
                    (true, false) => {
                        let cur = vld2q_f64(row_dst.add(c * 2));
                        float64x2x2_t(vaddq_f64(cur.0, vr), vaddq_f64(cur.1, vi))
                    }
                    (true, true) => {
                        let cur = vld2q_f64(row_dst.add(c * 2));
                        float64x2x2_t(vsubq_f64(cur.0, vr), vsubq_f64(cur.1, vi))
                    }
                    (false, false) => float64x2x2_t(vr, vi),
                    (false, true) => float64x2x2_t(vnegq_f64(vr), vnegq_f64(vi)),
                };
                vst2q_f64(row_dst.add(c * 2), out);
                c += 2;
            }
            while c < cols {
                let pr = row_dst.add(c * 2);
                let pi = row_dst.add(c * 2 + 1);
                let rv = row_re.add(c).read();
                let iv = row_im.add(c).read();
                match (add, neg) {
                    (true, false) => {
                        pr.write(pr.read() + rv);
                        pi.write(pi.read() + iv);
                    }
                    (true, true) => {
                        pr.write(pr.read() - rv);
                        pi.write(pi.read() - iv);
                    }
                    (false, false) => {
                        pr.write(rv);
                        pi.write(iv);
                    }
                    (false, true) => {
                        pr.write(-rv);
                        pi.write(-iv);
                    }
                }
                c += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_and_portable_deinterleave_reinterleave_cover_tails_and_padding() {
        macro_rules! check {
            ($real:ty) => {
                for rows in [1usize, 2, 5] {
                    for cols in [1usize, 2, 3, 4, 5, 7, 9] {
                        let ld = cols + 3;
                        let mut src = vec![
                            Complex::from_cartesian(-999.0 as $real, 999.0 as $real);
                            (rows + 2) * ld
                        ];
                        for r in 0..rows {
                            for c in 0..cols {
                                src[(r + 1) * ld + (c + 1)] = Complex::from_cartesian(
                                    (r * 13 + c + 1) as $real * 0.25,
                                    -((r * 7 + c * 3 + 2) as $real) * 0.125,
                                );
                            }
                        }
                        let src_view =
                            MatrixView::from_strided(&src, rows + 2, ld, ld as isize, 1).unwrap();
                        let mut re = vec![MaybeUninit::<$real>::uninit(); rows * cols];
                        let mut im = vec![MaybeUninit::<$real>::uninit(); rows * cols];
                        for conj in [false, true] {
                            let (re_init, im_init) =
                                deinterleave(src_view, 1, 1, rows, cols, conj, &mut re, &mut im);
                            for r in 0..rows {
                                for c in 0..cols {
                                    let expected = src[(r + 1) * ld + (c + 1)];
                                    assert_eq!(re_init[r * cols + c], expected.re);
                                    let exp_im = if conj { -expected.im } else { expected.im };
                                    assert_eq!(im_init[r * cols + c], exp_im);
                                }
                            }
                        }
                        let (re_init, im_init) =
                            deinterleave(src_view, 1, 1, rows, cols, false, &mut re, &mut im);

                        // Re-interleave into padded buffer with canaries around logical cells.
                        for sign in [1.0 as $real, -1.0 as $real] {
                            for accum in [Accum::Replace, Accum::Add] {
                                let sentinel =
                                    Complex::from_cartesian(-77.0 as $real, 77.0 as $real);
                                let base_val = Complex::from_cartesian(2.0 as $real, -3.0 as $real);
                                let mut dst = vec![sentinel; (rows + 2) * ld];
                                for r in 0..rows {
                                    for c in 0..cols {
                                        dst[(r + 1) * ld + (c + 1)] = base_val;
                                    }
                                }
                                let dst_view = MatrixViewMut::from_strided(
                                    &mut dst,
                                    rows + 2,
                                    ld,
                                    ld as isize,
                                    1,
                                )
                                .unwrap();
                                reinterleave(
                                    re_init,
                                    im_init,
                                    dst_view,
                                    1,
                                    1,
                                    rows,
                                    cols,
                                    accum,
                                    Complex::from_cartesian(sign, 0.0 as $real),
                                );
                                for r in 0..(rows + 2) {
                                    for c in 0..ld {
                                        let actual = dst[r * ld + c];
                                        if r >= 1 && r <= rows && c >= 1 && c <= cols {
                                            let src_v = src[r * ld + c];
                                            let scaled = if sign < 0.0 { -src_v } else { src_v };
                                            let exp = if accum == Accum::Add {
                                                base_val + scaled
                                            } else {
                                                scaled
                                            };
                                            assert_eq!(actual, exp);
                                        } else {
                                            assert_eq!(actual, sentinel);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
        }
        check!(f32);
        check!(f64);
    }
}
