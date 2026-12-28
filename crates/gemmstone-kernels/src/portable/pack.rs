//! SIMD-accelerated micro-panel packing with generic fallback for portable GEMM.

use crate::pack_numeric;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use core::any::TypeId;
use core::mem::MaybeUninit;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use gemmstone_core::Complex;
use gemmstone_core::{KernelScalar, MatrixView};

/// Logical source rectangle `(row..row+rows, depth..depth+inner)` to pack into a micro-panel.
#[derive(Clone, Copy)]
pub(super) struct PackWindow {
    pub row: usize,
    pub depth: usize,
    pub rows: usize,
    pub inner: usize,
}

/// Pack a micro-panel using SIMD (`AVX-512F` / `AVX2` on `x86_64`, `NEON` on `aarch64`)
/// whenever source and target types match with non-negative unit row or column stride,
/// falling back to generic `pack_numeric::left` for mixed precisions or general strides.
#[inline(always)]
pub(super) fn pack_left_fast<'a, Q: Copy + 'static, S: KernelScalar, const MR: usize>(
    source: MatrixView<'_, Q>,
    window: PackWindow,
    scratch: &'a mut [MaybeUninit<[S; MR]>],
    map: impl Fn(Q) -> S + Copy,
    conj: bool,
) -> &'a mut [[S; MR]] {
    let _ = conj;
    let PackWindow {
        row,
        depth,
        rows,
        inner,
    } = window;

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if rows > 0
        && rows <= MR
        && inner > 0
        && source.layout().is_non_negative_strides()
        && TypeId::of::<Q>() == TypeId::of::<S>()
    {
        let (rs, cs) = source.strides();
        let (rs, cs) = (rs as usize, cs as usize);

        if rs == 1 || cs == 1 {
            let scratch = &mut scratch[..inner];

            if crate::x86::has_avx512f() {
                if TypeId::of::<S>() == TypeId::of::<f64>() {
                    // SAFETY: `has_avx512f()` checked, `Q == S == f64`, non-negative unit stride,
                    // view bounds validate every logical cell, and `scratch` is disjoint.
                    unsafe {
                        crate::x86::pack_f64_avx512::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f64>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            scratch.as_mut_ptr().cast::<f64>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }

                if TypeId::of::<S>() == TypeId::of::<f32>() {
                    // SAFETY: `has_avx512f()` checked, `Q == S == f32`, non-negative unit stride.
                    unsafe {
                        crate::x86::pack_f32_avx512::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f32>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            scratch.as_mut_ptr().cast::<f32>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }

                if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
                    const {
                        assert!(size_of::<Complex<f64>>() == 16);
                        assert!(core::mem::offset_of!(Complex<f64>, re) == 0);
                        assert!(core::mem::offset_of!(Complex<f64>, im) == 8);
                    }
                    // SAFETY: `has_avx512f()` checked, `Q == S == Complex<f64>` is `repr(C) [f64; 2]`.
                    unsafe {
                        crate::x86::pack_c64_avx512::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f64>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            conj,
                            scratch.as_mut_ptr().cast::<f64>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }

                if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
                    const {
                        assert!(size_of::<Complex<f32>>() == 8);
                        assert!(core::mem::offset_of!(Complex<f32>, re) == 0);
                        assert!(core::mem::offset_of!(Complex<f32>, im) == 4);
                    }
                    // SAFETY: `has_avx512f()` checked, `Q == S == Complex<f32>` is `repr(C) [f32; 2]`.
                    unsafe {
                        crate::x86::pack_c32_avx512::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f32>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            conj,
                            scratch.as_mut_ptr().cast::<f32>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }
            } else if crate::x86::has_avx2_fma() {
                if TypeId::of::<S>() == TypeId::of::<f64>() {
                    // SAFETY: `has_avx2_fma()` checked, `Q == S == f64`, non-negative unit stride.
                    unsafe {
                        crate::x86::pack_f64_avx2::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f64>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            scratch.as_mut_ptr().cast::<f64>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }

                if TypeId::of::<S>() == TypeId::of::<f32>() {
                    // SAFETY: `has_avx2_fma()` checked, `Q == S == f32`, non-negative unit stride.
                    unsafe {
                        crate::x86::pack_f32_avx2::<MR>(
                            source.as_ptr().add(row * rs + depth * cs).cast::<f32>(),
                            rs,
                            cs,
                            rows,
                            inner,
                            scratch.as_mut_ptr().cast::<f32>(),
                        );
                        return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if MR.is_multiple_of(4)
        && rows > 0
        && rows <= MR
        && inner > 0
        && source.layout().is_non_negative_strides()
        && TypeId::of::<Q>() == TypeId::of::<S>()
    {
        if TypeId::of::<S>() == TypeId::of::<f64>() {
            let (rs, cs) = source.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let scratch = &mut scratch[..inner];
            // SAFETY: `TypeId` guarantees `Q == S == f64`; non-negative strides and view bounds
            // validate every logical source cell; `scratch` is disjoint and holds `inner * MR`.
            unsafe {
                crate::native::neon::pack_f64::<MR>(
                    source.as_ptr().add(row * rs + depth * cs).cast::<f64>(),
                    rs,
                    cs,
                    rows,
                    inner,
                    scratch.as_mut_ptr().cast::<f64>(),
                );
                return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
            }
        }

        if TypeId::of::<S>() == TypeId::of::<f32>() {
            let (rs, cs) = source.strides();
            let (rs, cs) = (rs as usize, cs as usize);
            let scratch = &mut scratch[..inner];
            // SAFETY: `TypeId` guarantees `Q == S == f32`; non-negative strides and view bounds
            // validate every logical source cell; `scratch` is disjoint and holds `inner * MR`.
            unsafe {
                crate::native::neon::pack_f32::<MR>(
                    source.as_ptr().add(row * rs + depth * cs).cast::<f32>(),
                    rs,
                    cs,
                    rows,
                    inner,
                    scratch.as_mut_ptr().cast::<f32>(),
                );
                return core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast(), inner);
            }
        }
    }

    pack_numeric::left(source, row, depth, rows, inner, scratch, map)
}
