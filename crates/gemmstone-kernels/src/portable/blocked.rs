//! Cache-blocked portable GEMM dispatch (`NEON` on `aarch64`, `AVX2 + FMA` on `x86_64`,
//! and scalar fallback everywhere).

#[cfg(not(target_arch = "x86_64"))]
use super::BLOCK_MR;
#[cfg(all(target_arch = "aarch64", not(miri)))]
use super::neon_kernels::{
    neon_fmla_4x4_c64, neon_fmla_8x4_c32, neon_fmla_8x4_f64, neon_fmla_8x8_f32,
};
use super::pack::{PackWindow, pack_left_fast};
use super::{BLOCK_NR, MultiplyOps, pb_panel_offset, scatter};
use crate::{Accum, pack_numeric};
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use core::any::TypeId;
use core::mem::MaybeUninit;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use gemmstone_core::Complex;
use gemmstone_core::{KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack};

#[inline(always)]
pub(super) fn dispatch_blocked<
    A: Copy + 'static,
    B: Copy + 'static,
    S: KernelScalar,
    const KC: usize,
    const NC: usize,
>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    stack: &mut MemStack,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if !ops.force_scalar && crate::x86::has_avx2_fma() {
        let vec_ops = ops.with_force_scalar(false);

        if TypeId::of::<S>() == TypeId::of::<f64>() {
            blocked::<_, _, _, { crate::x86::AVX2_F64_MR }, { crate::x86::AVX2_F64_NR }, KC, NC>(
                left, right, output, vec_ops, stack,
            );
            return;
        }

        if TypeId::of::<S>() == TypeId::of::<f32>() {
            blocked::<_, _, _, { crate::x86::AVX2_F32_MR }, { crate::x86::AVX2_F32_NR }, KC, NC>(
                left, right, output, vec_ops, stack,
            );
            return;
        }

        if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
            blocked::<_, _, _, { crate::x86::AVX2_C64_MR }, { crate::x86::AVX2_C64_NR }, KC, NC>(
                left, right, output, vec_ops, stack,
            );
            return;
        }

        if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
            blocked::<_, _, _, { crate::x86::AVX2_C32_MR }, { crate::x86::AVX2_C32_NR }, KC, NC>(
                left, right, output, vec_ops, stack,
            );
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        blocked::<_, _, _, 4, BLOCK_NR, KC, NC>(
            left,
            right,
            output,
            ops.with_force_scalar(true),
            stack,
        );
    }

    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(not(miri))]
        if !ops.force_scalar {
            if TypeId::of::<S>() == TypeId::of::<f32>() {
                blocked::<_, _, _, 8, 8, KC, NC>(left, right, output, ops, stack);
                return;
            }

            if TypeId::of::<S>() == TypeId::of::<f64>() {
                blocked::<_, _, _, 8, 4, KC, NC>(left, right, output, ops, stack);
                return;
            }

            if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
                blocked::<_, _, _, 4, 4, KC, NC>(left, right, output, ops, stack);
                return;
            }

            if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
                blocked::<_, _, _, 8, 4, KC, NC>(left, right, output, ops, stack);
                return;
            }
        }

        blocked::<_, _, _, BLOCK_MR, BLOCK_NR, KC, NC>(left, right, output, ops, stack);
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        blocked::<_, _, _, BLOCK_MR, BLOCK_NR, KC, NC>(left, right, output, ops, stack);
    }
}

#[inline(never)]
fn blocked<
    A: Copy + 'static,
    B: Copy + 'static,
    S: KernelScalar,
    const MR: usize,
    const NR: usize,
    const KC: usize,
    const NC: usize,
>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    mut output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    stack: &mut MemStack,
) {
    const {
        assert!(MR > 0 && NR > 0 && KC > 0 && NC > 0 && NC.is_multiple_of(NR));
    }

    let unit_alpha = ops.alpha == S::ONE;
    let (pa_buf, stack) = stack.make_aligned_uninit::<[S; MR]>(KC, LANE_ALIGN);
    let (pb_buf, _) = stack.make_aligned_uninit::<S>(KC * NC, LANE_ALIGN);

    for jc in (0..right.ncols()).step_by(NC) {
        let nc = NC.min(right.ncols() - jc);

        for pc in (0..left.ncols()).step_by(KC) {
            let kc = KC.min(left.ncols() - pc);
            let add_output = ops.accum == Accum::Add || pc != 0;

            for j in (0..nc).step_by(NR) {
                let start = pb_panel_offset(j, kc);
                // SAFETY: NC is a multiple of NR; pb_buf has KC*NC elements aligned to 128 bytes.
                // The selected kc*NR slots form kc complete aligned disjoint panels.
                let panel = unsafe {
                    core::slice::from_raw_parts_mut(
                        pb_buf[start..start + kc * NR]
                            .as_mut_ptr()
                            .cast::<MaybeUninit<[S; NR]>>(),
                        kc,
                    )
                };

                if ops.force_scalar {
                    pack_numeric::left(
                        right.transpose(),
                        jc + j,
                        pc,
                        NR.min(nc - j),
                        kc,
                        panel,
                        ops.map_b,
                    );
                } else {
                    pack_left_fast(
                        right.transpose(),
                        PackWindow {
                            row: jc + j,
                            depth: pc,
                            rows: NR.min(nc - j),
                            inner: kc,
                        },
                        panel,
                        ops.map_b,
                        ops.conj_right,
                    );
                }
            }

            for ic in (0..left.nrows()).step_by(MR) {
                let mc = MR.min(left.nrows() - ic);
                let pa = if ops.force_scalar {
                    pack_numeric::left(left, ic, pc, mc, kc, pa_buf, ops.map_a)
                } else {
                    pack_left_fast(
                        left,
                        PackWindow {
                            row: ic,
                            depth: pc,
                            rows: mc,
                            inner: kc,
                        },
                        pa_buf,
                        ops.map_a,
                        ops.conj_left,
                    )
                };

                for j in (0..nc).step_by(NR) {
                    let nr = NR.min(nc - j);
                    let mut c = [[S::ZERO; NR]; MR];
                    let start = pb_panel_offset(j, kc);
                    // SAFETY: this depth block initialized every complete B micro-panel.
                    let pb = unsafe {
                        core::slice::from_raw_parts(
                            pb_buf.as_ptr().add(start).cast::<[S; NR]>(),
                            kc,
                        )
                    };

                    accumulate_microtile::<S, MR, NR>(pa, pb, &mut c, ops.force_scalar);

                    if !unit_alpha {
                        for row in &mut c[..mc] {
                            for val in &mut row[..nr] {
                                *val = KernelScalar::mul_fast(ops.alpha, *val);
                            }
                        }
                    }

                    scatter::tile(&mut output, ic, jc + j, &c, mc, nr, add_output);
                }
            }
        }
    }
}

#[inline(always)]
fn accumulate_microtile<S: KernelScalar, const MR: usize, const NR: usize>(
    pa: &[[S; MR]],
    pb: &[[S; NR]],
    c: &mut [[S; NR]; MR],
    force_scalar: bool,
) {
    let _ = force_scalar;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if !force_scalar {
        if MR == 8 && NR == 4 && TypeId::of::<S>() == TypeId::of::<f64>() {
            // SAFETY: compile-time `MR == 8`, `NR == 4`, and `TypeId` confirm exact `f64` layout;
            // `pa.len().min(pb.len())` bounds both panels.
            unsafe {
                neon_fmla_8x4_f64(
                    pa.as_ptr().cast::<[f64; 8]>(),
                    pb.as_ptr().cast::<[f64; 4]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f64; 4]; 8]>(),
                );
            }
            return;
        }

        if MR == 8 && NR == 8 && TypeId::of::<S>() == TypeId::of::<f32>() {
            // SAFETY: compile-time `MR == 8`, `NR == 8`, and `TypeId` confirm exact `f32` layout.
            unsafe {
                neon_fmla_8x8_f32(
                    pa.as_ptr().cast::<[f32; 8]>(),
                    pb.as_ptr().cast::<[f32; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f32; 8]; 8]>(),
                );
            }
            return;
        }

        if MR == 4 && NR == 4 && TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
            const {
                assert!(core::mem::size_of::<Complex<f64>>() == 16);
                assert!(core::mem::offset_of!(Complex<f64>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f64>, im) == 8);
            }
            // SAFETY: `Complex<f64>` is `#[repr(C)] { re: f64, im: f64 }`, and compile-time
            // `MR == 4`, `NR == 4`, and `TypeId` verify exact layout and panel bounds.
            unsafe {
                neon_fmla_4x4_c64(
                    pa.as_ptr().cast::<[f64; 8]>(),
                    pb.as_ptr().cast::<[f64; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f64; 8]; 4]>(),
                );
            }
            return;
        }

        if MR == 8 && NR == 4 && TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
            const {
                assert!(core::mem::size_of::<Complex<f32>>() == 8);
                assert!(core::mem::offset_of!(Complex<f32>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f32>, im) == 4);
            }
            // SAFETY: `Complex<f32>` is `#[repr(C)] { re: f32, im: f32 }`, and compile-time
            // `MR == 8`, `NR == 4`, and `TypeId` verify exact layout and panel bounds.
            unsafe {
                neon_fmla_8x4_c32(
                    pa.as_ptr().cast::<[f32; 16]>(),
                    pb.as_ptr().cast::<[f32; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f32; 8]; 8]>(),
                );
            }
            return;
        }
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if !force_scalar && crate::x86::has_avx2_fma() {
        if MR == crate::x86::AVX2_F64_MR
            && NR == crate::x86::AVX2_F64_NR
            && TypeId::of::<S>() == TypeId::of::<f64>()
        {
            // SAFETY: runtime `has_avx2_fma()` verified `avx2` + `fma` CPU support;
            // `MR == 6`, `NR == 8`, and `TypeId` confirm exact `f64` layout.
            unsafe {
                crate::x86::avx2_fma_6x8_f64(
                    pa.as_ptr().cast::<[f64; 6]>(),
                    pb.as_ptr().cast::<[f64; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f64; 8]; 6]>(),
                );
            }
            return;
        }

        if MR == crate::x86::AVX2_F32_MR
            && NR == crate::x86::AVX2_F32_NR
            && TypeId::of::<S>() == TypeId::of::<f32>()
        {
            // SAFETY: runtime `has_avx2_fma()` verified `avx2` + `fma` CPU support;
            // `MR == 8`, `NR == 8`, and `TypeId` confirm exact `f32` layout.
            unsafe {
                crate::x86::avx2_fma_8x8_f32(
                    pa.as_ptr().cast::<[f32; 8]>(),
                    pb.as_ptr().cast::<[f32; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f32; 8]; 8]>(),
                );
            }
            return;
        }

        if MR == crate::x86::AVX2_C64_MR
            && NR == crate::x86::AVX2_C64_NR
            && TypeId::of::<S>() == TypeId::of::<Complex<f64>>()
        {
            const {
                assert!(size_of::<Complex<f64>>() == 16);
                assert!(core::mem::offset_of!(Complex<f64>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f64>, im) == 8);
            }
            // SAFETY: runtime `has_avx2_fma()` verified `avx2` + `fma`; `Complex<f64>` is `repr(C)`.
            unsafe {
                crate::x86::avx2_fma_4x4_c64(
                    pa.as_ptr().cast::<[f64; 8]>(),
                    pb.as_ptr().cast::<[f64; 8]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f64; 8]; 4]>(),
                );
            }
            return;
        }

        if MR == crate::x86::AVX2_C32_MR
            && NR == crate::x86::AVX2_C32_NR
            && TypeId::of::<S>() == TypeId::of::<Complex<f32>>()
        {
            const {
                assert!(size_of::<Complex<f32>>() == 8);
                assert!(core::mem::offset_of!(Complex<f32>, re) == 0);
                assert!(core::mem::offset_of!(Complex<f32>, im) == 4);
            }
            // SAFETY: runtime `has_avx2_fma()` verified `avx2` + `fma`; `Complex<f32>` is `repr(C)`.
            unsafe {
                crate::x86::avx2_fma_4x8_c32(
                    pa.as_ptr().cast::<[f32; 8]>(),
                    pb.as_ptr().cast::<[f32; 16]>(),
                    pa.len().min(pb.len()),
                    (c as *mut [[S; NR]; MR]).cast::<[[f32; 16]; 4]>(),
                );
            }
            return;
        }
    }

    for (a_row, b_row) in pa.iter().zip(pb) {
        for r in 0..MR {
            for col in 0..NR {
                c[r][col] = gemmstone_core::Arithmetic::mul_add(a_row[r], b_row[col], c[r][col]);
            }
        }
    }
}
