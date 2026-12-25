//! Portable Rust fallback supporting `f32`, `f64`, `Complex<f32>`, `Complex<f64>`,
//! mixed `f32`/`f64` inputs, `Accum::{Replace, Add}`, general `alpha`, and signed strides.
//! On `aarch64` (macOS and Linux), executes register-blocked per-core NEON `fmla` microkernels
//! (`8x4` `f64`, `8x8` `f32`, `4x4` `Complex<f64>`, `8x4` `Complex<f32>`) with NEON panel packing.
//! On `x86_64`, executes runtime-detected `AVX-512F` (`8x16` `f64`, `16x16` `f32`, `8x8` `c64`,
//! `8x16` `c32`) and `AVX2 + FMA` (`6x8` `f64`, `8x8` `f32`, `4x4` `c64`, `4x8` `c32`) microkernels.
//! All panel buffers are carved from caller-supplied `&mut MemStack`.
use crate::{Accum, pack_numeric};
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use core::any::TypeId;
use core::mem::MaybeUninit;
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
use gemmstone_core::Complex;
use gemmstone_core::{KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq};

pub(crate) mod scatter;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const BLOCK_MR: usize = 8;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const BLOCK_MR: usize = 4;

const BLOCK_NR: usize = 4;
const BLOCK_KC: usize = 128;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const BLOCK_NC: usize = 128;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const BLOCK_NC: usize = 64;

#[inline]
pub(crate) fn scratch_req<S: KernelScalar>(rows: usize, depth: usize, cols: usize) -> StackReq {
    if rows < 4 || cols < 4 || depth < 8 || (rows <= 8 && cols <= 8 && depth <= 8) {
        return StackReq::EMPTY;
    }
    panel_req::<S>(BLOCK_KC, BLOCK_NC)
}

fn panel_req<S: KernelScalar>(kc: usize, nc: usize) -> StackReq {
    // On `x86_64`, `AVX-512F` uses a `16x16` `f32` microtile (`size_of::<f32>() == 4`).
    let pa = if cfg!(target_arch = "x86_64") && size_of::<S>() == 4 {
        StackReq::new_aligned::<[S; 16]>(kc, LANE_ALIGN)
    } else {
        StackReq::new_aligned::<[S; BLOCK_MR]>(kc, LANE_ALIGN)
    };
    let pb = StackReq::new_aligned::<S>(kc * nc, LANE_ALIGN);
    pa.and(pb)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn multiply<A: Copy + 'static, B: Copy + 'static, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    a: impl Fn(A) -> S + Copy,
    b: impl Fn(B) -> S + Copy,
    accum: Accum,
    alpha: S,
    force_scalar: bool,
    stack: &mut MemStack,
) {
    if output.is_empty() {
        return;
    }
    if left.ncols() == 0 {
        if accum == Accum::Replace {
            let mut output = output;
            output.fill(S::ZERO);
        }
        return;
    }
    let use_blocked = !(left.nrows() < 4
        || right.ncols() < 4
        || left.ncols() < 8
        || (left.nrows() <= 8 && right.ncols() <= 8 && left.ncols() <= 8));
    if use_blocked {
        let req = scratch_req::<S>(left.nrows(), left.ncols(), right.ncols());
        if stack.can_hold(req) {
            dispatch_blocked::<_, _, _, BLOCK_KC, BLOCK_NC>(
                left,
                right,
                output,
                a,
                b,
                accum,
                alpha,
                force_scalar,
                stack,
            );
            return;
        }
        // The typed convenience API supplies 64 KiB. Smaller panels keep
        // strided products on the packed path even with that budget.
        if stack.can_hold(panel_req::<S>(64, 64)) {
            dispatch_blocked::<_, _, _, 64, 64>(
                left,
                right,
                output,
                a,
                b,
                accum,
                alpha,
                force_scalar,
                stack,
            );
            return;
        }
    }
    basic(left, right, output, a, b, accum, alpha);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dispatch_blocked<
    A: Copy + 'static,
    B: Copy + 'static,
    S: KernelScalar,
    const KC: usize,
    const NC: usize,
>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    a: impl Fn(A) -> S + Copy,
    b: impl Fn(B) -> S + Copy,
    accum: Accum,
    alpha: S,
    force_scalar: bool,
    stack: &mut MemStack,
) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if !force_scalar {
        if crate::x86::has_avx512f() {
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                blocked::<
                    _,
                    _,
                    _,
                    { crate::x86::AVX512_F64_MR },
                    { crate::x86::AVX512_F64_NR },
                    KC,
                    NC,
                >(left, right, output, a, b, accum, alpha, false, stack);
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<f32>() {
                blocked::<
                    _,
                    _,
                    _,
                    { crate::x86::AVX512_F32_MR },
                    { crate::x86::AVX512_F32_NR },
                    KC,
                    NC,
                >(left, right, output, a, b, accum, alpha, false, stack);
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
                blocked::<
                    _,
                    _,
                    _,
                    { crate::x86::AVX512_C64_MR },
                    { crate::x86::AVX512_C64_NR },
                    KC,
                    NC,
                >(left, right, output, a, b, accum, alpha, false, stack);
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
                blocked::<
                    _,
                    _,
                    _,
                    { crate::x86::AVX512_C32_MR },
                    { crate::x86::AVX512_C32_NR },
                    KC,
                    NC,
                >(left, right, output, a, b, accum, alpha, false, stack);
                return;
            }
        }
        if crate::x86::has_avx2_fma() {
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                blocked::<_, _, _, { crate::x86::AVX2_F64_MR }, { crate::x86::AVX2_F64_NR }, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<f32>() {
                blocked::<_, _, _, { crate::x86::AVX2_F32_MR }, { crate::x86::AVX2_F32_NR }, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
                blocked::<_, _, _, { crate::x86::AVX2_C64_MR }, { crate::x86::AVX2_C64_NR }, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
                blocked::<_, _, _, { crate::x86::AVX2_C32_MR }, { crate::x86::AVX2_C32_NR }, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = force_scalar;
        blocked::<_, _, _, 4, BLOCK_NR, KC, NC>(
            left, right, output, a, b, accum, alpha, true, stack,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(not(miri))]
        if !force_scalar {
            if TypeId::of::<S>() == TypeId::of::<f32>() {
                blocked::<_, _, _, 8, 8, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<f64>() {
                blocked::<_, _, _, 8, 4, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
                blocked::<_, _, _, 4, 4, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
            if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
                blocked::<_, _, _, 8, 4, KC, NC>(
                    left, right, output, a, b, accum, alpha, false, stack,
                );
                return;
            }
        }
        blocked::<_, _, _, BLOCK_MR, BLOCK_NR, KC, NC>(
            left,
            right,
            output,
            a,
            b,
            accum,
            alpha,
            force_scalar,
            stack,
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        blocked::<_, _, _, BLOCK_MR, BLOCK_NR, KC, NC>(
            left,
            right,
            output,
            a,
            b,
            accum,
            alpha,
            force_scalar,
            stack,
        );
    }
}

#[inline(always)]
fn basic<A: Copy, B: Copy, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    mut output: MatrixViewMut<'_, S>,
    a: impl Fn(A) -> S + Copy,
    b: impl Fn(B) -> S + Copy,
    accum: Accum,
    alpha: S,
) {
    let unit_alpha = alpha == S::ONE;
    if (left.nrows() > 8 || right.ncols() > 8 || left.ncols() > 8)
        && left.ncols() != 0
        && let (Some(av), Some(bv), Some(cv)) = (
            left.as_row_major_slice(),
            right.as_row_major_slice(),
            output.as_row_major_slice_mut(),
        )
    {
        for (av, cv) in av
            .chunks_exact(left.ncols())
            .zip(cv.chunks_exact_mut(right.ncols()))
        {
            if accum == Accum::Replace {
                cv.fill(S::ZERO);
            }
            for (&av, bv) in av.iter().zip(bv.chunks_exact(right.ncols())) {
                let av = if unit_alpha {
                    a(av)
                } else {
                    KernelScalar::mul_fast(alpha, a(av))
                };
                for (cv, &bv) in cv.iter_mut().zip(bv) {
                    *cv = gemmstone_core::Arithmetic::mul_add(av, b(bv), *cv);
                }
            }
        }
    } else {
        for r in 0..left.nrows() {
            for j in 0..right.ncols() {
                let mut sum = S::ZERO;
                for p in 0..left.ncols() {
                    sum =
                        gemmstone_core::Arithmetic::mul_add(a(left[(r, p)]), b(right[(p, j)]), sum);
                }
                if !unit_alpha {
                    sum = KernelScalar::mul_fast(alpha, sum);
                }
                if accum == Accum::Add {
                    output[(r, j)] += sum;
                } else {
                    output[(r, j)] = sum;
                }
            }
        }
    }
}

/// Compute the starting scalar offset inside the packed `B` panel (`pb_buf`) for micro-panel column
/// offset `j` (a multiple of `NR`) and depth block `kc`.
#[inline(always)]
pub(crate) const fn pb_panel_offset(j: usize, kc: usize) -> usize {
    j * kc
}

/// Pack a micro-panel using NEON on `aarch64` (macOS and Linux) whenever the source and target
/// are identical primitive real scalars (`f32`/`f64`) with non-negative strides, falling back to
/// generic `pack_numeric::left` for mixed types, complex scalars, or negative strides.
#[inline(always)]
fn pack_left_fast<'a, Q: Copy + 'static, S: KernelScalar, const MR: usize>(
    source: MatrixView<'_, Q>,
    row: usize,
    depth: usize,
    rows: usize,
    inner: usize,
    scratch: &'a mut [MaybeUninit<[S; MR]>],
    map: impl Fn(Q) -> S + Copy,
) -> &'a mut [[S; MR]] {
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

#[inline(never)]
#[allow(clippy::too_many_arguments)]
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
    a: impl Fn(A) -> S + Copy,
    b: impl Fn(B) -> S + Copy,
    accum: Accum,
    alpha: S,
    force_scalar: bool,
    stack: &mut MemStack,
) {
    const {
        assert!(MR > 0 && NR > 0 && KC > 0 && NC > 0 && NC.is_multiple_of(NR));
    }
    let unit_alpha = alpha == S::ONE;
    let (pa_buf, stack) = stack.make_aligned_uninit::<[S; MR]>(KC, LANE_ALIGN);
    let (pb_buf, _) = stack.make_aligned_uninit::<S>(KC * NC, LANE_ALIGN);

    for jc in (0..right.ncols()).step_by(NC) {
        let nc = NC.min(right.ncols() - jc);
        for pc in (0..left.ncols()).step_by(KC) {
            let kc = KC.min(left.ncols() - pc);
            let add_output = accum == Accum::Add || pc != 0;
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
                if force_scalar {
                    pack_numeric::left(right.transpose(), jc + j, pc, NR.min(nc - j), kc, panel, b);
                } else {
                    pack_left_fast(right.transpose(), jc + j, pc, NR.min(nc - j), kc, panel, b);
                }
            }
            for ic in (0..left.nrows()).step_by(MR) {
                let mc = MR.min(left.nrows() - ic);
                let pa = if force_scalar {
                    pack_numeric::left(left, ic, pc, mc, kc, pa_buf, a)
                } else {
                    pack_left_fast(left, ic, pc, mc, kc, pa_buf, a)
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
                    accumulate_microtile::<S, MR, NR>(pa, pb, &mut c, force_scalar);
                    if !unit_alpha {
                        for row in &mut c[..mc] {
                            for val in &mut row[..nr] {
                                *val = KernelScalar::mul_fast(alpha, *val);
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
    if !force_scalar {
        if crate::x86::has_avx512f() {
            if MR == crate::x86::AVX512_F64_MR
                && NR == crate::x86::AVX512_F64_NR
                && TypeId::of::<S>() == TypeId::of::<f64>()
            {
                // SAFETY: runtime `has_avx512f()` verified `avx512f`; tile constants and `TypeId`
                // confirm exact `f64` layout; `pa.len().min(pb.len())` bounds both panels.
                unsafe {
                    crate::x86::avx512f_8x16_f64(
                        pa.as_ptr().cast::<[f64; 8]>(),
                        pb.as_ptr().cast::<[f64; 16]>(),
                        pa.len().min(pb.len()),
                        (c as *mut [[S; NR]; MR]).cast::<[[f64; 16]; 8]>(),
                    );
                }
                return;
            }
            if MR == crate::x86::AVX512_F32_MR
                && NR == crate::x86::AVX512_F32_NR
                && TypeId::of::<S>() == TypeId::of::<f32>()
            {
                // SAFETY: runtime `has_avx512f()` verified `avx512f`; tile constants and `TypeId`
                // confirm exact `f32` layout.
                unsafe {
                    crate::x86::avx512f_16x16_f32(
                        pa.as_ptr().cast::<[f32; 16]>(),
                        pb.as_ptr().cast::<[f32; 16]>(),
                        pa.len().min(pb.len()),
                        (c as *mut [[S; NR]; MR]).cast::<[[f32; 16]; 16]>(),
                    );
                }
                return;
            }
            if MR == crate::x86::AVX512_C64_MR
                && NR == crate::x86::AVX512_C64_NR
                && TypeId::of::<S>() == TypeId::of::<Complex<f64>>()
            {
                const {
                    assert!(size_of::<Complex<f64>>() == 16);
                    assert!(core::mem::offset_of!(Complex<f64>, re) == 0);
                    assert!(core::mem::offset_of!(Complex<f64>, im) == 8);
                }
                // SAFETY: runtime `has_avx512f()` verified `avx512f`; `Complex<f64>` is `repr(C)`.
                unsafe {
                    crate::x86::avx512f_8x8_c64(
                        pa.as_ptr().cast::<[f64; 16]>(),
                        pb.as_ptr().cast::<[f64; 16]>(),
                        pa.len().min(pb.len()),
                        (c as *mut [[S; NR]; MR]).cast::<[[f64; 16]; 8]>(),
                    );
                }
                return;
            }
            if MR == crate::x86::AVX512_C32_MR
                && NR == crate::x86::AVX512_C32_NR
                && TypeId::of::<S>() == TypeId::of::<Complex<f32>>()
            {
                const {
                    assert!(size_of::<Complex<f32>>() == 8);
                    assert!(core::mem::offset_of!(Complex<f32>, re) == 0);
                    assert!(core::mem::offset_of!(Complex<f32>, im) == 4);
                }
                // SAFETY: runtime `has_avx512f()` verified `avx512f`; `Complex<f32>` is `repr(C)`.
                unsafe {
                    crate::x86::avx512f_8x16_c32(
                        pa.as_ptr().cast::<[f32; 16]>(),
                        pb.as_ptr().cast::<[f32; 32]>(),
                        pa.len().min(pb.len()),
                        (c as *mut [[S; NR]; MR]).cast::<[[f32; 32]; 8]>(),
                    );
                }
                return;
            }
        }
        if crate::x86::has_avx2_fma() {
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
    }
    for (a_row, b_row) in pa.iter().zip(pb) {
        for r in 0..MR {
            for col in 0..NR {
                c[r][col] = gemmstone_core::Arithmetic::mul_add(a_row[r], b_row[col], c[r][col]);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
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
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
unsafe fn neon_fmla_8x4_f64(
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
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
unsafe fn neon_fmla_8x8_f32(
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
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
unsafe fn neon_fmla_4x4_c64(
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
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[inline(always)]
unsafe fn neon_fmla_8x4_c32(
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

#[cfg(test)]
mod tests {
    use super::*;
    use gemmstone_core::MemBuffer;

    #[test]
    fn mixed_precision_depth_and_column_tails_preserve_padding() {
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(129, 7)]
        } else {
            &[(129, 7), (17, 131)]
        };
        for &(k, n) in cases {
            let m = 5;
            let ars = (1isize, (m + 3) as isize);
            let brs = ((2 * (3 * n + 7)) as isize, 3isize);
            let crs = ((2 * (3 * n + 7)) as isize, 3isize);
            let mut a = vec![f64::NAN; (k - 1) * (ars.1 as usize) + m];
            let mut b = vec![f32::NAN; k * (brs.0 as usize)];
            let mut c = vec![-99.0f32; m * (crs.0 as usize)];
            for r in 0..m {
                for p in 0..k {
                    a[r * (ars.0 as usize) + p * (ars.1 as usize)] =
                        ((r * 7 + p * 13) % 47) as f64 / 17.0 - 1.0;
                }
            }
            for p in 0..k {
                for j in 0..n {
                    b[p * (brs.0 as usize) + j * (brs.1 as usize)] =
                        ((p * 3 + j * 11) % 43) as f32 / 19.0 - 1.0;
                }
            }
            let av = MatrixView::from_strided(&a, m, k, ars.0, ars.1).unwrap();
            let bv = MatrixView::from_strided(&b, k, n, brs.0, brs.1).unwrap();
            let cv = MatrixViewMut::from_strided(&mut c, m, n, crs.0, crs.1).unwrap();
            let mut buf = MemBuffer::new(scratch_req::<f32>(m, k, n));
            multiply(
                av,
                bv,
                cv,
                |v| v as f32,
                |v| v,
                Accum::Replace,
                1.0,
                false,
                MemStack::new(&mut buf),
            );
            for r in 0..m {
                for offset in 0..(crs.0 as usize) {
                    let actual = c[r * (crs.0 as usize) + offset];
                    if offset < n * (crs.1 as usize) && offset.is_multiple_of(crs.1 as usize) {
                        let j = offset / (crs.1 as usize);
                        let mut expected = 0.0;
                        let mut magnitude = 0.0;
                        for p in 0..k {
                            let product = a[r * (ars.0 as usize) + p * (ars.1 as usize)] as f32
                                as f64
                                * b[p * (brs.0 as usize) + j * (brs.1 as usize)] as f64;
                            expected += product;
                            magnitude += product.abs();
                        }
                        assert!(
                            (actual as f64 - expected).abs()
                                <= 8.0 * f32::EPSILON as f64 * k as f64 * magnitude
                        );
                    } else {
                        assert_eq!(actual, -99.0);
                    }
                }
            }
        }
    }

    #[test]
    fn force_portable_neon_matches_sme2_across_real_and_complex() {
        use crate::{GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options};
        use gemmstone_core::{Complex, Executor};

        let sizes: &[usize] = if cfg!(miri) {
            &[9usize]
        } else {
            &[17usize, 32, 64, 96]
        };
        for &n in sizes {
            let a: Vec<f64> = (0..n * n)
                .map(|i| ((i * 7 + 3) % 29) as f64 * 0.125 - 1.5)
                .collect();
            let b: Vec<f64> = (0..n * n)
                .map(|i| ((i * 5 + 11) % 23) as f64 * 0.125 - 1.2)
                .collect();
            let mut c_sme = vec![0.25_f64; n * n];
            let mut c_neon = vec![0.25_f64; n * n];
            let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
            for &(accum, alpha) in &[(Accum::Replace, 1.0_f64), (Accum::Add, -0.75_f64)] {
                gemm_with_options(
                    MatrixView::from_row_major(&a, n, n).unwrap(),
                    MatrixView::from_row_major(&b, n, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_sme, n, n).unwrap(),
                    accum,
                    alpha,
                    Executor::Seq,
                    GemmDispatchOptions {
                        backend: GemmBackendPolicy::ForceSme2,
                        ..Default::default()
                    },
                    MemStack::new(&mut buf),
                )
                .unwrap();
                gemm_with_options(
                    MatrixView::from_row_major(&a, n, n).unwrap(),
                    MatrixView::from_row_major(&b, n, n).unwrap(),
                    MatrixViewMut::from_row_major(&mut c_neon, n, n).unwrap(),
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
                for (x, y) in c_sme.iter().zip(&c_neon) {
                    assert!(
                        (x - y).abs() <= 1e-11 * (1.0 + x.abs()),
                        "f64 mismatch at n={n}: sme={x} neon={y}"
                    );
                }
            }

            let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
            let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            let mut cf_sme = vec![0.0_f32; n * n];
            let mut cf_neon = vec![0.0_f32; n * n];
            let mut fbuf = MemBuffer::new(gemm_scratch_req::<f32>(n, n, n, Executor::Seq));
            gemm_with_options(
                MatrixView::from_row_major(&af, n, n).unwrap(),
                MatrixView::from_row_major(&bf, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cf_sme, n, n).unwrap(),
                Accum::Replace,
                1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceSme2,
                    ..Default::default()
                },
                MemStack::new(&mut fbuf),
            )
            .unwrap();
            gemm_with_options(
                MatrixView::from_row_major(&af, n, n).unwrap(),
                MatrixView::from_row_major(&bf, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cf_neon, n, n).unwrap(),
                Accum::Replace,
                1.25_f32,
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut fbuf),
            )
            .unwrap();
            for (x, y) in cf_sme.iter().zip(&cf_neon) {
                assert!(
                    (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                    "f32 mismatch at n={n}: sme={x} neon={y}"
                );
            }

            let ac: Vec<Complex<f64>> = (0..n * n)
                .map(|i| Complex::from_cartesian(a[i], b[i] * 0.5))
                .collect();
            let bc: Vec<Complex<f64>> = (0..n * n)
                .map(|i| Complex::from_cartesian(b[i], -a[i] * 0.25))
                .collect();
            let mut cc_sme = vec![Complex::from_cartesian(0.0, 0.0); n * n];
            let mut cc_neon = vec![Complex::from_cartesian(0.0, 0.0); n * n];
            let mut cbuf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, Executor::Seq));
            gemm_with_options(
                MatrixView::from_row_major(&ac, n, n).unwrap(),
                MatrixView::from_row_major(&bc, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cc_sme, n, n).unwrap(),
                Accum::Replace,
                Complex::from_cartesian(1.0, -0.5),
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceSme2,
                    ..Default::default()
                },
                MemStack::new(&mut cbuf),
            )
            .unwrap();
            gemm_with_options(
                MatrixView::from_row_major(&ac, n, n).unwrap(),
                MatrixView::from_row_major(&bc, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut cc_neon, n, n).unwrap(),
                Accum::Replace,
                Complex::from_cartesian(1.0, -0.5),
                Executor::Seq,
                GemmDispatchOptions {
                    backend: GemmBackendPolicy::ForceVector,
                    ..Default::default()
                },
                MemStack::new(&mut cbuf),
            )
            .unwrap();
            for (x, y) in cc_sme.iter().zip(&cc_neon) {
                assert!(
                    (x.re - y.re).abs() <= 1e-11 * (1.0 + x.re.abs())
                        && (x.im - y.im).abs() <= 1e-11 * (1.0 + x.im.abs()),
                    "Complex<f64> mismatch at n={n}: sme={x:?} neon={y:?}"
                );
            }
        }
    }
}
