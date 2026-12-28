//! Five-loop BLIS cache-blocked `AVX-512F` GEMM driver for `x86_64`.

use super::pack::{PackWindow, pack_left_fast};
use super::{MultiplyOps, basic, pb_panel_offset, scatter};
use crate::Accum;
use core::any::TypeId;
use core::mem::MaybeUninit;
use gemmstone_core::{
    Complex, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq,
};

const AVX512_F64_MC: usize = 336;
const AVX512_F64_KC: usize = 288;
const AVX512_F64_NC: usize = 1024;

const AVX512_F32_MC: usize = 576;
const AVX512_F32_KC: usize = 288;
const AVX512_F32_NC: usize = 2048;

const AVX512_C64_MC: usize = 168;
const AVX512_C64_KC: usize = 288;
const AVX512_C64_NC: usize = 512;

const AVX512_C32_MC: usize = 336;
const AVX512_C32_KC: usize = 288;
const AVX512_C32_NC: usize = 1024;

#[derive(Clone, Copy)]
pub(super) struct BlisBlock {
    pub mc: usize,
    pub kc: usize,
    pub nc: usize,
}

#[derive(Clone, Copy)]
struct DirectTileDst<S> {
    ptr: *mut S,
    row_stride: isize,
    rows: usize,
    cols: usize,
    add: bool,
}

#[inline]
fn avx512_l3_nc(base_32m_nc: usize) -> usize {
    let l3 = crate::x86::detect_l3_bytes();

    if l3 >= 64 * 1024 * 1024 {
        // 3D V-Cache Zen 4/5 (`96 MiB` L3) and large-L3 EPYC: double `NC` so `2048^2` B stays
        // L3-resident in a single `jc` pass (cutting A repacking 2x at `2048^3`).
        base_32m_nc * 2
    } else if l3 >= 16 * 1024 * 1024 {
        base_32m_nc
    } else {
        (base_32m_nc / 2).max(64)
    }
}

#[inline]
pub(super) fn blocking<S: KernelScalar>() -> Option<(usize, usize, BlisBlock)> {
    // Tuned for Zen 5 (`48 KiB` 12-way L1d, `1 MiB` 16-way L2 per core, dynamic `32-96 MiB` L3):
    // - `KC x NR` B micro-panel is `36 KiB` (`75%` of `48 KiB` L1d, covering `K <= 288` in one pass).
    // - `MC x KC` A macro-panel is `648-756 KiB` (`63-74%` of `1 MiB` L2, covering `M <= 336/576` in one pass).
    // - `KC x NC` B macro-panel scales dynamically with CPUID L3 (`4.5 MiB` on `96 MiB` 3D V-Cache
    //   for single-pass `2048^2` L3 residency, `2.25 MiB` on `32 MiB` Zen 5 CCD).
    if TypeId::of::<S>() == TypeId::of::<f64>() {
        Some((
            crate::x86::AVX512_F64_MR,
            crate::x86::AVX512_F64_NR,
            BlisBlock {
                mc: AVX512_F64_MC,
                kc: AVX512_F64_KC,
                nc: avx512_l3_nc(AVX512_F64_NC),
            },
        ))
    } else if TypeId::of::<S>() == TypeId::of::<f32>() {
        Some((
            crate::x86::AVX512_F32_MR,
            crate::x86::AVX512_F32_NR,
            BlisBlock {
                mc: AVX512_F32_MC,
                kc: AVX512_F32_KC,
                nc: avx512_l3_nc(AVX512_F32_NC),
            },
        ))
    } else if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
        Some((
            crate::x86::AVX512_C64_MR,
            crate::x86::AVX512_C64_NR,
            BlisBlock {
                mc: AVX512_C64_MC,
                kc: AVX512_C64_KC,
                nc: avx512_l3_nc(AVX512_C64_NC),
            },
        ))
    } else if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
        Some((
            crate::x86::AVX512_C32_MR,
            crate::x86::AVX512_C32_NR,
            BlisBlock {
                mc: AVX512_C32_MC,
                kc: AVX512_C32_KC,
                nc: avx512_l3_nc(AVX512_C32_NC),
            },
        ))
    } else {
        None
    }
}

#[inline]
pub(super) fn blis_panel_req<S: KernelScalar>(
    mc_cap: usize,
    kc_cap: usize,
    nc_cap: usize,
) -> StackReq {
    let pa = StackReq::new_aligned::<S>(mc_cap * kc_cap, LANE_ALIGN);
    let pb = StackReq::new_aligned::<S>(kc_cap * nc_cap, LANE_ALIGN);

    pa.and(pb)
}

#[inline(always)]
pub(super) fn dispatch_blis<A: Copy + 'static, B: Copy + 'static, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    stack: &mut MemStack,
) -> bool {
    if TypeId::of::<S>() == TypeId::of::<f64>() {
        blocked_avx512::<_, _, _, { crate::x86::AVX512_F64_MR }, { crate::x86::AVX512_F64_NR }>(
            left,
            right,
            output,
            ops,
            BlisBlock {
                mc: AVX512_F64_MC,
                kc: AVX512_F64_KC,
                nc: avx512_l3_nc(AVX512_F64_NC),
            },
            stack,
        );
        return true;
    }

    if TypeId::of::<S>() == TypeId::of::<f32>() {
        blocked_avx512::<_, _, _, { crate::x86::AVX512_F32_MR }, { crate::x86::AVX512_F32_NR }>(
            left,
            right,
            output,
            ops,
            BlisBlock {
                mc: AVX512_F32_MC,
                kc: AVX512_F32_KC,
                nc: avx512_l3_nc(AVX512_F32_NC),
            },
            stack,
        );
        return true;
    }

    if TypeId::of::<S>() == TypeId::of::<Complex<f64>>() {
        blocked_avx512::<_, _, _, { crate::x86::AVX512_C64_MR }, { crate::x86::AVX512_C64_NR }>(
            left,
            right,
            output,
            ops,
            BlisBlock {
                mc: AVX512_C64_MC,
                kc: AVX512_C64_KC,
                nc: avx512_l3_nc(AVX512_C64_NC),
            },
            stack,
        );
        return true;
    }

    if TypeId::of::<S>() == TypeId::of::<Complex<f32>>() {
        blocked_avx512::<_, _, _, { crate::x86::AVX512_C32_MR }, { crate::x86::AVX512_C32_NR }>(
            left,
            right,
            output,
            ops,
            BlisBlock {
                mc: AVX512_C32_MC,
                kc: AVX512_C32_KC,
                nc: avx512_l3_nc(AVX512_C32_NC),
            },
            stack,
        );
        return true;
    }

    false
}

/// Five-loop BLIS cache-blocked `AVX-512F` GEMM driver tuned for Zen 5 (`48 KiB L1d`, `1 MiB L2`).
///
/// Loop order: `jc (NC)` -> `pc (KC)` -> pack `B` -> `ic (MC)` -> pack `A` -> `jr (NR)` (keeps
/// `KC x NR` B micro-panel resident in L1d) -> `ir (MR)` (streams L2-resident `A` against L1d `B`,
/// writing directly into unit-column-stride `C` via fused masked AVX-512F epilogues).
#[inline(never)]
fn blocked_avx512<
    A: Copy + 'static,
    B: Copy + 'static,
    S: KernelScalar,
    const MR: usize,
    const NR: usize,
>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    mut output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    target: BlisBlock,
    stack: &mut MemStack,
) {
    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();

    // Clamp to problem bounds and dynamically fit caller's stack (zero heap allocations).
    let mut mc_cap = target.mc.min(m.next_multiple_of(MR)).max(MR);
    let mut kc_cap = target.kc.min(k).max(1);
    let mut nc_cap = target.nc.min(n.next_multiple_of(NR)).max(NR);

    if !stack.can_hold(blis_panel_req::<S>(mc_cap, kc_cap, nc_cap)) {
        // Gracefully scale down for callers supplying a compact fixed stack (e.g. 64-512 KiB).
        let candidates = [
            (mc_cap.min(MR * 16), kc_cap.min(256), nc_cap.min(NR * 16)),
            (mc_cap.min(MR * 8), kc_cap.min(256), nc_cap.min(NR * 8)),
            (mc_cap.min(MR * 4), kc_cap.min(128), nc_cap.min(NR * 4)),
            (mc_cap.min(MR * 2), kc_cap.min(64), nc_cap.min(NR * 2)),
            (MR, kc_cap.min(64), NR),
            (MR, kc_cap.min(32), NR),
        ];
        let mut fitted = false;

        for &(mc_t, kc_t, nc_t) in &candidates {
            let mc_t = mc_t.max(MR);
            let kc_t = kc_t.max(1);
            let nc_t = nc_t.max(NR);

            if stack.can_hold(blis_panel_req::<S>(mc_t, kc_t, nc_t)) {
                mc_cap = mc_t;
                kc_cap = kc_t;
                nc_cap = nc_t;
                fitted = true;
                break;
            }
        }

        if !fitted {
            basic(left, right, output, ops);
            return;
        }
    }

    // Balanced edge partitioning eliminates tiny tail slabs (e.g. `260 = 256 + 4` -> `130 + 130`
    // or `517 = 256 + 256 + 5` -> `259 + 258`), preserving full microkernel/cache utilization.
    let n_blocks = n.div_ceil(nc_cap);
    let nc_step = n.div_ceil(n_blocks).next_multiple_of(NR).min(nc_cap);
    let k_blocks = k.div_ceil(kc_cap);
    let kc_step = k.div_ceil(k_blocks);
    let m_blocks = m.div_ceil(mc_cap);
    let mc_step = m.div_ceil(m_blocks).next_multiple_of(MR).min(mc_cap);

    let (pa_buf, stack) = stack.make_aligned_uninit::<S>(mc_step * kc_step, LANE_ALIGN);
    let (pb_buf, _) = stack.make_aligned_uninit::<S>(kc_step * nc_step, LANE_ALIGN);

    let (c_rs, c_cs) = output.strides();
    let direct_c = c_cs == 1;

    for jc in (0..n).step_by(nc_step) {
        let nc = nc_step.min(n - jc);

        for pc in (0..k).step_by(kc_step) {
            let kc = kc_step.min(k - pc);
            let add_output = ops.accum == Accum::Add || pc != 0;

            // Pack B[pc..pc+kc, jc..jc+nc] into contiguous NR-wide micro-panels.
            for j in (0..nc).step_by(NR) {
                let start = pb_panel_offset(j, kc);
                // SAFETY: `nc_step` is a multiple of `NR` and `pb_buf` holds `kc_step * nc_step`
                // 128-byte-aligned slots; each `[start..start + kc * NR]` is disjoint.
                let panel = unsafe {
                    core::slice::from_raw_parts_mut(
                        pb_buf[start..start + kc * NR]
                            .as_mut_ptr()
                            .cast::<MaybeUninit<[S; NR]>>(),
                        kc,
                    )
                };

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

            for ic in (0..m).step_by(mc_step) {
                let mc = mc_step.min(m - ic);

                // Pack A[ic..ic+mc, pc..pc+kc] into L2-resident MR-tall micro-panels.
                for i in (0..mc).step_by(MR) {
                    let start = i * kc;
                    // SAFETY: `mc_step` is a multiple of `MR` and `pa_buf` holds `mc_step * kc_step`
                    // 128-byte-aligned slots; each `[start..start + kc * MR]` is disjoint.
                    let panel = unsafe {
                        core::slice::from_raw_parts_mut(
                            pa_buf[start..start + kc * MR]
                                .as_mut_ptr()
                                .cast::<MaybeUninit<[S; MR]>>(),
                            kc,
                        )
                    };

                    pack_left_fast(
                        left,
                        PackWindow {
                            row: ic + i,
                            depth: pc,
                            rows: MR.min(mc - i),
                            inner: kc,
                        },
                        panel,
                        ops.map_a,
                        ops.conj_left,
                    );
                }

                // Loop 2 (`jr`): keep one `kc * NR` (`32 KiB`) B micro-panel hot in Zen 5's
                // `48 KiB` L1d across all `mc / MR` micro-panels of A.
                for j in (0..nc).step_by(NR) {
                    let nr = NR.min(nc - j);
                    let pb_start = pb_panel_offset(j, kc);
                    // SAFETY: packing loop above initialized every B micro-panel.
                    let pb = unsafe {
                        core::slice::from_raw_parts(
                            pb_buf.as_ptr().add(pb_start).cast::<[S; NR]>(),
                            kc,
                        )
                    };

                    for i in (0..mc).step_by(MR) {
                        let mr = MR.min(mc - i);
                        let pa_start = i * kc;
                        // SAFETY: packing loop above initialized every A micro-panel.
                        let pa = unsafe {
                            core::slice::from_raw_parts(
                                pa_buf.as_ptr().add(pa_start).cast::<[S; MR]>(),
                                kc,
                            )
                        };

                        if direct_c {
                            // SAFETY: `ic + i + mr <= m`, `jc + j + nr <= n`, `c_cs == 1`, and
                            // `output` grants exclusive access to every logical cell.
                            let c_ptr = unsafe {
                                output
                                    .as_mut_ptr()
                                    .offset(((ic + i) as isize) * c_rs + ((jc + j) as isize))
                            };

                            run_avx512_microkernel::<S, MR, NR>(
                                pa,
                                pb,
                                DirectTileDst {
                                    ptr: c_ptr,
                                    row_stride: c_rs,
                                    rows: mr,
                                    cols: nr,
                                    add: add_output,
                                },
                                ops.alpha,
                            );
                        } else {
                            let mut c_tile = [[S::ZERO; NR]; MR];

                            run_avx512_microkernel::<S, MR, NR>(
                                pa,
                                pb,
                                DirectTileDst {
                                    ptr: c_tile.as_mut_ptr().cast::<S>(),
                                    row_stride: NR as isize,
                                    rows: mr,
                                    cols: nr,
                                    add: false,
                                },
                                ops.alpha,
                            );
                            scatter::tile(&mut output, ic + i, jc + j, &c_tile, mr, nr, add_output);
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn run_avx512_microkernel<S: KernelScalar, const MR: usize, const NR: usize>(
    pa: &[[S; MR]],
    pb: &[[S; NR]],
    dst: DirectTileDst<S>,
    alpha: S,
) {
    let kc = pa.len().min(pb.len());

    if MR == crate::x86::AVX512_F64_MR
        && NR == crate::x86::AVX512_F64_NR
        && TypeId::of::<S>() == TypeId::of::<f64>()
    {
        // SAFETY: caller verified `has_avx512f()`, `TypeId` proves `S == f64`, tile dims match,
        // and `dst.ptr` covers `[0..dst.rows, 0..dst.cols]` with unit column stride and row stride `dst.row_stride`.
        unsafe {
            let a = *(&alpha as *const S).cast::<f64>();
            crate::x86::avx512f_12x16_f64(
                pa.as_ptr().cast::<[f64; crate::x86::AVX512_F64_MR]>(),
                pb.as_ptr().cast::<[f64; crate::x86::AVX512_F64_NR]>(),
                kc,
                dst.ptr.cast::<f64>(),
                dst.row_stride,
                dst.rows,
                dst.cols,
                dst.add,
                a,
            );
        }
        return;
    }

    if MR == crate::x86::AVX512_F32_MR
        && NR == crate::x86::AVX512_F32_NR
        && TypeId::of::<S>() == TypeId::of::<f32>()
    {
        // SAFETY: caller verified `has_avx512f()`, `TypeId` proves `S == f32`, tile dims match,
        // and `dst.ptr` covers `[0..dst.rows, 0..dst.cols]`.
        unsafe {
            let a = *(&alpha as *const S).cast::<f32>();
            crate::x86::avx512f_12x32_f32(
                pa.as_ptr().cast::<[f32; crate::x86::AVX512_F32_MR]>(),
                pb.as_ptr().cast::<[f32; crate::x86::AVX512_F32_NR]>(),
                kc,
                dst.ptr.cast::<f32>(),
                dst.row_stride,
                dst.rows,
                dst.cols,
                dst.add,
                a,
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
        // SAFETY: caller verified `has_avx512f()`, `Complex<f64>` is `repr(C) [f64; 2]`, and
        // `dst.ptr` covers `[0..dst.rows, 0..dst.cols]` complex elements (`dst.row_stride * 2` `f64` row stride).
        unsafe {
            let a = *(&alpha as *const S).cast::<Complex<f64>>();
            crate::x86::avx512f_12x8_c64(
                pa.as_ptr().cast::<[f64; crate::x86::AVX512_C64_MR * 2]>(),
                pb.as_ptr().cast::<[f64; crate::x86::AVX512_C64_NR * 2]>(),
                kc,
                dst.ptr.cast::<f64>(),
                dst.row_stride * 2,
                dst.rows,
                dst.cols,
                dst.add,
                a.re,
                a.im,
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
        // SAFETY: caller verified `has_avx512f()`, `Complex<f32>` is `repr(C) [f32; 2]`, and
        // `dst.ptr` covers `[0..dst.rows, 0..dst.cols]` complex elements (`dst.row_stride * 2` `f32` row stride).
        unsafe {
            let a = *(&alpha as *const S).cast::<Complex<f32>>();
            crate::x86::avx512f_12x16_c32(
                pa.as_ptr().cast::<[f32; crate::x86::AVX512_C32_MR * 2]>(),
                pb.as_ptr().cast::<[f32; crate::x86::AVX512_C32_NR * 2]>(),
                kc,
                dst.ptr.cast::<f32>(),
                dst.row_stride * 2,
                dst.rows,
                dst.cols,
                dst.add,
                a.re,
                a.im,
            );
        }
        return;
    }

    unreachable!("unsupported AVX-512F microkernel geometry");
}
