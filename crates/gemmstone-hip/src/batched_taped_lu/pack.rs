//! Coalesced SoA host <-> page-locked [`cauldrun_hip::PinnedHostBuffer`] packing, unpacking,
//! chunk consumption, and slice validation for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{PinnedHostBuffer, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds};
use gemmstone_core::{Complex64, SolveError};
use gemmstone_sparse::BatchRefactorTape;

use crate::kernels::HipGpuPrecision;

use super::polish::{
    LazyUnpackCtx, LuChunkMut, LuLaneMut, RealLaneScratch, RealTileScratch, StridedLaneRef,
    polish_taped_real_lane_strided, polish_taped_real_tile8, restore_real_diag_pivots_chunk,
};
use super::polish_complex::{
    ComplexLaneScratch, ComplexTileScratch, polish_taped_complex_lane_strided,
    polish_taped_complex_tile4, restore_complex_diag_pivots_chunk,
};
use super::schedule::{TapedHostScratch, padded_chunk_stride};

#[derive(Clone, Copy)]
pub(super) struct TapedChunkSpec {
    pub(super) prec: HipGpuPrecision,
    pub(super) num_slots: usize,
    pub(super) n: usize,
    pub(super) stride: usize,
    pub(super) start: usize,
    pub(super) end: usize,
}

#[derive(Clone, Copy)]
pub(super) struct TapedPinnedChunk<'a> {
    pub(super) ps: &'a PinnedHostBuffer,
    pub(super) pr: &'a PinnedHostBuffer,
    pub(super) pst: &'a PinnedHostBuffer,
}

pub(super) struct TapedChunkOutput<'a, T> {
    pub(super) slots: &'a mut [T],
    pub(super) rhs: &'a mut [T],
    pub(super) ok_lanes: &'a mut [bool],
}

pub(super) fn pack_real_chunk(
    spec: TapedChunkSpec,
    slots_in: &[f64],
    rhs_in: &[f64],
    ps: &mut PinnedHostBuffer,
    pr: &mut PinnedHostBuffer,
) {
    let TapedChunkSpec {
        prec,
        num_slots,
        n,
        stride,
        start,
        end,
    } = spec;
    let count = end - start;
    match prec {
        HipGpuPrecision::Fp32 => {
            let ds = ps.as_mut_slice::<f32>(num_slots * count);
            for s_idx in 0..num_slots {
                let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = v as f32;
                }
            }
            let dr = pr.as_mut_slice::<f32>(n * count);
            for r_idx in 0..n {
                let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = v as f32;
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let ds = ps.as_mut_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64_to_ds(v);
                }
            }
            let dr = pr.as_mut_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64_to_ds(v);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let ds = ps.as_mut_slice::<f64>(num_slots * count);
            for s_idx in 0..num_slots {
                ds[s_idx * count..(s_idx + 1) * count]
                    .copy_from_slice(&slots_in[s_idx * stride + start..s_idx * stride + end]);
            }
            let dr = pr.as_mut_slice::<f64>(n * count);
            for r_idx in 0..n {
                dr[r_idx * count..(r_idx + 1) * count]
                    .copy_from_slice(&rhs_in[r_idx * stride + start..r_idx * stride + end]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn unpack_real_slots_into(
    prec: HipGpuPrecision,
    num_slots: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    ps: &PinnedHostBuffer,
    slots_out: &mut [f64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let s_out = ps.as_slice::<f32>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64::from(v);
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = ds_to_f64(v);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let s_out = ps.as_slice::<f64>(num_slots * count);
            for s_idx in 0..num_slots {
                slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end]
                    .copy_from_slice(&s_out[s_idx * count..(s_idx + 1) * count]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn unpack_real_rhs_into(
    prec: HipGpuPrecision,
    n: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    pr: &PinnedHostBuffer,
    rhs_out: &mut [f64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let r_out = pr.as_slice::<f32>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = f64::from(v);
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let r_out = pr.as_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = ds_to_f64(v);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let r_out = pr.as_slice::<f64>(n * count);
            for r_idx in 0..n {
                rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end]
                    .copy_from_slice(&r_out[r_idx * count..(r_idx + 1) * count]);
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn consume_real_chunk(
    tape: &BatchRefactorTape,
    spec: TapedChunkSpec,
    polish_steps: usize,
    pinned: TapedPinnedChunk<'_>,
    out: TapedChunkOutput<'_, f64>,
    scratch: &mut TapedHostScratch,
) -> (usize, f64) {
    let TapedChunkSpec {
        prec,
        num_slots,
        n,
        stride,
        start,
        end,
    } = spec;
    let TapedPinnedChunk { ps, pr, pst } = pinned;
    let TapedChunkOutput {
        slots: slots_out,
        rhs: rhs_out,
        ok_lanes,
    } = out;
    let count = end - start;
    let st = pst.as_slice::<u32>(count);
    let mut stable = 0usize;

    for (local, &st_val) in st.iter().enumerate() {
        let ok = st_val == 1;
        ok_lanes[start + local] = ok;
        stable += usize::from(ok);
    }

    if polish_steps == 0 {
        unpack_real_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        unpack_real_rhs_into(prec, n, count, stride, start, pr, rhs_out);
        restore_real_diag_pivots_chunk(tape, slots_out, stride, start, st);
        return (stable, 0.0);
    }

    // Zero-copy lazy chunk polish: unpack only tiny `rhs` (`n * count`) first and check
    // componentwise backward error against caller's untouched original `slots_out`/`rhs_out`.
    // Only unpack the much larger `slots` (`num_slots * count`) into `chunk_lu_f64` if at least
    // one lane actually needs an iterative-refinement solve (`berr > target`). For `DoubleSingle`
    // where GPU accuracy already meets `target`, this avoids `2x` full `chunk_lu` traffic!
    let TapedHostScratch {
        chunk_lu_f64,
        chunk_x_f64,
        x_tile_f64,
        res_tile_f64,
        res_cand_tile_f64,
        dx_tile_f64,
        xc_tile_f64,
        x_s_f64,
        dx_s_f64,
        xc_s_f64,
        ..
    } = scratch;

    let lu_stride = padded_chunk_stride(count, 8);
    unpack_real_rhs_into(prec, n, count, lu_stride, 0, pr, chunk_x_f64);
    let mut lu_unpacked = false;

    let mut max_berr = 0.0_f64;
    let mut local = 0usize;

    while local + 8 <= count {
        if st[local..local + 8].iter().all(|&v| v == 1) {
            let tile_berr = polish_taped_real_tile8(
                tape,
                StridedLaneRef {
                    slots: slots_out,
                    rhs: rhs_out,
                    stride,
                    base: start + local,
                },
                LuChunkMut {
                    lu_slots: chunk_lu_f64,
                    x_slots: chunk_x_f64,
                    stride: lu_stride,
                    base: local,
                },
                LazyUnpackCtx {
                    lu_unpacked: &mut lu_unpacked,
                    prec,
                    ps,
                    chunk_count: count,
                },
                polish_steps,
                RealTileScratch {
                    x: &mut x_tile_f64[..n],
                    res: &mut res_tile_f64[..n],
                    res_cand: &mut res_cand_tile_f64[..n],
                    dx: &mut dx_tile_f64[..n],
                    x_cand: &mut xc_tile_f64[..n],
                },
            );
            max_berr = max_berr.max(tile_berr);
        } else {
            if !lu_unpacked {
                unpack_real_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_f64);
                lu_unpacked = true;
            }
            for j in 0..8 {
                let loc = local + j;
                if st[loc] == 1 {
                    let berr = polish_taped_real_lane_strided(
                        tape,
                        StridedLaneRef {
                            slots: slots_out,
                            rhs: rhs_out,
                            stride,
                            base: start + loc,
                        },
                        LuLaneMut {
                            lu_slots: chunk_lu_f64,
                            x_slots: chunk_x_f64,
                            stride: lu_stride,
                            lane: loc,
                        },
                        polish_steps,
                        RealLaneScratch {
                            x: &mut x_s_f64[..n],
                            dx: &mut dx_s_f64[..n],
                            x_cand: &mut xc_s_f64[..n],
                        },
                    );
                    max_berr = max_berr.max(berr);
                }
            }
        }
        local += 8;
    }

    if local < count {
        if !lu_unpacked {
            unpack_real_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_f64);
            lu_unpacked = true;
        }
        for (loc, &st_val) in st.iter().enumerate().take(count).skip(local) {
            if st_val == 1 {
                let berr = polish_taped_real_lane_strided(
                    tape,
                    StridedLaneRef {
                        slots: slots_out,
                        rhs: rhs_out,
                        stride,
                        base: start + loc,
                    },
                    LuLaneMut {
                        lu_slots: chunk_lu_f64,
                        x_slots: chunk_x_f64,
                        stride: lu_stride,
                        lane: loc,
                    },
                    polish_steps,
                    RealLaneScratch {
                        x: &mut x_s_f64[..n],
                        dx: &mut dx_s_f64[..n],
                        x_cand: &mut xc_s_f64[..n],
                    },
                );
                max_berr = max_berr.max(berr);
            }
        }
    }

    for r_idx in 0..n {
        rhs_out[r_idx * stride + start..r_idx * stride + end]
            .copy_from_slice(&chunk_x_f64[r_idx * lu_stride..r_idx * lu_stride + count]);
    }

    if lu_unpacked {
        restore_real_diag_pivots_chunk(tape, chunk_lu_f64, lu_stride, 0, st);
        for s_idx in 0..num_slots {
            slots_out[s_idx * stride + start..s_idx * stride + end]
                .copy_from_slice(&chunk_lu_f64[s_idx * lu_stride..s_idx * lu_stride + count]);
        }
    } else {
        unpack_real_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        restore_real_diag_pivots_chunk(tape, slots_out, stride, start, st);
    }

    (stable, max_berr)
}

pub(super) fn pack_complex_chunk(
    spec: TapedChunkSpec,
    slots_in: &[Complex64],
    rhs_in: &[Complex64],
    ps: &mut PinnedHostBuffer,
    pr: &mut PinnedHostBuffer,
) {
    let TapedChunkSpec {
        prec,
        num_slots,
        n,
        stride,
        start,
        end,
    } = spec;
    let count = end - start;
    match prec {
        HipGpuPrecision::Fp32 => {
            let ds = ps.as_mut_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = [v.re as f32, v.im as f32];
                }
            }
            let dr = pr.as_mut_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = [v.re as f32, v.im as f32];
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let ds = ps.as_mut_slice::<[f32; 4]>(num_slots * count);
            for s_idx in 0..num_slots {
                let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = c64_to_dsc(v.re, v.im);
                }
            }
            let dr = pr.as_mut_slice::<[f32; 4]>(n * count);
            for r_idx in 0..n {
                let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = c64_to_dsc(v.re, v.im);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let ds = ps.as_mut_slice::<[f64; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let src_row = &slots_in[s_idx * stride + start..s_idx * stride + end];
                let dst_row = &mut ds[s_idx * count..(s_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = [v.re, v.im];
                }
            }
            let dr = pr.as_mut_slice::<[f64; 2]>(n * count);
            for r_idx in 0..n {
                let src_row = &rhs_in[r_idx * stride + start..r_idx * stride + end];
                let dst_row = &mut dr[r_idx * count..(r_idx + 1) * count];
                for (d, v) in dst_row.iter_mut().zip(src_row) {
                    *d = [v.re, v.im];
                }
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn unpack_complex_slots_into(
    prec: HipGpuPrecision,
    num_slots: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    ps: &PinnedHostBuffer,
    slots_out: &mut [Complex64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let s_out = ps.as_slice::<[f32; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let s_out = ps.as_slice::<[f32; 4]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    let (re, im) = dsc_to_c64(v);
                    *d = Complex64::new(re, im);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let s_out = ps.as_slice::<[f64; 2]>(num_slots * count);
            for s_idx in 0..num_slots {
                let dst_row =
                    &mut slots_out[s_idx * dst_stride + dst_start..s_idx * dst_stride + dst_end];
                let src_row = &s_out[s_idx * count..(s_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(v[0], v[1]);
                }
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn unpack_complex_rhs_into(
    prec: HipGpuPrecision,
    n: usize,
    count: usize,
    dst_stride: usize,
    dst_start: usize,
    pr: &PinnedHostBuffer,
    rhs_out: &mut [Complex64],
) {
    let dst_end = dst_start + count;
    match prec {
        HipGpuPrecision::Fp32 => {
            let r_out = pr.as_slice::<[f32; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(f64::from(v[0]), f64::from(v[1]));
                }
            }
        }
        HipGpuPrecision::DoubleSingle => {
            let r_out = pr.as_slice::<[f32; 4]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    let (re, im) = dsc_to_c64(v);
                    *d = Complex64::new(re, im);
                }
            }
        }
        HipGpuPrecision::Fp64 => {
            let r_out = pr.as_slice::<[f64; 2]>(n * count);
            for r_idx in 0..n {
                let dst_row =
                    &mut rhs_out[r_idx * dst_stride + dst_start..r_idx * dst_stride + dst_end];
                let src_row = &r_out[r_idx * count..(r_idx + 1) * count];
                for (d, &v) in dst_row.iter_mut().zip(src_row) {
                    *d = Complex64::new(v[0], v[1]);
                }
            }
        }
        HipGpuPrecision::Auto => unreachable!(),
    }
}

pub(super) fn consume_complex_chunk(
    tape: &BatchRefactorTape,
    spec: TapedChunkSpec,
    polish_steps: usize,
    pinned: TapedPinnedChunk<'_>,
    out: TapedChunkOutput<'_, Complex64>,
    scratch: &mut TapedHostScratch,
) -> (usize, f64) {
    let TapedChunkSpec {
        prec,
        num_slots,
        n,
        stride,
        start,
        end,
    } = spec;
    let TapedPinnedChunk { ps, pr, pst } = pinned;
    let TapedChunkOutput {
        slots: slots_out,
        rhs: rhs_out,
        ok_lanes,
    } = out;
    let count = end - start;
    let st = pst.as_slice::<u32>(count);
    let mut stable = 0usize;

    for (local, &st_val) in st.iter().enumerate() {
        let ok = st_val == 1;
        ok_lanes[start + local] = ok;
        stable += usize::from(ok);
    }

    if polish_steps == 0 {
        unpack_complex_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        unpack_complex_rhs_into(prec, n, count, stride, start, pr, rhs_out);
        restore_complex_diag_pivots_chunk(tape, slots_out, stride, start, st);
        return (stable, 0.0);
    }

    let TapedHostScratch {
        chunk_lu_c64,
        chunk_x_c64,
        x_tile_c64,
        res_tile_c64,
        res_cand_tile_c64,
        dx_tile_c64,
        xc_tile_c64,
        x_abs_tile_c64,
        x_s_c64,
        dx_s_c64,
        xc_s_c64,
        x_abs_s_c64,
        ..
    } = scratch;

    let lu_stride = padded_chunk_stride(count, 16);
    unpack_complex_rhs_into(prec, n, count, lu_stride, 0, pr, chunk_x_c64);
    let mut lu_unpacked = false;

    let mut max_berr = 0.0_f64;
    let mut local = 0usize;

    while local + 4 <= count {
        if st[local..local + 4].iter().all(|&v| v == 1) {
            let tile_berr = polish_taped_complex_tile4(
                tape,
                StridedLaneRef {
                    slots: slots_out,
                    rhs: rhs_out,
                    stride,
                    base: start + local,
                },
                LuChunkMut {
                    lu_slots: chunk_lu_c64,
                    x_slots: chunk_x_c64,
                    stride: lu_stride,
                    base: local,
                },
                LazyUnpackCtx {
                    lu_unpacked: &mut lu_unpacked,
                    prec,
                    ps,
                    chunk_count: count,
                },
                polish_steps,
                ComplexTileScratch {
                    x: &mut x_tile_c64[..n],
                    res: &mut res_tile_c64[..n],
                    res_cand: &mut res_cand_tile_c64[..n],
                    dx: &mut dx_tile_c64[..n],
                    x_cand: &mut xc_tile_c64[..n],
                    x_abs: &mut x_abs_tile_c64[..n],
                },
            );
            max_berr = max_berr.max(tile_berr);
        } else {
            if !lu_unpacked {
                unpack_complex_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_c64);
                lu_unpacked = true;
            }
            for j in 0..4 {
                let loc = local + j;
                if st[loc] == 1 {
                    let berr = polish_taped_complex_lane_strided(
                        tape,
                        StridedLaneRef {
                            slots: slots_out,
                            rhs: rhs_out,
                            stride,
                            base: start + loc,
                        },
                        LuLaneMut {
                            lu_slots: chunk_lu_c64,
                            x_slots: chunk_x_c64,
                            stride: lu_stride,
                            lane: loc,
                        },
                        polish_steps,
                        ComplexLaneScratch {
                            x: &mut x_s_c64[..n],
                            dx: &mut dx_s_c64[..n],
                            x_cand: &mut xc_s_c64[..n],
                            x_abs: &mut x_abs_s_c64[..n],
                        },
                    );
                    max_berr = max_berr.max(berr);
                }
            }
        }
        local += 4;
    }

    if local < count {
        if !lu_unpacked {
            unpack_complex_slots_into(prec, num_slots, count, lu_stride, 0, ps, chunk_lu_c64);
            lu_unpacked = true;
        }
        for (loc, &st_val) in st.iter().enumerate().take(count).skip(local) {
            if st_val == 1 {
                let berr = polish_taped_complex_lane_strided(
                    tape,
                    StridedLaneRef {
                        slots: slots_out,
                        rhs: rhs_out,
                        stride,
                        base: start + loc,
                    },
                    LuLaneMut {
                        lu_slots: chunk_lu_c64,
                        x_slots: chunk_x_c64,
                        stride: lu_stride,
                        lane: loc,
                    },
                    polish_steps,
                    ComplexLaneScratch {
                        x: &mut x_s_c64[..n],
                        dx: &mut dx_s_c64[..n],
                        x_cand: &mut xc_s_c64[..n],
                        x_abs: &mut x_abs_s_c64[..n],
                    },
                );
                max_berr = max_berr.max(berr);
            }
        }
    }

    for r_idx in 0..n {
        rhs_out[r_idx * stride + start..r_idx * stride + end]
            .copy_from_slice(&chunk_x_c64[r_idx * lu_stride..r_idx * lu_stride + count]);
    }

    if lu_unpacked {
        restore_complex_diag_pivots_chunk(tape, chunk_lu_c64, lu_stride, 0, st);
        for s_idx in 0..num_slots {
            slots_out[s_idx * stride + start..s_idx * stride + end]
                .copy_from_slice(&chunk_lu_c64[s_idx * lu_stride..s_idx * lu_stride + count]);
        }
    } else {
        unpack_complex_slots_into(prec, num_slots, count, stride, start, ps, slots_out);
        restore_complex_diag_pivots_chunk(tape, slots_out, stride, start, st);
    }

    (stable, max_berr)
}

pub(super) fn validate_taped_slices(
    tape: &BatchRefactorTape,
    slots_len: usize,
    rhs_len: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_len: usize,
) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }
    if ok_len < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (ok_len, 1),
        });
    }
    let total_slots = tape
        .num_slots()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    let total_rhs = tape
        .nrows()
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;
    if slots_len < total_slots {
        return Err(SolveError::DimensionMismatch {
            expected: (total_slots, 1),
            actual: (slots_len, 1),
        });
    }
    if rhs_len < total_rhs {
        return Err(SolveError::DimensionMismatch {
            expected: (total_rhs, 1),
            actual: (rhs_len, 1),
        });
    }
    Ok(())
}
