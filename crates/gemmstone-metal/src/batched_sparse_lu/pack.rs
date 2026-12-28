//! Host↔GPU Structure-of-Arrays (SoA) packing and unpacking kernels for
//! [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::SharedMetalBuffer;
use gemmstone_core::{Complex, Executor, MemStack};

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};

use super::schedule::{DsFloat2Pod, MetalChunkSlot, dsc_from_c64_fast};
use super::{BatchSliceInput, BatchedSparsePrecision, OutputChunkMut, VramLaneState};

/// Convert a contiguous slice of `f64` values into double-single [`DsFloat2Pod`] pairs, using
/// ARM64 NEON 4-wide vector conversions when available.
#[inline]
fn convert_f64_to_ds_slice(src: &[f64], dst: &mut [DsFloat2Pod]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{
            vcombine_f32, vcvt_f32_f64, vcvt_f64_f32, vld1q_f64, vst1q_f32, vsubq_f64, vzip1_f32,
            vzip2_f32,
        };

        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr().cast::<f32>();

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == src.len() == dst.len()`, `DsFloat2Pod` is `#[repr(C, align(8))]`
            // containing two contiguous `f32` scalars (`size_of == 8`), and NEON is baseline on aarch64.
            unsafe {
                let v0 = vld1q_f64(src_ptr.add(i));
                let v1 = vld1q_f64(src_ptr.add(i + 2));

                let hi0 = vcvt_f32_f64(v0);
                let hi1 = vcvt_f32_f64(v1);

                let lo0 = vcvt_f32_f64(vsubq_f64(v0, vcvt_f64_f32(hi0)));
                let lo1 = vcvt_f32_f64(vsubq_f64(v1, vcvt_f64_f32(hi1)));

                let p0 = vcombine_f32(vzip1_f32(hi0, lo0), vzip2_f32(hi0, lo0));
                let p1 = vcombine_f32(vzip1_f32(hi1, lo1), vzip2_f32(hi1, lo1));

                vst1q_f32(dst_ptr.add(i * 2), p0);
                vst1q_f32(dst_ptr.add(i * 2 + 4), p1);
            }
            i += 4;
        }
    }

    while i < n {
        dst[i] = DsFloat2Pod::from_f64(src[i]);
        i += 1;
    }
}

/// Convert a contiguous slice of double-single [`DsFloat2Pod`] pairs back to `f64`, using
/// ARM64 NEON 4-wide vector conversions when available.
#[inline]
fn convert_ds_to_f64_slice(src: &[DsFloat2Pod], dst: &mut [f64]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vaddq_f64, vcvt_f64_f32, vld2_f32, vst1q_f64};

        let src_ptr = src.as_ptr().cast::<f32>();
        let dst_ptr = dst.as_mut_ptr();

        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == src.len() == dst.len()`, `DsFloat2Pod` is two contiguous `f32`s.
            unsafe {
                let d0 = vld2_f32(src_ptr.add(i * 2));
                let d1 = vld2_f32(src_ptr.add(i * 2 + 4));

                let r0 = vaddq_f64(vcvt_f64_f32(d0.0), vcvt_f64_f32(d0.1));
                let r1 = vaddq_f64(vcvt_f64_f32(d1.0), vcvt_f64_f32(d1.1));

                vst1q_f64(dst_ptr.add(i), r0);
                vst1q_f64(dst_ptr.add(i + 2), r1);
            }
            i += 4;
        }
    }

    while i < n {
        dst[i] = src[i].to_f64();
        i += 1;
    }
}

#[inline]
fn convert_c64_to_dsc_slice(src: &[Complex<f64>], dst: &mut [DsComplex2]) {
    const _: () = {
        assert!(std::mem::size_of::<Complex<f64>>() == 2 * std::mem::size_of::<f64>());
        assert!(std::mem::align_of::<Complex<f64>>() == std::mem::align_of::<f64>());
        assert!(std::mem::size_of::<DsComplex2>() == 2 * std::mem::size_of::<DsFloat2Pod>());
        assert!(std::mem::align_of::<DsComplex2>() == std::mem::align_of::<DsFloat2Pod>());
    };

    debug_assert_eq!(src.len(), dst.len());

    // SAFETY: `Complex<f64>` is `#[repr(C)] { re: f64, im: f64 }` and `DsComplex2` is
    // `#[repr(C, align(8))] { re: [f32; 2], im: [f32; 2] }`, matching `[DsFloat2Pod; 2]`.
    let src_f64 = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f64>(), src.len() * 2) };
    let dst_ds = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<DsFloat2Pod>(), dst.len() * 2)
    };
    convert_f64_to_ds_slice(src_f64, dst_ds);
}

#[inline]
fn convert_dsc_to_c64_slice(src: &[DsComplex2], dst: &mut [Complex<f64>]) {
    debug_assert_eq!(src.len(), dst.len());

    // SAFETY: Same ABI-verified layout correspondence as `convert_c64_to_dsc_slice`.
    let src_ds =
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<DsFloat2Pod>(), src.len() * 2) };
    let dst_f64 =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f64>(), dst.len() * 2) };
    convert_ds_to_f64_slice(src_ds, dst_f64);
}

/// Minimum lane count at which host SoA packing/unpacking fans out across [`Executor`] lanes.
pub(super) const PARALLEL_PACK_MIN_LANES: usize = 64;

#[derive(Clone, Copy)]
pub(super) struct PackLayout {
    pub(super) precision: BatchedSparsePrecision,
    pub(super) use_coop_sram: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ChunkWindow {
    pub(super) start: usize,
    pub(super) len: usize,
}

#[derive(Clone, Copy)]
pub(super) struct ChunkPackSpec {
    pub(super) start: usize,
    pub(super) len: usize,
    pub(super) nnz: usize,
    pub(super) nr: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RhsUnpackLayout {
    pub(super) pack: PackLayout,
    pub(super) chunk_len: usize,
    pub(super) stride: usize,
    pub(super) nr: usize,
}

#[derive(Clone, Copy)]
pub(super) struct LuLaneLayout {
    pub(super) pack: PackLayout,
    pub(super) num_slots: usize,
    pub(super) stride: usize,
    pub(super) lane: usize,
}

#[derive(Clone, Copy)]
struct ChunkSplit {
    start_idx: usize,
    count: usize,
    stride_elems: usize,
    min_count: usize,
}

fn parallel_for_chunks<T, F>(
    exec: Executor<'_>,
    stack: &mut MemStack,
    dst: &mut [T],
    split: ChunkSplit,
    f: &F,
) where
    T: Send,
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if exec.lanes() > 1 && split.count >= split.min_count {
        let mid = split.count / 2;
        let (lo, hi) = dst.split_at_mut(mid * split.stride_elems);
        let lo_split = ChunkSplit {
            count: mid,
            ..split
        };
        let hi_split = ChunkSplit {
            start_idx: split.start_idx + mid,
            count: split.count - mid,
            ..split
        };

        exec.join(
            stack,
            |e, s| parallel_for_chunks(e, s, lo, lo_split, f),
            |e, s| parallel_for_chunks(e, s, hi, hi_split, f),
        );
        return;
    }

    f(split.start_idx, split.count, dst);
}

fn dispatch_lane_chunks<T, F>(
    exec: Executor<'_>,
    dst: &mut [T],
    count: usize,
    stride_elems: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    if exec.lanes() > 1 && count >= PARALLEL_PACK_MIN_LANES {
        let min_leaf = (count / (exec.lanes() * 2)).clamp(16, PARALLEL_PACK_MIN_LANES / 2);
        let split = ChunkSplit {
            start_idx: 0,
            count,
            stride_elems,
            min_count: min_leaf.max(2),
        };

        parallel_for_chunks(exec, MemStack::new(&mut []), dst, split, &f);
    } else {
        f(0, count, dst);
    }
}

fn dispatch_soa_groups<T, F>(
    exec: Executor<'_>,
    dst: &mut [T],
    lane_count: usize,
    elems_per_lane: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    let num_groups = lane_count.div_ceil(32);

    if exec.lanes() > 1 && lane_count >= PARALLEL_PACK_MIN_LANES && num_groups >= 2 {
        let min_groups = (num_groups / (exec.lanes() * 2)).max(2);
        let split = ChunkSplit {
            start_idx: 0,
            count: num_groups,
            stride_elems: elems_per_lane * 32,
            min_count: min_groups,
        };

        parallel_for_chunks(exec, MemStack::new(&mut []), dst, split, &f);
    } else {
        f(0, num_groups, dst);
    }
}

pub(super) fn pack_chunk_real<I: BatchSliceInput<f64>>(
    layout: PackLayout,
    input: &I,
    spec: ChunkPackSpec,
    slot: &mut MetalChunkSlot,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;
    let ChunkPackSpec {
        start: chunk_start,
        len: chunk_len,
        nnz,
        nr,
    } = spec;

    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                    dispatch_lane_chunks(exec, dst, chunk_len, nnz, |off, count, out| {
                        for local in 0..count {
                            let src = input.vals_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nnz..(local + 1) * nnz];
                            for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                                *d = v as f32;
                            }
                        }
                    });
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                    dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                        for local in 0..count {
                            let src = input.rhs_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nr..(local + 1) * nr];
                            for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                                *d = v as f32;
                            }
                        }
                    });
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                    dispatch_lane_chunks(exec, dst, chunk_len, nnz, |off, count, out| {
                        for local in 0..count {
                            let src = input.vals_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nnz..(local + 1) * nnz];
                            convert_f64_to_ds_slice(src, dst_lane);
                        }
                    });
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                    dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                        for local in 0..count {
                            let src = input.rhs_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nr..(local + 1) * nr];
                            convert_f64_to_ds_slice(src, dst_lane);
                        }
                    });
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total_vals = stride * nnz;
    let total_rhs = stride * nr;

    match precision {
        BatchedSparsePrecision::Fp32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                dispatch_soa_groups(exec, dst, chunk_len, nnz, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nnz * 32;

                        for j in 0..nnz {
                            let row_base = g_base + j * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] =
                                    input.vals_lane(chunk_start + g_start + sub)[j] as f32;
                            }
                        }
                    }
                });
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nr * 32;

                        for i in 0..nr {
                            let row_base = g_base + i * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] =
                                    input.rhs_lane(chunk_start + g_start + sub)[i] as f32;
                            }
                        }
                    }
                });
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                dispatch_soa_groups(exec, dst, chunk_len, nnz, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nnz * 32;

                        for j in 0..nnz {
                            let row_base = g_base + j * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = DsFloat2Pod::from_f64(
                                    input.vals_lane(chunk_start + g_start + sub)[j],
                                );
                            }
                        }
                    }
                });
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nr * 32;

                        for i in 0..nr {
                            let row_base = g_base + i * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = DsFloat2Pod::from_f64(
                                    input.rhs_lane(chunk_start + g_start + sub)[i],
                                );
                            }
                        }
                    }
                });
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

pub(super) fn pack_vals_real_contiguous(
    layout: PackLayout,
    values_batch: &[f64],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;

    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                dispatch_lane_chunks(exec, dst, batch_size, nnz, |off, count, out| {
                    let src = &values_batch[off * nnz..(off + count) * nnz];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = v as f32;
                    }
                });
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                dispatch_lane_chunks(exec, dst, batch_size, nnz, |off, count, out| {
                    let src = &values_batch[off * nnz..(off + count) * nnz];
                    convert_f64_to_ds_slice(src, out);
                });
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = batch_size.next_multiple_of(32);
    let total = stride * nnz;
    if total == 0 {
        return;
    }

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            dispatch_soa_groups(exec, dst, batch_size, nnz, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (batch_size - g_start).min(32);
                    let g_base = g_local * nnz * 32;

                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] = values_batch[(g_start + sub) * nnz + j] as f32;
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            dispatch_soa_groups(exec, dst, batch_size, nnz, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (batch_size - g_start).min(32);
                    let g_base = g_local * nnz * 32;

                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] =
                                DsFloat2Pod::from_f64(values_batch[(g_start + sub) * nnz + j]);
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

pub(super) fn pack_rhs_real_contiguous(
    layout: PackLayout,
    rhs_batch: &[f64],
    chunk: ChunkWindow,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;
    let ChunkWindow {
        start: chunk_start,
        len: chunk_len,
    } = chunk;

    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src_chunk = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                    let src = &src_chunk[off * nr..(off + count) * nr];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = v as f32;
                    }
                });
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                    let src = &src_chunk[off * nr..(off + count) * nr];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = DsFloat2Pod::from_f64(v);
                    }
                });
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total = stride * nr;
    if total == 0 {
        return;
    }

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g_local * nr * 32;

                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] =
                                rhs_batch[(chunk_start + g_start + sub) * nr + i] as f32;
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g_local * nr * 32;

                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] = DsFloat2Pod::from_f64(
                                rhs_batch[(chunk_start + g_start + sub) * nr + i],
                            );
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

pub(super) fn read_rhs_io_real(
    layout: PackLayout,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [f64],
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;

    if nr == 0 {
        return;
    }

    if use_coop_sram {
        let total = (local + 1) * nr;
        let base = local * nr;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = &rhs_io.as_slice::<f32>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = &rhs_io.as_slice::<DsFloat2Pod>(total)[base..base + nr];
                convert_ds_to_f64_slice(src, &mut dst[..nr]);
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
        return;
    }

    let total = stride * nr;
    let base = (local >> 5) * nr * 32 + (local & 31);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let src = rhs_io.as_slice::<f32>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = f64::from(src[base + i * 32]);
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let src = rhs_io.as_slice::<DsFloat2Pod>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_f64();
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[inline]
fn lane_ready_for_unpack(
    status: &[u32],
    lane_states: Option<&[VramLaneState]>,
    local: usize,
) -> bool {
    status[local] >= 1 && lane_states.is_none_or(|s| s[local] == VramLaneState::GpuFactored)
}

pub(super) fn unpack_rhs_chunk_real(
    rhs_layout: RhsUnpackLayout,
    rhs_io: &SharedMetalBuffer,
    status: &[u32],
    lane_states: Option<&[VramLaneState]>,
    out: OutputChunkMut<'_, f64>,
    exec: Executor<'_>,
) {
    let RhsUnpackLayout {
        pack: PackLayout {
            precision,
            use_coop_sram,
        },
        chunk_len,
        stride,
        nr,
    } = rhs_layout;

    if chunk_len == 0 || nr == 0 {
        return;
    }

    let total_elems = if use_coop_sram {
        chunk_len * nr
    } else {
        stride * nr
    };

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let src = rhs_io.as_slice::<f32>(total_elems);
            let unpack_one = |local: usize, dst: &mut [f64]| {
                if !lane_ready_for_unpack(status, lane_states, local) {
                    return;
                }

                if use_coop_sram {
                    let base = local * nr;
                    for (d, &v) in dst.iter_mut().zip(&src[base..base + nr]) {
                        *d = f64::from(v);
                    }
                } else {
                    let base = (local >> 5) * nr * 32 + (local & 31);
                    for (i, d) in dst.iter_mut().enumerate().take(nr) {
                        *d = f64::from(src[base + i * 32]);
                    }
                }
            };

            match out {
                OutputChunkMut::Contiguous { slice, nr: out_nr } => {
                    dispatch_lane_chunks(exec, slice, chunk_len, out_nr, |off, count, dst| {
                        for local in 0..count {
                            unpack_one(off + local, &mut dst[local * out_nr..(local + 1) * out_nr]);
                        }
                    });
                }
                OutputChunkMut::PerCircuit(vecs) => {
                    dispatch_lane_chunks(exec, vecs, chunk_len, 1, |off, count, dst| {
                        for (local, vec) in dst.iter_mut().enumerate().take(count) {
                            unpack_one(off + local, vec.as_mut_slice());
                        }
                    });
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let src = rhs_io.as_slice::<DsFloat2Pod>(total_elems);
            let unpack_one = |local: usize, dst: &mut [f64]| {
                if !lane_ready_for_unpack(status, lane_states, local) {
                    return;
                }

                if use_coop_sram {
                    let base = local * nr;
                    for (d, &v) in dst.iter_mut().zip(&src[base..base + nr]) {
                        *d = v.to_f64();
                    }
                } else {
                    let base = (local >> 5) * nr * 32 + (local & 31);
                    for (i, d) in dst.iter_mut().enumerate().take(nr) {
                        *d = src[base + i * 32].to_f64();
                    }
                }
            };

            match out {
                OutputChunkMut::Contiguous { slice, nr: out_nr } => {
                    dispatch_lane_chunks(exec, slice, chunk_len, out_nr, |off, count, dst| {
                        for local in 0..count {
                            unpack_one(off + local, &mut dst[local * out_nr..(local + 1) * out_nr]);
                        }
                    });
                }
                OutputChunkMut::PerCircuit(vecs) => {
                    dispatch_lane_chunks(exec, vecs, chunk_len, 1, |off, count, dst| {
                        for (local, vec) in dst.iter_mut().enumerate().take(count) {
                            unpack_one(off + local, vec.as_mut_slice());
                        }
                    });
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

pub(super) fn read_lu_lane_real(
    lu_layout: LuLaneLayout,
    slots_buf: &SharedMetalBuffer,
    diag_slots: &[u32],
    dst: &mut [f64],
) {
    let LuLaneLayout {
        pack: PackLayout {
            precision,
            use_coop_sram,
        },
        num_slots,
        stride,
        lane,
    } = lu_layout;

    if use_coop_sram {
        let total = (lane + 1) * num_slots;
        let base = lane * num_slots;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = &slots_buf.as_slice::<f32>(total)[base..base + num_slots];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f64::from(v);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = &slots_buf.as_slice::<DsFloat2Pod>(total)[base..base + num_slots];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_f64();
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
    } else {
        let total = num_slots * stride;
        let base = (lane >> 5) * num_slots * 32 + (lane & 31);

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let src = slots_buf.as_slice::<f32>(total);
                for (s, d) in dst.iter_mut().enumerate().take(num_slots) {
                    *d = f64::from(src[base + s * 32]);
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let src = slots_buf.as_slice::<DsFloat2Pod>(total);
                for (s, d) in dst.iter_mut().enumerate().take(num_slots) {
                    *d = src[base + s * 32].to_f64();
                }
            }
            BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
                unreachable!("real precision expected");
            }
        }
    }

    // GPU stores reciprocal pivots `1 / U[k, k]` at `diag_slots[k]` for division-free solves;
    // restore `U[k, k]` for CPU `BatchRefactorTape::solve_pivoted_single` iterative refinement.
    for &d in diag_slots {
        let di = d as usize;
        dst[di] = 1.0 / dst[di];
    }
}

pub(super) fn pack_chunk_complex<I: BatchSliceInput<Complex<f64>>>(
    layout: PackLayout,
    input: &I,
    spec: ChunkPackSpec,
    slot: &mut MetalChunkSlot,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;
    let ChunkPackSpec {
        start: chunk_start,
        len: chunk_len,
        nnz,
        nr,
    } = spec;

    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                    dispatch_lane_chunks(exec, dst, chunk_len, nnz, |off, count, out| {
                        for local in 0..count {
                            let src = input.vals_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nnz..(local + 1) * nnz];
                            for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                                *d = Complex32Pod::from_complex64(v);
                            }
                        }
                    });
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                    dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                        for local in 0..count {
                            let src = input.rhs_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nr..(local + 1) * nr];
                            for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                                *d = Complex32Pod::from_complex64(v);
                            }
                        }
                    });
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                    dispatch_lane_chunks(exec, dst, chunk_len, nnz, |off, count, out| {
                        for local in 0..count {
                            let src = input.vals_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nnz..(local + 1) * nnz];
                            convert_c64_to_dsc_slice(src, dst_lane);
                        }
                    });
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                    dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                        for local in 0..count {
                            let src = input.rhs_lane(chunk_start + off + local);
                            let dst_lane = &mut out[local * nr..(local + 1) * nr];
                            convert_c64_to_dsc_slice(src, dst_lane);
                        }
                    });
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total_vals = stride * nnz;
    let total_rhs = stride * nr;

    match precision {
        BatchedSparsePrecision::Complex32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                dispatch_soa_groups(exec, dst, chunk_len, nnz, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nnz * 32;

                        for j in 0..nnz {
                            let row_base = g_base + j * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = Complex32Pod::from_complex64(
                                    input.vals_lane(chunk_start + g_start + sub)[j],
                                );
                            }
                        }
                    }
                });
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nr * 32;

                        for i in 0..nr {
                            let row_base = g_base + i * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = Complex32Pod::from_complex64(
                                    input.rhs_lane(chunk_start + g_start + sub)[i],
                                );
                            }
                        }
                    }
                });
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                dispatch_soa_groups(exec, dst, chunk_len, nnz, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nnz * 32;

                        for j in 0..nnz {
                            let row_base = g_base + j * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = dsc_from_c64_fast(
                                    input.vals_lane(chunk_start + g_start + sub)[j],
                                );
                            }
                        }
                    }
                });
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                    for g_local in 0..g_count {
                        let g = g_off + g_local;
                        let g_start = g * 32;
                        let sub_len = (chunk_len - g_start).min(32);
                        let g_base = g_local * nr * 32;

                        for i in 0..nr {
                            let row_base = g_base + i * 32;
                            for sub in 0..sub_len {
                                out[row_base + sub] = dsc_from_c64_fast(
                                    input.rhs_lane(chunk_start + g_start + sub)[i],
                                );
                            }
                        }
                    }
                });
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn pack_vals_complex_contiguous(
    layout: PackLayout,
    values_batch: &[Complex<f64>],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;

    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                dispatch_lane_chunks(exec, dst, batch_size, nnz, |off, count, out| {
                    let src = &values_batch[off * nnz..(off + count) * nnz];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = Complex32Pod::from_complex64(v);
                    }
                });
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                dispatch_lane_chunks(exec, dst, batch_size, nnz, |off, count, out| {
                    let src = &values_batch[off * nnz..(off + count) * nnz];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = dsc_from_c64_fast(v);
                    }
                });
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = batch_size.next_multiple_of(32);
    let total = stride * nnz;
    if total == 0 {
        return;
    }

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            dispatch_soa_groups(exec, dst, batch_size, nnz, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (batch_size - g_start).min(32);
                    let g_base = g_local * nnz * 32;

                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] = Complex32Pod::from_complex64(
                                values_batch[(g_start + sub) * nnz + j],
                            );
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            dispatch_soa_groups(exec, dst, batch_size, nnz, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (batch_size - g_start).min(32);
                    let g_base = g_local * nnz * 32;

                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] =
                                dsc_from_c64_fast(values_batch[(g_start + sub) * nnz + j]);
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn pack_rhs_complex_contiguous(
    layout: PackLayout,
    rhs_batch: &[Complex<f64>],
    chunk: ChunkWindow,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
    exec: Executor<'_>,
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;
    let ChunkWindow {
        start: chunk_start,
        len: chunk_len,
    } = chunk;

    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src_chunk = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                    let src = &src_chunk[off * nr..(off + count) * nr];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = Complex32Pod::from_complex64(v);
                    }
                });
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                dispatch_lane_chunks(exec, dst, chunk_len, nr, |off, count, out| {
                    let src = &src_chunk[off * nr..(off + count) * nr];
                    for (d, &v) in out.iter_mut().zip(src.iter()) {
                        *d = dsc_from_c64_fast(v);
                    }
                });
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let stride = chunk_len.next_multiple_of(32);
    let total = stride * nr;
    if total == 0 {
        return;
    }

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g_local * nr * 32;

                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] = Complex32Pod::from_complex64(
                                rhs_batch[(chunk_start + g_start + sub) * nr + i],
                            );
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            dispatch_soa_groups(exec, dst, chunk_len, nr, |g_off, g_count, out| {
                for g_local in 0..g_count {
                    let g = g_off + g_local;
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g_local * nr * 32;

                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            out[row_base + sub] = dsc_from_c64_fast(
                                rhs_batch[(chunk_start + g_start + sub) * nr + i],
                            );
                        }
                    }
                }
            });
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn read_rhs_io_complex(
    layout: PackLayout,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [Complex<f64>],
) {
    let PackLayout {
        precision,
        use_coop_sram,
    } = layout;

    if nr == 0 {
        return;
    }

    if use_coop_sram {
        let total = (local + 1) * nr;
        let base = local * nr;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = &rhs_io.as_slice::<Complex32Pod>(total)[base..base + nr];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_complex64();
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = &rhs_io.as_slice::<DsComplex2>(total)[base..base + nr];
                convert_dsc_to_c64_slice(src, &mut dst[..nr]);
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
        return;
    }

    let total = stride * nr;
    let base = (local >> 5) * nr * 32 + (local & 31);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let src = rhs_io.as_slice::<Complex32Pod>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_complex64();
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let src = rhs_io.as_slice::<DsComplex2>(total);
            for (i, d) in dst.iter_mut().enumerate().take(nr) {
                *d = src[base + i * 32].to_complex64();
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn unpack_rhs_chunk_complex(
    rhs_layout: RhsUnpackLayout,
    rhs_io: &SharedMetalBuffer,
    status: &[u32],
    lane_states: Option<&[VramLaneState]>,
    out: OutputChunkMut<'_, Complex<f64>>,
    exec: Executor<'_>,
) {
    let RhsUnpackLayout {
        pack: PackLayout {
            precision,
            use_coop_sram,
        },
        chunk_len,
        stride,
        nr,
    } = rhs_layout;

    if chunk_len == 0 || nr == 0 {
        return;
    }

    let total_elems = if use_coop_sram {
        chunk_len * nr
    } else {
        stride * nr
    };

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let src = rhs_io.as_slice::<Complex32Pod>(total_elems);
            let unpack_one = |local: usize, dst: &mut [Complex<f64>]| {
                if !lane_ready_for_unpack(status, lane_states, local) {
                    return;
                }

                if use_coop_sram {
                    let base = local * nr;
                    for (d, &v) in dst.iter_mut().zip(&src[base..base + nr]) {
                        *d = v.to_complex64();
                    }
                } else {
                    let base = (local >> 5) * nr * 32 + (local & 31);
                    for (i, d) in dst.iter_mut().enumerate().take(nr) {
                        *d = src[base + i * 32].to_complex64();
                    }
                }
            };

            match out {
                OutputChunkMut::Contiguous { slice, nr: out_nr } => {
                    dispatch_lane_chunks(exec, slice, chunk_len, out_nr, |off, count, dst| {
                        for local in 0..count {
                            unpack_one(off + local, &mut dst[local * out_nr..(local + 1) * out_nr]);
                        }
                    });
                }
                OutputChunkMut::PerCircuit(vecs) => {
                    dispatch_lane_chunks(exec, vecs, chunk_len, 1, |off, count, dst| {
                        for (local, vec) in dst.iter_mut().enumerate().take(count) {
                            unpack_one(off + local, vec.as_mut_slice());
                        }
                    });
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let src = rhs_io.as_slice::<DsComplex2>(total_elems);
            let unpack_one = |local: usize, dst: &mut [Complex<f64>]| {
                if !lane_ready_for_unpack(status, lane_states, local) {
                    return;
                }

                if use_coop_sram {
                    let base = local * nr;
                    for (d, &v) in dst.iter_mut().zip(&src[base..base + nr]) {
                        *d = v.to_complex64();
                    }
                } else {
                    let base = (local >> 5) * nr * 32 + (local & 31);
                    for (i, d) in dst.iter_mut().enumerate().take(nr) {
                        *d = src[base + i * 32].to_complex64();
                    }
                }
            };

            match out {
                OutputChunkMut::Contiguous { slice, nr: out_nr } => {
                    dispatch_lane_chunks(exec, slice, chunk_len, out_nr, |off, count, dst| {
                        for local in 0..count {
                            unpack_one(off + local, &mut dst[local * out_nr..(local + 1) * out_nr]);
                        }
                    });
                }
                OutputChunkMut::PerCircuit(vecs) => {
                    dispatch_lane_chunks(exec, vecs, chunk_len, 1, |off, count, dst| {
                        for (local, vec) in dst.iter_mut().enumerate().take(count) {
                            unpack_one(off + local, vec.as_mut_slice());
                        }
                    });
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn read_lu_lane_complex(
    lu_layout: LuLaneLayout,
    slots_buf: &SharedMetalBuffer,
    diag_slots: &[u32],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    let LuLaneLayout {
        pack: PackLayout {
            precision,
            use_coop_sram,
        },
        num_slots,
        stride,
        lane,
    } = lu_layout;

    if use_coop_sram {
        let total = (lane + 1) * num_slots;
        let base = lane * num_slots;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = &slots_buf.as_slice::<Complex32Pod>(total)[base..base + num_slots];
                for (s, &v) in src.iter().enumerate() {
                    let c = v.to_complex64();
                    dst_re[s] = c.re;
                    dst_im[s] = c.im;
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = &slots_buf.as_slice::<DsComplex2>(total)[base..base + num_slots];
                for (s, &v) in src.iter().enumerate() {
                    let c = v.to_complex64();
                    dst_re[s] = c.re;
                    dst_im[s] = c.im;
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
    } else {
        let total = num_slots * stride;
        let base = (lane >> 5) * num_slots * 32 + (lane & 31);

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let src = slots_buf.as_slice::<Complex32Pod>(total);
                for s in 0..num_slots {
                    let v = src[base + s * 32].to_complex64();
                    dst_re[s] = v.re;
                    dst_im[s] = v.im;
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let src = slots_buf.as_slice::<DsComplex2>(total);
                for s in 0..num_slots {
                    let v = src[base + s * 32].to_complex64();
                    dst_re[s] = v.re;
                    dst_im[s] = v.im;
                }
            }
            BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
                unreachable!("complex precision expected");
            }
        }
    }

    for &d in diag_slots {
        let di = d as usize;
        let inv = Complex::new(dst_re[di], dst_im[di]);
        let diag = Complex::<f64>::ONE / inv;
        dst_re[di] = diag.re;
        dst_im[di] = diag.im;
    }
}
