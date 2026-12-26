//! Host↔GPU Structure-of-Arrays (SoA) packing and unpacking kernels for
//! [`super::MetalBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::SharedMetalBuffer;
use gemmstone_core::Complex;

use crate::batched_dense_lu::{Complex32Pod, DsComplex2};

use super::schedule::{DsFloat2Pod, MetalChunkSlot, dsc_from_c64_fast};
use super::{BatchSliceInput, BatchedSparsePrecision};

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_chunk_real<I: BatchSliceInput<f64>>(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    nr: usize,
    slot: &mut MetalChunkSlot,
) {
    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Fp32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = v as f32;
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = v as f32;
                        }
                    }
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = DsFloat2Pod::from_f64(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = DsFloat2Pod::from_f64(v);
                        }
                    }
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
    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<f32>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                input.vals_lane(chunk_start + g_start + sub)[j] as f32;
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<f32>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                input.rhs_lane(chunk_start + g_start + sub)[i] as f32;
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsFloat2Pod>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = DsFloat2Pod::from_f64(
                                input.vals_lane(chunk_start + g_start + sub)[j],
                            );
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsFloat2Pod>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = DsFloat2Pod::from_f64(
                                input.rhs_lane(chunk_start + g_start + sub)[i],
                            );
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

pub(super) fn pack_vals_real_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    values_batch: &[f64],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = v as f32;
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = DsFloat2Pod::from_f64(v);
                }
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

    let num_groups = batch_size.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = values_batch[(g_start + sub) * nnz + j] as f32;
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            DsFloat2Pod::from_f64(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_rhs_real_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_batch: &[f64],
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Fp32 => {
                let dst = dst_buf.as_mut_slice::<f32>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v as f32;
                }
            }
            BatchedSparsePrecision::DoubleSingle => {
                let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = DsFloat2Pod::from_f64(v);
                }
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

    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Fp32 => {
            let dst = dst_buf.as_mut_slice::<f32>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            rhs_batch[(chunk_start + g_start + sub) * nr + i] as f32;
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingle => {
            let dst = dst_buf.as_mut_slice::<DsFloat2Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = DsFloat2Pod::from_f64(
                            rhs_batch[(chunk_start + g_start + sub) * nr + i],
                        );
                    }
                }
            }
        }
        BatchedSparsePrecision::Complex32 | BatchedSparsePrecision::DoubleSingleComplex => {
            unreachable!("real precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_rhs_io_real(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [f64],
) {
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
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_f64();
                }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn read_lu_lane_real(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    slots_buf: &SharedMetalBuffer,
    num_slots: usize,
    stride: usize,
    lane: usize,
    diag_slots: &[u32],
    dst: &mut [f64],
) {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_chunk_complex<I: BatchSliceInput<Complex<f64>>>(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    nr: usize,
    slot: &mut MetalChunkSlot,
) {
    if use_coop_sram {
        let total_vals = chunk_len * nnz;
        let total_rhs = chunk_len * nr;

        match precision {
            BatchedSparsePrecision::Complex32 => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = Complex32Pod::from_complex64(v);
                        }
                    }
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                if total_vals > 0 {
                    let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                    for local in 0..chunk_len {
                        let src = input.vals_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nnz..(local + 1) * nnz];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = dsc_from_c64_fast(v);
                        }
                    }
                }

                if total_rhs > 0 {
                    let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                    for local in 0..chunk_len {
                        let src = input.rhs_lane(chunk_start + local);
                        let dst_lane = &mut dst[local * nr..(local + 1) * nr];
                        for (d, &v) in dst_lane.iter_mut().zip(src.iter()) {
                            *d = dsc_from_c64_fast(v);
                        }
                    }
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
    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<Complex32Pod>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = Complex32Pod::from_complex64(
                                input.vals_lane(chunk_start + g_start + sub)[j],
                            );
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<Complex32Pod>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] = Complex32Pod::from_complex64(
                                input.rhs_lane(chunk_start + g_start + sub)[i],
                            );
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            if total_vals > 0 {
                let dst = slot.vals_in.as_mut_slice::<DsComplex2>(total_vals);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nnz * 32;
                    for j in 0..nnz {
                        let row_base = g_base + j * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                dsc_from_c64_fast(input.vals_lane(chunk_start + g_start + sub)[j]);
                        }
                    }
                }
            }

            if total_rhs > 0 {
                let dst = slot.rhs_io.as_mut_slice::<DsComplex2>(total_rhs);
                for g in 0..num_groups {
                    let g_start = g * 32;
                    let sub_len = (chunk_len - g_start).min(32);
                    let g_base = g * nr * 32;
                    for i in 0..nr {
                        let row_base = g_base + i * 32;
                        for sub in 0..sub_len {
                            dst[row_base + sub] =
                                dsc_from_c64_fast(input.rhs_lane(chunk_start + g_start + sub)[i]);
                        }
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

pub(super) fn pack_vals_complex_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    values_batch: &[Complex<f64>],
    batch_size: usize,
    nnz: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = batch_size * nnz;
        if total == 0 {
            return;
        }

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = Complex32Pod::from_complex64(v);
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                for (d, &v) in dst.iter_mut().zip(values_batch.iter()) {
                    *d = dsc_from_c64_fast(v);
                }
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

    let num_groups = batch_size.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            Complex32Pod::from_complex64(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (batch_size - g_start).min(32);
                let g_base = g * nnz * 32;
                for j in 0..nnz {
                    let row_base = g_base + j * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            dsc_from_c64_fast(values_batch[(g_start + sub) * nnz + j]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_rhs_complex_contiguous(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_batch: &[Complex<f64>],
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    dst_buf: &mut SharedMetalBuffer,
) {
    if use_coop_sram {
        let total = chunk_len * nr;
        if total == 0 {
            return;
        }
        let src = &rhs_batch[chunk_start * nr..(chunk_start + chunk_len) * nr];

        match precision {
            BatchedSparsePrecision::Complex32 => {
                let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = Complex32Pod::from_complex64(v);
                }
            }
            BatchedSparsePrecision::DoubleSingleComplex => {
                let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = dsc_from_c64_fast(v);
                }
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

    let num_groups = chunk_len.div_ceil(32);

    match precision {
        BatchedSparsePrecision::Complex32 => {
            let dst = dst_buf.as_mut_slice::<Complex32Pod>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] = Complex32Pod::from_complex64(
                            rhs_batch[(chunk_start + g_start + sub) * nr + i],
                        );
                    }
                }
            }
        }
        BatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_buf.as_mut_slice::<DsComplex2>(total);
            for g in 0..num_groups {
                let g_start = g * 32;
                let sub_len = (chunk_len - g_start).min(32);
                let g_base = g * nr * 32;
                for i in 0..nr {
                    let row_base = g_base + i * 32;
                    for sub in 0..sub_len {
                        dst[row_base + sub] =
                            dsc_from_c64_fast(rhs_batch[(chunk_start + g_start + sub) * nr + i]);
                    }
                }
            }
        }
        BatchedSparsePrecision::Fp32 | BatchedSparsePrecision::DoubleSingle => {
            unreachable!("complex precision expected");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_rhs_io_complex(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    rhs_io: &SharedMetalBuffer,
    local: usize,
    stride: usize,
    nr: usize,
    dst: &mut [Complex<f64>],
) {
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
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = v.to_complex64();
                }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn read_lu_lane_complex(
    precision: BatchedSparsePrecision,
    use_coop_sram: bool,
    slots_buf: &SharedMetalBuffer,
    num_slots: usize,
    stride: usize,
    lane: usize,
    diag_slots: &[u32],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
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
