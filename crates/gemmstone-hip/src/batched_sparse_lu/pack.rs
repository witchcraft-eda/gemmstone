//! Coalesced SoA host <-> page-locked [`cauldrun_hip::PinnedHostBuffer`] packing and unpacking
//! routines across `Fp32`, `DoubleSingle`, `Fp64`, `Complex32`, `DoubleSingleComplex`, and
//! `Complex64` for [`super::HipBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{PinnedHostBuffer, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds};
use gemmstone_core::{Complex64, Executor};

use super::polish::{SparseHostState, VramLaneState};
use super::types::{BatchSliceInput, HipBatchedSparsePrecision};

/// Internal scalar adapter unifying real (`f64`) and complex (`Complex64`) GPU pipelines without
/// duplicating triple-stream `HipFlight` or `HipGraphExec` orchestration logic.
pub(super) trait GpuBatchScalar: Copy {
    const IS_COMPLEX: bool;
    const ZERO_VAL: Self;

    fn pack_vals<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nnz: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    );

    fn pack_rhs<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nr: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    );

    fn unpack_lane_rhs(
        precision: HipBatchedSparsePrecision,
        src_pin: &PinnedHostBuffer,
        local: usize,
        nr: usize,
        work_stride: usize,
        dst: &mut [Self],
    );

    #[allow(clippy::too_many_arguments)]
    fn verify_and_polish_gpu_lane(
        host: &mut SparseHostState,
        precision: HipBatchedSparsePrecision,
        vals_lane: &[Self],
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        nrhs: usize,
        slots_pin: Option<&PinnedHostBuffer>,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64);

    fn cpu_solve_lane(
        host: &mut SparseHostState,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64);

    fn factor_cpu_fallback_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        exec: Executor<'_>,
    ) -> VramLaneState;

    fn solve_vram_cpu_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64);

    fn take_vram_vals(host: &mut SparseHostState) -> Vec<Self>;

    fn restore_vram_vals(host: &mut SparseHostState, vals: Vec<Self>);
}

impl GpuBatchScalar for f64 {
    const IS_COMPLEX: bool = false;
    const ZERO_VAL: Self = 0.0;

    fn pack_vals<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nnz: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    ) {
        pack_chunk_vals_real(
            precision,
            input,
            chunk_start,
            chunk_len,
            nnz,
            work_stride,
            dst_pin,
        );
    }

    fn pack_rhs<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nr: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    ) {
        pack_chunk_rhs_real(
            precision,
            input,
            chunk_start,
            chunk_len,
            nr,
            work_stride,
            dst_pin,
        );
    }

    fn unpack_lane_rhs(
        precision: HipBatchedSparsePrecision,
        src_pin: &PinnedHostBuffer,
        local: usize,
        nr: usize,
        work_stride: usize,
        dst: &mut [Self],
    ) {
        unpack_lane_rhs_real(precision, src_pin, local, nr, work_stride, dst);
    }

    fn verify_and_polish_gpu_lane(
        host: &mut SparseHostState,
        precision: HipBatchedSparsePrecision,
        vals_lane: &[Self],
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        nrhs: usize,
        slots_pin: Option<&PinnedHostBuffer>,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64) {
        host.verify_and_polish_gpu_lane_real(
            precision,
            vals_lane,
            rhs_lane,
            x_lane,
            nrhs,
            slots_pin,
            slot_stride,
            slot_lane,
        )
    }

    fn cpu_solve_lane(
        host: &mut SparseHostState,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        host.cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn factor_cpu_fallback_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        exec: Executor<'_>,
    ) -> VramLaneState {
        host.factor_cpu_fallback_lane_real(lane, vals_lane, exec)
    }

    fn solve_vram_cpu_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        host.solve_vram_cpu_lane_real(lane, vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn take_vram_vals(host: &mut SparseHostState) -> Vec<Self> {
        std::mem::take(&mut host.vram_values_f64)
    }

    fn restore_vram_vals(host: &mut SparseHostState, vals: Vec<Self>) {
        host.vram_values_f64 = vals;
    }
}

impl GpuBatchScalar for Complex64 {
    const IS_COMPLEX: bool = true;
    const ZERO_VAL: Self = Complex64::ZERO;

    fn pack_vals<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nnz: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    ) {
        pack_chunk_vals_complex(
            precision,
            input,
            chunk_start,
            chunk_len,
            nnz,
            work_stride,
            dst_pin,
        );
    }

    fn pack_rhs<I: BatchSliceInput<Self>>(
        precision: HipBatchedSparsePrecision,
        input: &I,
        chunk_start: usize,
        chunk_len: usize,
        nr: usize,
        work_stride: usize,
        dst_pin: &mut PinnedHostBuffer,
    ) {
        pack_chunk_rhs_complex(
            precision,
            input,
            chunk_start,
            chunk_len,
            nr,
            work_stride,
            dst_pin,
        );
    }

    fn unpack_lane_rhs(
        precision: HipBatchedSparsePrecision,
        src_pin: &PinnedHostBuffer,
        local: usize,
        nr: usize,
        work_stride: usize,
        dst: &mut [Self],
    ) {
        unpack_lane_rhs_complex(precision, src_pin, local, nr, work_stride, dst);
    }

    fn verify_and_polish_gpu_lane(
        host: &mut SparseHostState,
        precision: HipBatchedSparsePrecision,
        vals_lane: &[Self],
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        nrhs: usize,
        slots_pin: Option<&PinnedHostBuffer>,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64) {
        host.verify_and_polish_gpu_lane_complex(
            precision,
            vals_lane,
            rhs_lane,
            x_lane,
            nrhs,
            slots_pin,
            slot_stride,
            slot_lane,
        )
    }

    fn cpu_solve_lane(
        host: &mut SparseHostState,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        host.cpu_solve_lane_complex(vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn factor_cpu_fallback_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        exec: Executor<'_>,
    ) -> VramLaneState {
        host.factor_cpu_fallback_lane_complex(lane, vals_lane, exec)
    }

    fn solve_vram_cpu_lane(
        host: &mut SparseHostState,
        lane: usize,
        vals_lane: &[Self],
        nrhs: usize,
        rhs_lane: &[Self],
        x_lane: &mut [Self],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        host.solve_vram_cpu_lane_complex(lane, vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn take_vram_vals(host: &mut SparseHostState) -> Vec<Self> {
        std::mem::take(&mut host.vram_values_c64)
    }

    fn restore_vram_vals(host: &mut SparseHostState, vals: Vec<Self>) {
        host.vram_values_c64 = vals;
    }
}

pub(super) fn pack_chunk_vals_real<I: BatchSliceInput<f64>>(
    precision: HipBatchedSparsePrecision,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    work_stride: usize,
    dst_pin: &mut PinnedHostBuffer,
) {
    if nnz == 0 || chunk_len == 0 {
        return;
    }

    match precision {
        HipBatchedSparsePrecision::Fp32 => {
            let dst = dst_pin.as_mut_slice::<f32>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, &v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = v as f32;
                }
            }
        }
        HipBatchedSparsePrecision::DoubleSingle => {
            let dst = dst_pin.as_mut_slice::<[f32; 2]>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, &v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = f64_to_ds(v);
                }
            }
        }
        HipBatchedSparsePrecision::Fp64 => {
            let dst = dst_pin.as_mut_slice::<f64>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, &v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = v;
                }
            }
        }
        _ => unreachable!("real precision required"),
    }
}

pub(super) fn pack_chunk_rhs_real<I: BatchSliceInput<f64>>(
    precision: HipBatchedSparsePrecision,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    work_stride: usize,
    dst_pin: &mut PinnedHostBuffer,
) {
    if nr == 0 || chunk_len == 0 {
        return;
    }

    match precision {
        HipBatchedSparsePrecision::Fp32 => {
            let dst = dst_pin.as_mut_slice::<f32>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, &v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = v as f32;
                }
            }
        }
        HipBatchedSparsePrecision::DoubleSingle => {
            let dst = dst_pin.as_mut_slice::<[f32; 2]>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, &v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = f64_to_ds(v);
                }
            }
        }
        HipBatchedSparsePrecision::Fp64 => {
            let dst = dst_pin.as_mut_slice::<f64>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, &v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = v;
                }
            }
        }
        _ => unreachable!("real precision required"),
    }
}

pub(super) fn unpack_lane_rhs_real(
    precision: HipBatchedSparsePrecision,
    src_pin: &PinnedHostBuffer,
    local: usize,
    nr: usize,
    work_stride: usize,
    dst: &mut [f64],
) {
    match precision {
        HipBatchedSparsePrecision::Fp32 => {
            let src = src_pin.as_slice::<f32>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                *out = f64::from(src[idx * work_stride + local]);
            }
        }
        HipBatchedSparsePrecision::DoubleSingle => {
            let src = src_pin.as_slice::<[f32; 2]>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                *out = ds_to_f64(src[idx * work_stride + local]);
            }
        }
        HipBatchedSparsePrecision::Fp64 => {
            let src = src_pin.as_slice::<f64>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                *out = src[idx * work_stride + local];
            }
        }
        _ => unreachable!("real precision required"),
    }
}

pub(super) fn read_lu_lane_real_pinned(
    precision: HipBatchedSparsePrecision,
    slots_pin: &PinnedHostBuffer,
    num_slots: usize,
    slot_stride: usize,
    slot_lane: usize,
    diag_slots: &[u32],
    lu_out: &mut [f64],
) {
    match precision {
        HipBatchedSparsePrecision::Fp32 => {
            let src = slots_pin.as_slice::<f32>(num_slots * slot_stride);

            for (s, out) in lu_out.iter_mut().enumerate().take(num_slots) {
                *out = f64::from(src[s * slot_stride + slot_lane]);
            }
        }
        HipBatchedSparsePrecision::DoubleSingle => {
            let src = slots_pin.as_slice::<[f32; 2]>(num_slots * slot_stride);

            for (s, out) in lu_out.iter_mut().enumerate().take(num_slots) {
                *out = ds_to_f64(src[s * slot_stride + slot_lane]);
            }
        }
        HipBatchedSparsePrecision::Fp64 => {
            let src = slots_pin.as_slice::<f64>(num_slots * slot_stride);

            for (s, out) in lu_out.iter_mut().enumerate().take(num_slots) {
                *out = src[s * slot_stride + slot_lane];
            }
        }
        _ => unreachable!("real precision required"),
    }

    // GPU stores reciprocal pivots `1 / U[k, k]` in `diag_slots`; invert back for host IR solves.
    for &d in diag_slots {
        let di = d as usize;
        lu_out[di] = 1.0 / lu_out[di];
    }
}

pub(super) fn pack_chunk_vals_complex<I: BatchSliceInput<Complex64>>(
    precision: HipBatchedSparsePrecision,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nnz: usize,
    work_stride: usize,
    dst_pin: &mut PinnedHostBuffer,
) {
    if nnz == 0 || chunk_len == 0 {
        return;
    }

    match precision {
        HipBatchedSparsePrecision::Complex32 => {
            let dst = dst_pin.as_mut_slice::<[f32; 2]>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = [v.re as f32, v.im as f32];
                }
            }
        }
        HipBatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_pin.as_mut_slice::<[f32; 4]>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = c64_to_dsc(v.re, v.im);
                }
            }
        }
        HipBatchedSparsePrecision::Complex64 => {
            let dst = dst_pin.as_mut_slice::<[f64; 2]>(nnz * work_stride);

            for local in 0..chunk_len {
                let src = input.vals_lane(chunk_start + local);

                for (j, v) in src.iter().enumerate() {
                    dst[j * work_stride + local] = [v.re, v.im];
                }
            }
        }
        _ => unreachable!("complex precision required"),
    }
}

pub(super) fn pack_chunk_rhs_complex<I: BatchSliceInput<Complex64>>(
    precision: HipBatchedSparsePrecision,
    input: &I,
    chunk_start: usize,
    chunk_len: usize,
    nr: usize,
    work_stride: usize,
    dst_pin: &mut PinnedHostBuffer,
) {
    if nr == 0 || chunk_len == 0 {
        return;
    }

    match precision {
        HipBatchedSparsePrecision::Complex32 => {
            let dst = dst_pin.as_mut_slice::<[f32; 2]>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = [v.re as f32, v.im as f32];
                }
            }
        }
        HipBatchedSparsePrecision::DoubleSingleComplex => {
            let dst = dst_pin.as_mut_slice::<[f32; 4]>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = c64_to_dsc(v.re, v.im);
                }
            }
        }
        HipBatchedSparsePrecision::Complex64 => {
            let dst = dst_pin.as_mut_slice::<[f64; 2]>(nr * work_stride);

            for local in 0..chunk_len {
                let src = input.rhs_lane(chunk_start + local);

                for (idx, v) in src.iter().enumerate() {
                    dst[idx * work_stride + local] = [v.re, v.im];
                }
            }
        }
        _ => unreachable!("complex precision required"),
    }
}

pub(super) fn unpack_lane_rhs_complex(
    precision: HipBatchedSparsePrecision,
    src_pin: &PinnedHostBuffer,
    local: usize,
    nr: usize,
    work_stride: usize,
    dst: &mut [Complex64],
) {
    match precision {
        HipBatchedSparsePrecision::Complex32 => {
            let src = src_pin.as_slice::<[f32; 2]>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                let v = src[idx * work_stride + local];
                *out = Complex64::new(f64::from(v[0]), f64::from(v[1]));
            }
        }
        HipBatchedSparsePrecision::DoubleSingleComplex => {
            let src = src_pin.as_slice::<[f32; 4]>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                let (re, im) = dsc_to_c64(src[idx * work_stride + local]);
                *out = Complex64::new(re, im);
            }
        }
        HipBatchedSparsePrecision::Complex64 => {
            let src = src_pin.as_slice::<[f64; 2]>(nr * work_stride);

            for (idx, out) in dst.iter_mut().enumerate().take(nr) {
                let v = src[idx * work_stride + local];
                *out = Complex64::new(v[0], v[1]);
            }
        }
        _ => unreachable!("complex precision required"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_lu_lane_complex_pinned(
    precision: HipBatchedSparsePrecision,
    slots_pin: &PinnedHostBuffer,
    num_slots: usize,
    slot_stride: usize,
    slot_lane: usize,
    diag_slots: &[u32],
    lu_re_out: &mut [f64],
    lu_im_out: &mut [f64],
) {
    match precision {
        HipBatchedSparsePrecision::Complex32 => {
            let src = slots_pin.as_slice::<[f32; 2]>(num_slots * slot_stride);

            for s in 0..num_slots {
                let v = src[s * slot_stride + slot_lane];
                lu_re_out[s] = f64::from(v[0]);
                lu_im_out[s] = f64::from(v[1]);
            }
        }
        HipBatchedSparsePrecision::DoubleSingleComplex => {
            let src = slots_pin.as_slice::<[f32; 4]>(num_slots * slot_stride);

            for s in 0..num_slots {
                let (re, im) = dsc_to_c64(src[s * slot_stride + slot_lane]);
                lu_re_out[s] = re;
                lu_im_out[s] = im;
            }
        }
        HipBatchedSparsePrecision::Complex64 => {
            let src = slots_pin.as_slice::<[f64; 2]>(num_slots * slot_stride);

            for s in 0..num_slots {
                let v = src[s * slot_stride + slot_lane];
                lu_re_out[s] = v[0];
                lu_im_out[s] = v[1];
            }
        }
        _ => unreachable!("complex precision required"),
    }

    for &d in diag_slots {
        let di = d as usize;
        let inv_d = Complex64::new(lu_re_out[di], lu_im_out[di]);
        let piv = Complex64::ONE / inv_d;
        lu_re_out[di] = piv.re;
        lu_im_out[di] = piv.im;
    }
}
