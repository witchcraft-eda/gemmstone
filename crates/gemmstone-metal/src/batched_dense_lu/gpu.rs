//! Metal GPU dispatch, Unified-Memory arena staging, and double-buffered [`MetalFlight`]
//! pipelining for [`super::MetalBatchedDenseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalFlight, MetalPipeline, MtlSize, SharedBufferLease, SharedMetalArena, SharedMetalBuffer,
    ds_to_f64, f64_to_ds,
};
use gemmstone_core::Complex;

use crate::batched_harness::{
    MODE_FACTOR_AND_SOLVE, MODE_FACTOR_ONLY, aligned_soa_stride, checked_mul2, checked_mul4,
    checked_soa_bytes, checked_status_bytes, chunk_range, ensure_buffer_bytes, ensure_u32_dims,
    mode_for_nrhs, validate_gpu_stride_and_pivot,
};

use super::cpu::{polish_and_finalize_complex64_batch, polish_and_finalize_real64_batch};
use super::shaders::BatchedDenseLuPipelines;
use super::{
    BatchedDenseComplexLuReport, BatchedDenseComplexPrecision, BatchedDenseLuParams,
    BatchedDensePipelinedReport, BatchedDensePrecision, Complex32Pod, DsComplex2,
    MetalBatchedDenseLu,
};

struct DenseF32Slot<'a> {
    a: SharedBufferLease<'a>,
    piv: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct DenseDsSlot<'a> {
    a_hi: SharedBufferLease<'a>,
    a_lo: SharedBufferLease<'a>,
    piv: SharedBufferLease<'a>,
    rhs_hi: SharedBufferLease<'a>,
    rhs_lo: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

struct DenseComplexSlot<'a> {
    a: SharedBufferLease<'a>,
    piv: SharedBufferLease<'a>,
    rhs: SharedBufferLease<'a>,
    status: SharedBufferLease<'a>,
}

pub(super) struct UploadedDenseGpu {
    pub(super) ctx: &'static MetalContext,
    pub(super) pipes: &'static BatchedDenseLuPipelines,
}

fn validate_dense_gpu_args(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
) -> Result<(), MetalError> {
    validate_gpu_stride_and_pivot(batch_size, stride, min_pivot)?;
    ensure_u32_dims(
        &[n, nrhs, batch_size, stride],
        "batched dense LU dimensions exceed u32 GPU kernel limits",
    )
}

fn required_dense_buffer_bytes(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    stride: usize,
    elem_size: usize,
    mode: u32,
) -> Result<(usize, usize, usize, usize), MetalError> {
    let nn = checked_mul2(n, n, "n * n overflow")?;
    let need_a = checked_soa_bytes(nn, stride, elem_size)?;
    let need_piv = checked_soa_bytes(n, stride, std::mem::size_of::<u32>())?;
    let need_rhs = if mode == MODE_FACTOR_ONLY || nrhs == 0 {
        0
    } else {
        checked_mul4(n, nrhs, stride, elem_size, "n * nrhs SoA buffer overflow")?
    };
    let need_status = checked_status_bytes(batch_size)?;

    Ok((need_a, need_piv, need_rhs, need_status))
}

impl MetalBatchedDenseLu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_4buf_raw(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        a: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || n == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let (need_a, need_piv, need_rhs, need_status) =
            required_dense_buffer_bytes(n, nrhs, batch_size, stride, elem_size, mode)?;
        let size_err = "SharedMetalBuffer smaller than required dense LU SoA dimensions";

        ensure_buffer_bytes(a, need_a, size_err)?;
        ensure_buffer_bytes(piv, need_piv, size_err)?;
        ensure_buffer_bytes(rhs, need_rhs, size_err)?;
        ensure_buffer_bytes(status_out, need_status, size_err)?;

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a),
            MetalBufferBinding::new(1, piv),
            MetalBufferBinding::new(2, rhs),
            MetalBufferBinding::new(3, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(4, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: Every SoA buffer's logical byte capacity was validated against
        // `(n, nrhs, batch_size, stride, elem_size)`, and the caller holds exclusive `&mut`
        // borrows over all GPU-written buffers for the synchronous duration of `execute_batch`.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_f32_raw(
        &self,
        a: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_raw(
            &gpu.pipes.f32_pipe,
            std::mem::size_of::<f32>(),
            a,
            piv,
            rhs,
            status_out,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_complex_raw(
        &self,
        pipe: &MetalPipeline,
        elem_size: usize,
        a: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        self.dispatch_4buf_raw(
            pipe, elem_size, a, piv, rhs, status_out, n, nrhs, batch_size, stride, min_pivot, mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_ds_raw(
        &self,
        a_hi: &SharedMetalBuffer,
        a_lo: &SharedMetalBuffer,
        piv: &SharedMetalBuffer,
        rhs_hi: &SharedMetalBuffer,
        rhs_lo: &SharedMetalBuffer,
        status_out: &mut SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<(), MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot)?;

        if batch_size == 0 || n == 0 {
            if batch_size > 0 {
                status_out.as_mut_slice::<u32>(batch_size).fill(1);
            }
            return Ok(());
        }

        let (need_a, need_piv, need_rhs, need_status) = required_dense_buffer_bytes(
            n,
            nrhs,
            batch_size,
            stride,
            std::mem::size_of::<f32>(),
            mode,
        )?;
        let size_err = "SharedMetalBuffer smaller than required dense LU DS SoA dimensions";

        ensure_buffer_bytes(a_hi, need_a, size_err)?;
        ensure_buffer_bytes(a_lo, need_a, size_err)?;
        ensure_buffer_bytes(piv, need_piv, size_err)?;
        ensure_buffer_bytes(rhs_hi, need_rhs, size_err)?;
        ensure_buffer_bytes(rhs_lo, need_rhs, size_err)?;
        ensure_buffer_bytes(status_out, need_status, size_err)?;

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a_hi),
            MetalBufferBinding::new(1, a_lo),
            MetalBufferBinding::new(2, piv),
            MetalBufferBinding::new(3, rhs_hi),
            MetalBufferBinding::new(4, rhs_lo),
            MetalBufferBinding::new(5, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(6, &params)];
        let dispatch = MetalDispatchSpec {
            pipeline: &gpu.pipes.ds_pipe,
            buffers: &buffers,
            bytes: &bytes,
            threadgroup_mem: &[],
            grid: MtlSize::new_1d(batch_size),
            threadgroup: MtlSize::new_1d(tg),
            dispatch_by_threadgroups: false,
            memory_barrier: false,
        };

        // SAFETY: Every SoA buffer's byte length was validated against `(n, nrhs, batch_size, stride)`,
        // and we hold exclusive `&mut` borrows over all GPU-written buffers for the synchronous batch.
        unsafe { gpu.ctx.execute_batch(&[dispatch]) }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_4buf_async<'a>(
        &self,
        pipe: &'static MetalPipeline,
        elem_size: usize,
        a: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot)?;

        let (need_a, need_piv, need_rhs, need_status) =
            required_dense_buffer_bytes(n, nrhs, batch_size, stride, elem_size, mode)?;
        let size_err = "SharedMetalBuffer smaller than required dense LU SoA dimensions";

        ensure_buffer_bytes(a, need_a, size_err)?;
        ensure_buffer_bytes(piv, need_piv, size_err)?;
        ensure_buffer_bytes(rhs, need_rhs, size_err)?;
        ensure_buffer_bytes(status_out, need_status, size_err)?;

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a),
            MetalBufferBinding::new(1, piv),
            MetalBufferBinding::new(2, rhs),
            MetalBufferBinding::new(3, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(4, &params)];

        // SAFETY: All bound SoA buffers were validated against `(n, nrhs, batch_size, stride, elem_size)`.
        // The caller owns these ping-pong slot buffers exclusively and does not read or mutate
        // them until the returned `MetalFlight<'a>` completes via `wait()`.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(pipe, &buffers, &bytes, batch_size, tg)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_f32_async<'a>(
        &self,
        a: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;

        self.dispatch_4buf_async(
            &gpu.pipes.f32_pipe,
            std::mem::size_of::<f32>(),
            a,
            piv,
            rhs,
            status_out,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_complex_async<'a>(
        &self,
        pipe: &'static MetalPipeline,
        elem_size: usize,
        a: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        self.dispatch_4buf_async(
            pipe, elem_size, a, piv, rhs, status_out, n, nrhs, batch_size, stride, min_pivot, mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_ds_async<'a>(
        &self,
        a_hi: &'a SharedMetalBuffer,
        a_lo: &'a SharedMetalBuffer,
        piv: &'a SharedMetalBuffer,
        rhs_hi: &'a SharedMetalBuffer,
        rhs_lo: &'a SharedMetalBuffer,
        status_out: &'a SharedMetalBuffer,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f32,
        mode: u32,
    ) -> Result<MetalFlight<'a>, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        validate_dense_gpu_args(n, nrhs, batch_size, stride, min_pivot)?;

        let (need_a, need_piv, need_rhs, need_status) = required_dense_buffer_bytes(
            n,
            nrhs,
            batch_size,
            stride,
            std::mem::size_of::<f32>(),
            mode,
        )?;
        let size_err = "SharedMetalBuffer smaller than required dense LU DS SoA dimensions";

        ensure_buffer_bytes(a_hi, need_a, size_err)?;
        ensure_buffer_bytes(a_lo, need_a, size_err)?;
        ensure_buffer_bytes(piv, need_piv, size_err)?;
        ensure_buffer_bytes(rhs_hi, need_rhs, size_err)?;
        ensure_buffer_bytes(rhs_lo, need_rhs, size_err)?;
        ensure_buffer_bytes(status_out, need_status, size_err)?;

        let params = BatchedDenseLuParams {
            n: n as u32,
            nrhs: nrhs as u32,
            batch_size: batch_size as u32,
            stride: stride as u32,
            min_pivot_f32: min_pivot,
            mode,
            _pad0: 0,
            _pad1: 0,
        };
        let tg = gpu.pipes.ds_pipe.recommended_1d_threadgroup(batch_size);
        let buffers = [
            MetalBufferBinding::new(0, a_hi),
            MetalBufferBinding::new(1, a_lo),
            MetalBufferBinding::new(2, piv),
            MetalBufferBinding::new(3, rhs_hi),
            MetalBufferBinding::new(4, rhs_lo),
            MetalBufferBinding::new(5, status_out),
        ];
        let bytes = [MetalBytesBinding::from_pod(6, &params)];

        // SAFETY: All bound SoA buffers were validated against `(n, nrhs, batch_size, stride)`.
        // The caller owns these ping-pong slot buffers exclusively and does not read or mutate
        // them until the returned `MetalFlight<'a>` completes via `wait()`.
        unsafe {
            gpu.ctx
                .dispatch_1d_async(&gpu.pipes.ds_pipe, &buffers, &bytes, batch_size, tg)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_host_f32(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f32],
        rhs_col_major: &mut [f32],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_buf = arena.lease::<f32>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let a_soa = a_buf.as_mut_slice::<f32>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    a_soa[idx * stride + t] = v;
                }
            }
        }
        if nr > 0 {
            let rhs_soa = rhs_buf.as_mut_slice::<f32>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    rhs_soa[idx * stride + t] = v;
                }
            }
        }

        self.dispatch_f32_raw(
            &a_buf,
            &piv_buf,
            &rhs_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhs_soa = rhs_buf.as_slice::<f32>(nr * stride);
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, slot) in dst.iter_mut().enumerate() {
                    *slot = rhs_soa[idx * stride + t];
                }
            }
        }

        Ok(stable_lanes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_host_ds(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_hi_buf = arena.lease::<f32>(nn * stride)?;
        let mut a_lo_buf = arena.lease::<f32>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_hi_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut rhs_lo_buf = arena.lease::<f32>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let ahi = a_hi_buf.as_mut_slice::<f32>(nn * stride);
            let alo = a_lo_buf.as_mut_slice::<f32>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    let [hi, lo] = f64_to_ds(v);
                    ahi[idx * stride + t] = hi;
                    alo[idx * stride + t] = lo;
                }
            }
        }
        if nr > 0 {
            let rhi = rhs_hi_buf.as_mut_slice::<f32>(nr * stride);
            let rlo = rhs_lo_buf.as_mut_slice::<f32>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    let [hi, lo] = f64_to_ds(v);
                    rhi[idx * stride + t] = hi;
                    rlo[idx * stride + t] = lo;
                }
            }
        }

        self.dispatch_ds_raw(
            &a_hi_buf,
            &a_lo_buf,
            &piv_buf,
            &rhs_hi_buf,
            &rhs_lo_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            MODE_FACTOR_AND_SOLVE,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhi = rhs_hi_buf.as_slice::<f32>(nr * stride);
        let rlo = rhs_lo_buf.as_slice::<f32>(nr * stride);
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, slot) in dst.iter_mut().enumerate() {
                    *slot = ds_to_f64([rhi[idx * stride + t], rlo[idx * stride + t]]);
                }
            }
        }

        Ok(stable_lanes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_host_complex32(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f32>],
        rhs_col_major: &mut [Complex<f32>],
        min_pivot: f32,
        ok_lanes: &mut [bool],
    ) -> Result<usize, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;

        let mut a_buf = arena.lease::<Complex32Pod>(nn * stride)?;
        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut rhs_buf = arena.lease::<Complex32Pod>((nr * stride).max(1))?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        {
            let a_soa = a_buf.as_mut_slice::<Complex32Pod>(nn * stride);
            for t in 0..batch_size {
                let src = &matrices_row_major[t * nn..(t + 1) * nn];
                for (idx, &v) in src.iter().enumerate() {
                    a_soa[idx * stride + t] = Complex32Pod::from_complex32(v);
                }
            }
        }

        if nr > 0 {
            let rhs_soa = rhs_buf.as_mut_slice::<Complex32Pod>(nr * stride);
            for t in 0..batch_size {
                let src = &rhs_col_major[t * nr..(t + 1) * nr];
                for (idx, &v) in src.iter().enumerate() {
                    rhs_soa[idx * stride + t] = Complex32Pod::from_complex32(v);
                }
            }
        }

        let mode = mode_for_nrhs(nrhs);

        self.dispatch_complex_raw(
            &gpu.pipes.c32_pipe,
            std::mem::size_of::<Complex32Pod>(),
            &a_buf,
            &piv_buf,
            &rhs_buf,
            &mut status_buf,
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
            mode,
        )?;

        let status = status_buf.as_slice::<u32>(batch_size);
        let rhs_soa = if nr > 0 {
            rhs_buf.as_slice::<Complex32Pod>(nr * stride)
        } else {
            &[]
        };
        let mut stable_lanes = 0usize;

        for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let ok = status[t] == 1;
            *ok_slot = ok;
            if ok {
                stable_lanes += 1;
                if nr > 0 {
                    let dst = &mut rhs_col_major[t * nr..(t + 1) * nr];
                    for (idx, slot) in dst.iter_mut().enumerate() {
                        *slot = rhs_soa[idx * stride + t].to_complex32();
                    }
                }
            }
        }

        Ok(stable_lanes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_host_complex64(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDenseComplexLuReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let stride = batch_size.next_multiple_of(32);
        let nn = n * n;
        let nr = n * nrhs;
        let mode = mode_for_nrhs(nrhs);

        let piv_buf = arena.lease::<u32>(n * stride)?;
        let mut status_buf = arena.lease::<u32>(batch_size)?;

        match precision {
            BatchedDenseComplexPrecision::Complex32 => {
                let mut a_buf = arena.lease::<Complex32Pod>(nn * stride)?;
                let mut rhs_buf = arena.lease::<Complex32Pod>((nr * stride).max(1))?;

                {
                    let a_soa = a_buf.as_mut_slice::<Complex32Pod>(nn * stride);
                    for t in 0..batch_size {
                        let src = &matrices_row_major[t * nn..(t + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                if nr > 0 {
                    let rhs_soa = rhs_buf.as_mut_slice::<Complex32Pod>(nr * stride);
                    for t in 0..batch_size {
                        let src = &rhs_col_major[t * nr..(t + 1) * nr];
                        for (idx, &v) in src.iter().enumerate() {
                            rhs_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                        }
                    }
                }

                self.dispatch_complex_raw(
                    &gpu.pipes.c32_pipe,
                    std::mem::size_of::<Complex32Pod>(),
                    &a_buf,
                    &piv_buf,
                    &rhs_buf,
                    &mut status_buf,
                    n,
                    nrhs,
                    batch_size,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let piv_soa = piv_buf.as_slice::<u32>(n * stride);
                let a_soa = a_buf.as_slice::<Complex32Pod>(nn * stride);
                let rhs_soa = if nr > 0 {
                    rhs_buf.as_slice::<Complex32Pod>(nr * stride)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) =
                    polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        batch_size,
                        stride,
                        matrices_row_major,
                        rhs_col_major,
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, slot) in dst.iter_mut().enumerate() {
                                *slot = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, slot) in dst.iter_mut().enumerate() {
                                *slot = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedDenseComplexLuReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    used_metal: true,
                    precision,
                })
            }
            BatchedDenseComplexPrecision::DoubleSingleComplex => {
                let mut a_buf = arena.lease::<DsComplex2>(nn * stride)?;
                let mut rhs_buf = arena.lease::<DsComplex2>((nr * stride).max(1))?;

                {
                    let a_soa = a_buf.as_mut_slice::<DsComplex2>(nn * stride);
                    for t in 0..batch_size {
                        let src = &matrices_row_major[t * nn..(t + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                        }
                    }
                }

                if nr > 0 {
                    let rhs_soa = rhs_buf.as_mut_slice::<DsComplex2>(nr * stride);
                    for t in 0..batch_size {
                        let src = &rhs_col_major[t * nr..(t + 1) * nr];
                        for (idx, &v) in src.iter().enumerate() {
                            rhs_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                        }
                    }
                }

                self.dispatch_complex_raw(
                    &gpu.pipes.dsc_pipe,
                    std::mem::size_of::<DsComplex2>(),
                    &a_buf,
                    &piv_buf,
                    &rhs_buf,
                    &mut status_buf,
                    n,
                    nrhs,
                    batch_size,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;

                let status = status_buf.as_slice::<u32>(batch_size);
                let piv_soa = piv_buf.as_slice::<u32>(n * stride);
                let a_soa = a_buf.as_slice::<DsComplex2>(nn * stride);
                let rhs_soa = if nr > 0 {
                    rhs_buf.as_slice::<DsComplex2>(nr * stride)
                } else {
                    &[]
                };

                let (stable_lanes, refined_lanes, fallback_lanes, _) =
                    polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        batch_size,
                        stride,
                        matrices_row_major,
                        rhs_col_major,
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, slot) in dst.iter_mut().enumerate() {
                                *slot = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, slot) in dst.iter_mut().enumerate() {
                                *slot = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        ok_lanes,
                    );

                Ok(BatchedDenseComplexLuReport {
                    stable_lanes,
                    refined_lanes,
                    fallback_lanes,
                    used_metal: true,
                    precision,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pipelined_f64(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        chunk_size: usize,
        matrices_row_major: &[f64],
        rhs_col_major: &mut [f64],
        precision: BatchedDensePrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDensePipelinedReport, MetalError> {
        let num_chunks = batch_size.div_ceil(chunk_size);
        let max_chunk = chunk_size.min(batch_size);
        let stride = aligned_soa_stride(max_chunk);
        let nn = n * n;
        let nr = n * nrhs;
        let mode = mode_for_nrhs(nrhs);

        let chunk_range = |c: usize| chunk_range(c, chunk_size, batch_size);

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_chunks = 0usize;
        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_backward_error = 0.0_f64;

        match precision {
            BatchedDensePrecision::Fp32 => {
                let alloc_slot = || -> Result<DenseF32Slot<'_>, MetalError> {
                    Ok(DenseF32Slot {
                        a: arena.lease::<f32>(nn * stride)?,
                        piv: arena.lease::<u32>(n * stride)?,
                        rhs: arena.lease::<f32>((nr * stride).max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_f32 = |slot: &mut DenseF32Slot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[f64]| {
                    let a_soa = slot.a.as_mut_slice::<f32>(nn * stride);
                    for t in 0..chunk_len {
                        let lane = chunk_start + t;
                        let src = &matrices_row_major[lane * nn..(lane + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = v as f32;
                        }
                    }

                    if nr > 0 {
                        let rhs_soa = slot.rhs.as_mut_slice::<f32>(nr * stride);
                        for t in 0..chunk_len {
                            let lane = chunk_start + t;
                            let src = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for (idx, &v) in src.iter().enumerate() {
                                rhs_soa[idx * stride + t] = v as f32;
                            }
                        }
                    }
                };

                let mut refine_f32 = |slot: &DenseF32Slot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [f64],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let piv_soa = slot.piv.as_slice::<u32>(n * stride);
                    let a_soa = slot.a.as_slice::<f32>(nn * stride);
                    let rhs_soa = if nr > 0 {
                        slot.rhs.as_slice::<f32>(nr * stride)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = polish_and_finalize_real64_batch(
                        n,
                        nrhs,
                        chunk_len,
                        stride,
                        &matrices_row_major[chunk_start * nn..(chunk_start + chunk_len) * nn],
                        &mut rhs_mut[chunk_start * nr..(chunk_start + chunk_len) * nr],
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(rhs_soa[(base + r) * stride + t]);
                            }
                        },
                        |t, dst| {
                            for (idx, d) in dst.iter_mut().enumerate() {
                                *d = f64::from(a_soa[idx * stride + t]);
                            }
                        },
                        &mut ok_mut[chunk_start..chunk_start + chunk_len],
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_f32(&mut slot0, start0, len0, rhs_col_major);
                let mut flight0 = self.dispatch_f32_async(
                    &slot0.a,
                    &slot0.piv,
                    &slot0.rhs,
                    &slot0.status,
                    n,
                    nrhs,
                    len0,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_f32(&mut slot1, next_start, next_len, rhs_col_major);
                        let flight1 = self.dispatch_f32_async(
                            &slot1.a,
                            &slot1.piv,
                            &slot1.rhs,
                            &slot1.status,
                            n,
                            nrhs,
                            next_len,
                            stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_f32(&mut slot0, nn_start, nn_len, rhs_col_major);
                            flight0 = self.dispatch_f32_async(
                                &slot0.a,
                                &slot0.piv,
                                &slot0.rhs,
                                &slot0.status,
                                n,
                                nrhs,
                                nn_len,
                                stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_f32(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_f32(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        break;
                    }
                }
            }
            BatchedDensePrecision::DoubleSingle => {
                let alloc_slot = || -> Result<DenseDsSlot<'_>, MetalError> {
                    Ok(DenseDsSlot {
                        a_hi: arena.lease::<f32>(nn * stride)?,
                        a_lo: arena.lease::<f32>(nn * stride)?,
                        piv: arena.lease::<u32>(n * stride)?,
                        rhs_hi: arena.lease::<f32>((nr * stride).max(1))?,
                        rhs_lo: arena.lease::<f32>((nr * stride).max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_ds = |slot: &mut DenseDsSlot<'_>,
                               chunk_start: usize,
                               chunk_len: usize,
                               rhs_cur: &[f64]| {
                    let ahi = slot.a_hi.as_mut_slice::<f32>(nn * stride);
                    let alo = slot.a_lo.as_mut_slice::<f32>(nn * stride);
                    for t in 0..chunk_len {
                        let lane = chunk_start + t;
                        let src = &matrices_row_major[lane * nn..(lane + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            let [hi, lo] = f64_to_ds(v);
                            ahi[idx * stride + t] = hi;
                            alo[idx * stride + t] = lo;
                        }
                    }

                    if nr > 0 {
                        let rhi = slot.rhs_hi.as_mut_slice::<f32>(nr * stride);
                        let rlo = slot.rhs_lo.as_mut_slice::<f32>(nr * stride);
                        for t in 0..chunk_len {
                            let lane = chunk_start + t;
                            let src = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for (idx, &v) in src.iter().enumerate() {
                                let [hi, lo] = f64_to_ds(v);
                                rhi[idx * stride + t] = hi;
                                rlo[idx * stride + t] = lo;
                            }
                        }
                    }
                };

                let mut refine_ds = |slot: &DenseDsSlot<'_>,
                                     chunk_start: usize,
                                     chunk_len: usize,
                                     rhs_mut: &mut [f64],
                                     ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let piv_soa = slot.piv.as_slice::<u32>(n * stride);
                    let a_hi = slot.a_hi.as_slice::<f32>(nn * stride);
                    let a_lo = slot.a_lo.as_slice::<f32>(nn * stride);
                    let r_hi = if nr > 0 {
                        slot.rhs_hi.as_slice::<f32>(nr * stride)
                    } else {
                        &[]
                    };
                    let r_lo = if nr > 0 {
                        slot.rhs_lo.as_slice::<f32>(nr * stride)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = polish_and_finalize_real64_batch(
                        n,
                        nrhs,
                        chunk_len,
                        stride,
                        &matrices_row_major[chunk_start * nn..(chunk_start + chunk_len) * nn],
                        &mut rhs_mut[chunk_start * nr..(chunk_start + chunk_len) * nr],
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, d) in dst.iter_mut().enumerate() {
                                let idx = (base + r) * stride + t;
                                *d = ds_to_f64([r_hi[idx], r_lo[idx]]);
                            }
                        },
                        |t, dst| {
                            for (idx, d) in dst.iter_mut().enumerate() {
                                let off = idx * stride + t;
                                *d = ds_to_f64([a_hi[off], a_lo[off]]);
                            }
                        },
                        &mut ok_mut[chunk_start..chunk_start + chunk_len],
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_ds(&mut slot0, start0, len0, rhs_col_major);
                let mut flight0 = self.dispatch_ds_async(
                    &slot0.a_hi,
                    &slot0.a_lo,
                    &slot0.piv,
                    &slot0.rhs_hi,
                    &slot0.rhs_lo,
                    &slot0.status,
                    n,
                    nrhs,
                    len0,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_ds(&mut slot1, next_start, next_len, rhs_col_major);
                        let flight1 = self.dispatch_ds_async(
                            &slot1.a_hi,
                            &slot1.a_lo,
                            &slot1.piv,
                            &slot1.rhs_hi,
                            &slot1.rhs_lo,
                            &slot1.status,
                            n,
                            nrhs,
                            next_len,
                            stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_ds(&mut slot0, nn_start, nn_len, rhs_col_major);
                            flight0 = self.dispatch_ds_async(
                                &slot0.a_hi,
                                &slot0.a_lo,
                                &slot0.piv,
                                &slot0.rhs_hi,
                                &slot0.rhs_lo,
                                &slot0.status,
                                n,
                                nrhs,
                                nn_len,
                                stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_ds(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_ds(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        break;
                    }
                }
            }
        }

        Ok(BatchedDensePipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted,
            overlapped_chunks,
            stable_lanes,
            refined_lanes,
            fallback_lanes,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pipelined_complex64(
        &self,
        arena: &SharedMetalArena,
        n: usize,
        nrhs: usize,
        batch_size: usize,
        chunk_size: usize,
        matrices_row_major: &[Complex<f64>],
        rhs_col_major: &mut [Complex<f64>],
        precision: BatchedDenseComplexPrecision,
        min_pivot: f64,
        min_pivot_f32: f32,
        ok_lanes: &mut [bool],
    ) -> Result<BatchedDensePipelinedReport, MetalError> {
        let gpu = self.gpu.as_ref().ok_or(MetalError::Unavailable)?;
        let num_chunks = batch_size.div_ceil(chunk_size);
        let max_chunk = chunk_size.min(batch_size);
        let stride = aligned_soa_stride(max_chunk);
        let nn = n * n;
        let nr = n * nrhs;
        let mode = mode_for_nrhs(nrhs);

        let chunk_range = |c: usize| chunk_range(c, chunk_size, batch_size);

        let mut gpu_flights_submitted = 0usize;
        let mut overlapped_chunks = 0usize;
        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_backward_error = 0.0_f64;

        match precision {
            BatchedDenseComplexPrecision::Complex32 => {
                let pipe: &'static MetalPipeline = &gpu.pipes.c32_pipe;
                let elem_size = std::mem::size_of::<Complex32Pod>();

                let alloc_slot = || -> Result<DenseComplexSlot<'_>, MetalError> {
                    Ok(DenseComplexSlot {
                        a: arena.lease::<Complex32Pod>(nn * stride)?,
                        piv: arena.lease::<u32>(n * stride)?,
                        rhs: arena.lease::<Complex32Pod>((nr * stride).max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_c32 = |slot: &mut DenseComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let a_soa = slot.a.as_mut_slice::<Complex32Pod>(nn * stride);
                    for t in 0..chunk_len {
                        let lane = chunk_start + t;
                        let src = &matrices_row_major[lane * nn..(lane + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                        }
                    }

                    if nr > 0 {
                        let rhs_soa = slot.rhs.as_mut_slice::<Complex32Pod>(nr * stride);
                        for t in 0..chunk_len {
                            let lane = chunk_start + t;
                            let src = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for (idx, &v) in src.iter().enumerate() {
                                rhs_soa[idx * stride + t] = Complex32Pod::from_complex64(v);
                            }
                        }
                    }
                };

                let mut refine_c32 = |slot: &DenseComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let piv_soa = slot.piv.as_slice::<u32>(n * stride);
                    let a_soa = slot.a.as_slice::<Complex32Pod>(nn * stride);
                    let rhs_soa = if nr > 0 {
                        slot.rhs.as_slice::<Complex32Pod>(nr * stride)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        chunk_len,
                        stride,
                        &matrices_row_major[chunk_start * nn..(chunk_start + chunk_len) * nn],
                        &mut rhs_mut[chunk_start * nr..(chunk_start + chunk_len) * nr],
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, d) in dst.iter_mut().enumerate() {
                                *d = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        &mut ok_mut[chunk_start..chunk_start + chunk_len],
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_c32(&mut slot0, start0, len0, rhs_col_major);
                let mut flight0 = self.dispatch_complex_async(
                    pipe,
                    elem_size,
                    &slot0.a,
                    &slot0.piv,
                    &slot0.rhs,
                    &slot0.status,
                    n,
                    nrhs,
                    len0,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_c32(&mut slot1, next_start, next_len, rhs_col_major);
                        let flight1 = self.dispatch_complex_async(
                            pipe,
                            elem_size,
                            &slot1.a,
                            &slot1.piv,
                            &slot1.rhs,
                            &slot1.status,
                            n,
                            nrhs,
                            next_len,
                            stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_c32(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_c32(&mut slot0, nn_start, nn_len, rhs_col_major);
                            flight0 = self.dispatch_complex_async(
                                pipe,
                                elem_size,
                                &slot0.a,
                                &slot0.piv,
                                &slot0.rhs,
                                &slot0.status,
                                n,
                                nrhs,
                                nn_len,
                                stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_c32(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_c32(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_c32(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        break;
                    }
                }
            }
            BatchedDenseComplexPrecision::DoubleSingleComplex => {
                let pipe: &'static MetalPipeline = &gpu.pipes.dsc_pipe;
                let elem_size = std::mem::size_of::<DsComplex2>();

                let alloc_slot = || -> Result<DenseComplexSlot<'_>, MetalError> {
                    Ok(DenseComplexSlot {
                        a: arena.lease::<DsComplex2>(nn * stride)?,
                        piv: arena.lease::<u32>(n * stride)?,
                        rhs: arena.lease::<DsComplex2>((nr * stride).max(1))?,
                        status: arena.lease::<u32>(max_chunk)?,
                    })
                };

                let mut slot0 = alloc_slot()?;
                let mut slot1 = alloc_slot()?;

                let pack_dsc = |slot: &mut DenseComplexSlot<'_>,
                                chunk_start: usize,
                                chunk_len: usize,
                                rhs_cur: &[Complex<f64>]| {
                    let a_soa = slot.a.as_mut_slice::<DsComplex2>(nn * stride);
                    for t in 0..chunk_len {
                        let lane = chunk_start + t;
                        let src = &matrices_row_major[lane * nn..(lane + 1) * nn];
                        for (idx, &v) in src.iter().enumerate() {
                            a_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                        }
                    }

                    if nr > 0 {
                        let rhs_soa = slot.rhs.as_mut_slice::<DsComplex2>(nr * stride);
                        for t in 0..chunk_len {
                            let lane = chunk_start + t;
                            let src = &rhs_cur[lane * nr..(lane + 1) * nr];
                            for (idx, &v) in src.iter().enumerate() {
                                rhs_soa[idx * stride + t] = DsComplex2::from_complex64(v);
                            }
                        }
                    }
                };

                let mut refine_dsc = |slot: &DenseComplexSlot<'_>,
                                      chunk_start: usize,
                                      chunk_len: usize,
                                      rhs_mut: &mut [Complex<f64>],
                                      ok_mut: &mut [bool]| {
                    let status = slot.status.as_slice::<u32>(chunk_len);
                    let piv_soa = slot.piv.as_slice::<u32>(n * stride);
                    let a_soa = slot.a.as_slice::<DsComplex2>(nn * stride);
                    let rhs_soa = if nr > 0 {
                        slot.rhs.as_slice::<DsComplex2>(nr * stride)
                    } else {
                        &[]
                    };

                    let (st, rf, fb, berr) = polish_and_finalize_complex64_batch(
                        n,
                        nrhs,
                        chunk_len,
                        stride,
                        &matrices_row_major[chunk_start * nn..(chunk_start + chunk_len) * nn],
                        &mut rhs_mut[chunk_start * nr..(chunk_start + chunk_len) * nr],
                        min_pivot,
                        status,
                        piv_soa,
                        |t, col, dst| {
                            let base = col * n;
                            for (r, d) in dst.iter_mut().enumerate() {
                                *d = rhs_soa[(base + r) * stride + t].to_complex64();
                            }
                        },
                        |t, dst| {
                            for (idx, d) in dst.iter_mut().enumerate() {
                                *d = a_soa[idx * stride + t].to_complex64();
                            }
                        },
                        &mut ok_mut[chunk_start..chunk_start + chunk_len],
                    );

                    stable_lanes += st;
                    refined_lanes += rf;
                    fallback_lanes += fb;
                    if berr > max_backward_error {
                        max_backward_error = berr;
                    }
                };

                let (start0, len0) = chunk_range(0);
                pack_dsc(&mut slot0, start0, len0, rhs_col_major);
                let mut flight0 = self.dispatch_complex_async(
                    pipe,
                    elem_size,
                    &slot0.a,
                    &slot0.piv,
                    &slot0.rhs,
                    &slot0.status,
                    n,
                    nrhs,
                    len0,
                    stride,
                    min_pivot_f32,
                    mode,
                )?;
                gpu_flights_submitted += 1;

                let mut cur_chunk = 0usize;
                loop {
                    let (cur_start, cur_len) = chunk_range(cur_chunk);
                    let next_chunk = cur_chunk + 1;

                    if next_chunk < num_chunks {
                        let (next_start, next_len) = chunk_range(next_chunk);
                        pack_dsc(&mut slot1, next_start, next_len, rhs_col_major);
                        let flight1 = self.dispatch_complex_async(
                            pipe,
                            elem_size,
                            &slot1.a,
                            &slot1.piv,
                            &slot1.rhs,
                            &slot1.status,
                            n,
                            nrhs,
                            next_len,
                            stride,
                            min_pivot_f32,
                            mode,
                        )?;
                        gpu_flights_submitted += 1;

                        flight0.wait()?;
                        refine_dsc(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        overlapped_chunks += 1;

                        let next_next = next_chunk + 1;
                        if next_next < num_chunks {
                            let (nn_start, nn_len) = chunk_range(next_next);
                            pack_dsc(&mut slot0, nn_start, nn_len, rhs_col_major);
                            flight0 = self.dispatch_complex_async(
                                pipe,
                                elem_size,
                                &slot0.a,
                                &slot0.piv,
                                &slot0.rhs,
                                &slot0.status,
                                n,
                                nrhs,
                                nn_len,
                                stride,
                                min_pivot_f32,
                                mode,
                            )?;
                            gpu_flights_submitted += 1;

                            flight1.wait()?;
                            refine_dsc(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            overlapped_chunks += 1;
                            cur_chunk = next_next;
                        } else {
                            flight1.wait()?;
                            refine_dsc(&slot1, next_start, next_len, rhs_col_major, ok_lanes);
                            break;
                        }
                    } else {
                        flight0.wait()?;
                        refine_dsc(&slot0, cur_start, cur_len, rhs_col_major, ok_lanes);
                        break;
                    }
                }
            }
        }

        Ok(BatchedDensePipelinedReport {
            chunks_executed: num_chunks,
            gpu_flights_submitted,
            overlapped_chunks,
            stable_lanes,
            refined_lanes,
            fallback_lanes,
            max_backward_error,
            total_singular_lanes: batch_size - stable_lanes,
            used_gpu: true,
        })
    }
}
