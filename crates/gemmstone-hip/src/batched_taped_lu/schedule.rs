//! Left-looking Doolittle schedule builders, VRAM-uploaded tape descriptor, and persistent host
//! scratch buffers for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipKernelArgs, HipPod};
use gemmstone_core::Complex64;
use gemmstone_sparse::{TapeFmaOp, TapeTriOp};

use crate::kernels::HipGpuPrecision;

use super::shaders::{BatchedTapedParams, TapedLuPipelines, taped_lds_bytes_if_eligible};

/// Group right-looking [`BatchRefactorTape`] FMA updates by destination slot into a left-looking
/// Doolittle CSR dot-product schedule `(dot_ptr, dot_ops)` where each slot is written once.
pub(super) fn build_doolittle_dots(
    num_slots: usize,
    fma_ops: &[TapeFmaOp],
) -> Result<(Vec<u32>, Vec<[u32; 2]>), HipError> {
    let mut counts = vec![0u32; num_slots];

    for op in fma_ops {
        let dst = op.dst_slot as usize;

        if dst >= num_slots {
            return Err(HipError::InvalidArgument {
                message: "BatchRefactorTape FMA destination slot out of bounds".into(),
            });
        }

        counts[dst] = counts[dst]
            .checked_add(1)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "Doolittle dot count overflow".into(),
            })?;
    }

    let mut dot_ptr = Vec::with_capacity(num_slots + 1);
    let mut total = 0u32;
    dot_ptr.push(0u32);

    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "Doolittle dot offset overflow".into(),
            })?;
        dot_ptr.push(total);
    }

    let mut cursor = dot_ptr[..num_slots].to_vec();
    let mut dot_ops = vec![[0u32; 2]; fma_ops.len()];

    for op in fma_ops {
        let dst = op.dst_slot as usize;
        let pos = cursor[dst] as usize;
        dot_ops[pos] = [op.l_slot, op.u_slot];
        cursor[dst] += 1;
    }

    Ok((dot_ptr, dot_ops))
}

/// Group forward-substitution triangular updates by destination row `r` into a compact CSR
/// schedule `(fwd_ptr, fwd_ops)` storing `[src_row, slot]` pairs so each GPU thread accumulates
/// row `r` in a single register before writing `rhs[r]` once.
pub(super) fn build_fwd_grouped(
    n: usize,
    fwd_ops: &[TapeTriOp],
) -> Result<(Vec<u32>, Vec<[u32; 2]>), HipError> {
    let mut counts = vec![0u32; n];

    for op in fwd_ops {
        let dst = op.dst_row as usize;

        if dst >= n {
            return Err(HipError::InvalidArgument {
                message: "BatchRefactorTape forward op destination row out of bounds".into(),
            });
        }

        counts[dst] = counts[dst]
            .checked_add(1)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "forward triangular op count overflow".into(),
            })?;
    }

    let mut fwd_ptr = Vec::with_capacity(n + 1);
    let mut total = 0u32;
    fwd_ptr.push(0u32);

    for &cnt in &counts {
        total = total
            .checked_add(cnt)
            .ok_or_else(|| HipError::InvalidArgument {
                message: "forward triangular op offset overflow".into(),
            })?;
        fwd_ptr.push(total);
    }

    let mut cursor = fwd_ptr[..n].to_vec();
    let mut grouped = vec![[0u32; 2]; fwd_ops.len()];

    for op in fwd_ops {
        let dst = op.dst_row as usize;
        let pos = cursor[dst] as usize;
        grouped[pos] = [op.src_row, op.slot];
        cursor[dst] += 1;
    }

    Ok((fwd_ptr, grouped))
}

pub(super) fn upload_or_dummy<T: HipPod>(
    ctx: &HipContext,
    data: &[T],
) -> Result<HipBuffer, HipError> {
    if data.is_empty() {
        ctx.alloc_device::<T>(1)
    } else {
        ctx.upload_device(data)
    }
}

pub(super) struct UploadedHipTape {
    pub(super) ctx: &'static HipContext,
    pub(super) pipes: &'static TapedLuPipelines,
    pub(super) slot_row_ptr: HipBuffer,
    pub(super) slot_col_idx: HipBuffer,
    pub(super) diag_slots: HipBuffer,
    pub(super) dot_ptr: HipBuffer,
    pub(super) dot_ops: HipBuffer,
    pub(super) fwd_ptr: HipBuffer,
    pub(super) fwd_ops: HipBuffer,
    pub(super) back_ptr: HipBuffer,
    pub(super) back_ops: HipBuffer,
}

pub(super) struct TapedDeviceBuffers<'a> {
    pub(super) slots: &'a HipBuffer,
    pub(super) rhs: &'a HipBuffer,
    pub(super) status: &'a HipBuffer,
}

impl UploadedHipTape {
    /// Launch the optimal left-looking Doolittle kernel onto `flight` using preallocated
    /// `args` (`0` heap allocations):
    /// 1. `wave32` cooperative 64 KiB XOR-swizzled LDS kernel when the circuit fits in LDS;
    /// 2. 2×-ILP dual-issue VOPD `wave32` `DoubleSingle` kernel (`taped_lu_real_ds_vopd2x`) for
    ///    real `DoubleSingle` batches with `batch_size >= 64` that exceed LDS;
    /// 3. Full-VRAM left-looking Doolittle `inv_piv` kernel otherwise.
    ///
    /// # Safety
    /// Caller guarantees `self` and all three device buffers remain alive and free of data races
    /// until `flight` completes, and buffer sizes match `(num_slots, n, batch_size, stride)`.
    pub(super) unsafe fn enqueue_kernel(
        &self,
        flight: &HipFlight,
        prec: HipGpuPrecision,
        is_complex: bool,
        bufs: TapedDeviceBuffers<'_>,
        params: BatchedTapedParams,
        args: &mut HipKernelArgs,
    ) -> Result<(), HipError> {
        let batch_size = params.batch_size as usize;

        args.clear();
        args.push_buffer(&self.slot_row_ptr)
            .push_buffer(&self.slot_col_idx)
            .push_buffer(&self.diag_slots)
            .push_buffer(&self.dot_ptr)
            .push_buffer(&self.dot_ops)
            .push_buffer(&self.fwd_ptr)
            .push_buffer(&self.fwd_ops)
            .push_buffer(&self.back_ptr)
            .push_buffer(&self.back_ops)
            .push_buffer(bufs.slots)
            .push_buffer(bufs.rhs)
            .push_buffer(bufs.status)
            .push_pod(&params);

        // Occupancy-aware cooperative wave32 Full-LDS dispatch:
        // On RDNA 4 (64 KiB LDS / CU), `<= 32 KiB` LDS sustains >= 2 waves/CU across all batch
        // sizes, whereas `> 32 KiB` LDS caps occupancy at 1 wave/CU (2048 concurrent lanes on
        // 64 CUs), so for `batch_size > 2048` and `> 32 KiB` LDS the 0-LDS L2/Infinity-Cache
        // left-looking kernel achieves higher multi-wave throughput.
        if let Some(dyn_lds_bytes) = taped_lds_bytes_if_eligible(
            prec,
            is_complex,
            params.num_slots as usize,
            params.n as usize,
            params.mode,
        ) && (dyn_lds_bytes <= 32_768 || batch_size <= 2048)
        {
            let pipe = match (prec, is_complex) {
                (HipGpuPrecision::Fp32, false) => &self.pipes.real_f32_lds,
                (HipGpuPrecision::DoubleSingle, false) => &self.pipes.real_ds_lds,
                (HipGpuPrecision::Fp32, true) => &self.pipes.cplx_f32_lds,
                (HipGpuPrecision::DoubleSingle, true) => &self.pipes.cplx_ds_lds,
                (HipGpuPrecision::Fp64 | HipGpuPrecision::Auto, _) => unreachable!(),
            };

            // SAFETY: Validated left-looking schedule and caller-owned device buffers stay live
            // through `flight` completion; `dyn_lds_bytes <= TAPED_LDS_BUDGET_BYTES`.
            return unsafe {
                flight.launch(
                    pipe,
                    Dim3::grid_1d_for(params.batch_size, 32),
                    Dim3::new_1d(32),
                    dyn_lds_bytes,
                    args,
                )
            };
        }

        // Dispatch 2x-ILP dual-issue VOPD wave32 kernel (64 lanes / 32-thread workgroup) for
        // very large full-VRAM real DoubleSingle batches (`batch_size >= 8192`) where 2x schedule
        // load amortization outweighs higher VGPR count (`39` vs `22`).
        if prec == HipGpuPrecision::DoubleSingle && !is_complex && batch_size >= 8192 {
            // SAFETY: Each 32-thread wave32 workgroup processes 64 lanes (2 circuits/thread).
            return unsafe {
                flight.launch(
                    &self.pipes.real_ds_vopd2x,
                    Dim3::grid_1d_for(params.batch_size, 64),
                    Dim3::new_1d(32),
                    0,
                    args,
                )
            };
        }

        let (pipe, blk) = match (prec, is_complex) {
            (HipGpuPrecision::Fp32, false) => (&self.pipes.real_f32, 64u32),
            (HipGpuPrecision::DoubleSingle, false) => (&self.pipes.real_ds, 64u32),
            (HipGpuPrecision::Fp64, false) => (&self.pipes.real_f64, 64u32),
            (HipGpuPrecision::Fp32, true) => (&self.pipes.cplx_f32, 64u32),
            (HipGpuPrecision::DoubleSingle, true) => (&self.pipes.cplx_ds, 64u32),
            (HipGpuPrecision::Fp64, true) => (&self.pipes.cplx_f64, 64u32),
            (HipGpuPrecision::Auto, _) => unreachable!(),
        };

        // SAFETY: Validated left-looking schedule and caller-owned device buffers stay live
        // through `flight`; `blk` strictly obeys each kernel's `__launch_bounds__`.
        unsafe {
            flight.launch(
                pipe,
                Dim3::grid_1d_for(params.batch_size, blk),
                Dim3::new_1d(blk),
                0,
                args,
            )
        }
    }
}

/// Persistent host scratch buffers owned by [`super::HipBatchedTapedLu`] so warm streaming GPU
/// solves, overlapped cache-line-tiled Zen 5 `FP64` polish, and CPU complex fallbacks allocate `0`
/// bytes.
pub(super) struct TapedHostScratch {
    pub(super) kernel_args: HipKernelArgs,
    pub(super) chunk_lu_f64: Vec<f64>,
    pub(super) chunk_x_f64: Vec<f64>,
    pub(super) chunk_lu_c64: Vec<Complex64>,
    pub(super) chunk_x_c64: Vec<Complex64>,
    pub(super) x_tile_f64: Vec<[f64; 8]>,
    pub(super) res_tile_f64: Vec<[f64; 8]>,
    pub(super) res_cand_tile_f64: Vec<[f64; 8]>,
    pub(super) dx_tile_f64: Vec<[f64; 8]>,
    pub(super) xc_tile_f64: Vec<[f64; 8]>,
    pub(super) x_s_f64: Vec<f64>,
    pub(super) dx_s_f64: Vec<f64>,
    pub(super) xc_s_f64: Vec<f64>,
    pub(super) x_tile_c64: Vec<[Complex64; 4]>,
    pub(super) res_tile_c64: Vec<[Complex64; 4]>,
    pub(super) res_cand_tile_c64: Vec<[Complex64; 4]>,
    pub(super) dx_tile_c64: Vec<[Complex64; 4]>,
    pub(super) xc_tile_c64: Vec<[Complex64; 4]>,
    pub(super) x_abs_tile_c64: Vec<[f64; 4]>,
    pub(super) x_s_c64: Vec<Complex64>,
    pub(super) dx_s_c64: Vec<Complex64>,
    pub(super) xc_s_c64: Vec<Complex64>,
    pub(super) x_abs_s_c64: Vec<f64>,
    pub(super) inv_diag_c64: Vec<Complex64>,
    pub(super) use_inv_diag_c64: Vec<bool>,
}

/// Non-power-of-two padded SoA stride avoiding Zen 5 L1D/L2 4 KiB / 64 KiB cache-set aliasing.
#[inline]
pub(super) fn padded_chunk_stride(count: usize, elem_bytes: usize) -> usize {
    let min_align = 64usize / elem_bytes; // 8 for f64, 4 for Complex64
    let aligned = count.next_multiple_of(min_align);
    let row_bytes = aligned * elem_bytes;
    if row_bytes >= 4096 && row_bytes.is_multiple_of(4096) {
        aligned + min_align
    } else {
        aligned
    }
}

impl TapedHostScratch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            kernel_args: HipKernelArgs::with_capacity(24),
            chunk_lu_f64: Vec::new(),
            chunk_x_f64: Vec::new(),
            chunk_lu_c64: Vec::new(),
            chunk_x_c64: Vec::new(),
            x_tile_f64: Vec::new(),
            res_tile_f64: Vec::new(),
            res_cand_tile_f64: Vec::new(),
            dx_tile_f64: Vec::new(),
            xc_tile_f64: Vec::new(),
            x_s_f64: Vec::new(),
            dx_s_f64: Vec::new(),
            xc_s_f64: Vec::new(),
            x_tile_c64: Vec::new(),
            res_tile_c64: Vec::new(),
            res_cand_tile_c64: Vec::new(),
            dx_tile_c64: Vec::new(),
            xc_tile_c64: Vec::new(),
            x_abs_tile_c64: Vec::new(),
            x_s_c64: Vec::new(),
            dx_s_c64: Vec::new(),
            xc_s_c64: Vec::new(),
            x_abs_s_c64: Vec::new(),
            inv_diag_c64: vec![Complex64::ZERO; n],
            use_inv_diag_c64: vec![false; n],
        }
    }

    pub(super) fn ensure_real_polish(&mut self, num_slots: usize, n: usize, chunk_lanes: usize) {
        let lu_stride = padded_chunk_stride(chunk_lanes, 8);
        let lu_need = num_slots * lu_stride;
        let x_need = n * lu_stride;
        if self.chunk_lu_f64.len() < lu_need {
            self.chunk_lu_f64.resize(lu_need, 0.0);
        }
        if self.chunk_x_f64.len() < x_need {
            self.chunk_x_f64.resize(x_need, 0.0);
        }
        if self.x_tile_f64.len() < n {
            self.x_tile_f64.resize(n, [0.0; 8]);
            self.res_tile_f64.resize(n, [0.0; 8]);
            self.res_cand_tile_f64.resize(n, [0.0; 8]);
            self.dx_tile_f64.resize(n, [0.0; 8]);
            self.xc_tile_f64.resize(n, [0.0; 8]);
            self.x_s_f64.resize(n, 0.0);
            self.dx_s_f64.resize(n, 0.0);
            self.xc_s_f64.resize(n, 0.0);
        }
    }

    pub(super) fn ensure_complex_polish(&mut self, num_slots: usize, n: usize, chunk_lanes: usize) {
        let lu_stride = padded_chunk_stride(chunk_lanes, 16);
        let lu_need = num_slots * lu_stride;
        let x_need = n * lu_stride;
        if self.chunk_lu_c64.len() < lu_need {
            self.chunk_lu_c64.resize(lu_need, Complex64::ZERO);
        }
        if self.chunk_x_c64.len() < x_need {
            self.chunk_x_c64.resize(x_need, Complex64::ZERO);
        }
        if self.x_tile_c64.len() < n {
            self.x_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.res_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.res_cand_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.dx_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.xc_tile_c64.resize(n, [Complex64::ZERO; 4]);
            self.x_abs_tile_c64.resize(n, [0.0; 4]);
            self.x_s_c64.resize(n, Complex64::ZERO);
            self.dx_s_c64.resize(n, Complex64::ZERO);
            self.xc_s_c64.resize(n, Complex64::ZERO);
            self.x_abs_s_c64.resize(n, 0.0);
        }
    }
}
