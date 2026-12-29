//! Zero-copy Apple Silicon Unified-Memory Metal batched apply ([`MetalBlrApply`]) for
//! [`gemmstone_lowrank::BlrMatrix`] with derived `FP32` / scaled-`FP16` tiles and strict IEEE
//! `FP32` accumulation (never `TF32`) (arXiv:2612.29878).
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalPipeline, MetalPod, MtlSize, SharedMetalArena, SharedMetalBuffer,
};
use gemmstone_core::{MatrixView, MatrixViewMut, MemBuffer, MemStack, SolveError};
use gemmstone_lowrank::{BlrMatrix, BlrTile, BlrTilePrecision};
use std::sync::{Arc, OnceLock};

const BLR_APPLY_MSL: &str = include_str!("../../shaders/blr_apply.metal");

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BlrLrTileDesc {
    row_start: u32,
    row_len: u32,
    col_start: u32,
    col_len: u32,
    rank: u32,
    u_offset: u32,
    v_offset: u32,
    z_offset: u32,
    is_fp16: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BlrDenseTileDesc {
    row_start: u32,
    row_len: u32,
    col_start: u32,
    col_len: u32,
    d_offset: u32,
    is_fp16: u32,
    scale: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BlrRowInfo {
    local_row: u32,
    lr_ptr: u32,
    lr_len: u32,
    dense_ptr: u32,
    dense_len: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BlrApplyParams {
    nrows: u32,
    ncols: u32,
    batch: u32,
    total_z_rows: u32,
}

const _: () = {
    assert!(std::mem::size_of::<BlrLrTileDesc>() == 40);
    assert!(std::mem::size_of::<BlrDenseTileDesc>() == 32);
    assert!(std::mem::size_of::<BlrRowInfo>() == 24);
    assert!(std::mem::size_of::<BlrApplyParams>() == 16);
};

// SAFETY: Every descriptor is `#[repr(C)]` composed solely of `u32`/`f32` fields with explicit
// padding and compile-time size assertions matching the MSL definitions.
unsafe impl MetalPod for BlrLrTileDesc {}
unsafe impl MetalPod for BlrDenseTileDesc {}
unsafe impl MetalPod for BlrRowInfo {}
unsafe impl MetalPod for BlrApplyParams {}

struct BlrPipelines {
    lr_project_v: Arc<MetalPipeline>,
    accum_rows: Arc<MetalPipeline>,
}

static BLR_PIPELINES: OnceLock<Result<BlrPipelines, String>> = OnceLock::new();

fn blr_pipelines(ctx: &MetalContext) -> Result<&'static BlrPipelines, MetalError> {
    let res = BLR_PIPELINES.get_or_init(|| {
        let src = format!("#include <metal_stdlib>\n{BLR_APPLY_MSL}");
        let names = ["blr_lr_project_v", "blr_accum_rows"];

        // Compile with `fast_math = false` so strict IEEE FP32 accumulation is guaranteed.
        let pipes = ctx
            .compile_library_kernels_with_options("gemmstone_blr_apply_msl_v1", &src, &names, false)
            .map_err(|e| e.to_string())?;
        let [lr_project_v, accum_rows]: [Arc<MetalPipeline>; 2] = pipes
            .try_into()
            .map_err(|_| "expected 2 BLR apply Metal pipelines".to_string())?;

        Ok(BlrPipelines {
            lr_project_v,
            accum_rows,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "blr_apply".into(),
        message: msg.clone(),
    })
}

/// Execution telemetry returned by [`MetalBlrApply::apply_batch_f32`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalBlrStats {
    /// Output row count `M`.
    pub nrows: usize,
    /// Input column count `J`.
    pub ncols: usize,
    /// Batch column count `B`.
    pub batch: usize,
    /// Number of `FP32` tiles (`S_k / S_ref >= 0.037`).
    pub fp32_tiles: usize,
    /// Number of scaled `FP16` tiles (`S_k / S_ref < 0.037`).
    pub fp16_tiles: usize,
    /// `true` if executed on Apple Metal GPU; `false` on CPU fallback.
    pub used_gpu: bool,
    /// Effective GPU execution time in microseconds (`0` on CPU fallback).
    pub gpu_us: u64,
}

struct BlrGpuState {
    ctx: &'static MetalContext,
    pipes: &'static BlrPipelines,
    arena: SharedMetalArena,
    row_info_buf: SharedMetalBuffer,
    row_dense_ids_buf: SharedMetalBuffer,
    row_lr_ids_buf: SharedMetalBuffer,
    dense_descs_buf: SharedMetalBuffer,
    lr_descs_buf: SharedMetalBuffer,
    z_to_tile_buf: SharedMetalBuffer,
    z_to_mode_buf: SharedMetalBuffer,
    d_f32_buf: SharedMetalBuffer,
    d_f16_buf: SharedMetalBuffer,
    u_f32_buf: SharedMetalBuffer,
    u_f16_buf: SharedMetalBuffer,
    v_f32_buf: SharedMetalBuffer,
    v_f16_buf: SharedMetalBuffer,
    total_z_rows: usize,
}

/// Zero-copy Apple Silicon Unified-Memory Metal batched apply engine for [`BlrMatrix`].
///
/// Uploads all derived `FP32` (`S_k / S_ref >= 0.037`) and max-abs-scaled `FP16`
/// (`S_k / S_ref < 0.037`) tile payloads once into `16 KiB`-aligned UMA [`SharedMetalBuffer`]s,
/// executes batched `Y = A * X` strictly in IEEE `FP32` accumulation (`fast_math = false`,
/// zero atomics, zero races), and falls back transparently to CPU `BlrMatrix::apply_batch_f32`
/// when Metal is unavailable or `CAULDRUN_DISABLE_METAL=1`.
pub struct MetalBlrApply {
    blr: BlrMatrix,
    fp32_tiles: usize,
    fp16_tiles: usize,
    gpu: Option<BlrGpuState>,
    cpu_scratch: MemBuffer,
}

impl std::fmt::Debug for MetalBlrApply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBlrApply")
            .field("nrows", &self.blr.nrows())
            .field("ncols", &self.blr.ncols())
            .field("fp32_tiles", &self.fp32_tiles)
            .field("fp16_tiles", &self.fp16_tiles)
            .field("using_metal", &self.gpu.is_some())
            .finish()
    }
}

impl MetalBlrApply {
    /// Compile and upload a [`BlrMatrix`] into zero-copy Apple Silicon UMA Metal storage.
    ///
    /// Falls back transparently to CPU `FP32`-accumulated execution if Metal is unavailable or
    /// `CAULDRUN_DISABLE_METAL=1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if matrix or tile payload indices exceed `u32`.
    pub fn new(blr: &BlrMatrix) -> Result<Self, SolveError> {
        let stats = blr.stats();
        let gpu = match MetalContext::global() {
            Some(ctx) => build_gpu_state(ctx, blr).ok(),
            None => None,
        };

        Ok(Self {
            blr: blr.clone(),
            fp32_tiles: stats.fp32_tiles,
            fp16_tiles: stats.fp16_tiles,
            gpu,
            cpu_scratch: MemBuffer::new(blr.apply_batch_scratch_req_f32(1)),
        })
    }

    /// Borrow the underlying [`BlrMatrix`].
    #[inline]
    pub fn matrix(&self) -> &BlrMatrix {
        &self.blr
    }

    /// Returns `true` when Apple Metal UMA compute pipelines are active.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Apply `Y = A * X` for a batch of `B = x.ncols()` vectors (`x` is `J × B`, `y` is `M × B`)
    /// with strict IEEE `FP32` accumulation over Apple Silicon Unified Memory.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.nrows() != ncols` or
    /// `y.shape() != (nrows, x.ncols())`, [`SolveError::NonFinite`] if `x` contains NaN/Inf,
    /// or [`SolveError::OutOfRange`] if dimensions exceed `u32`.
    pub fn apply_batch_f32(
        &mut self,
        x: MatrixView<'_, f32>,
        mut y: MatrixViewMut<'_, f32>,
    ) -> Result<MetalBlrStats, SolveError> {
        let m = self.blr.nrows();
        let j = self.blr.ncols();
        let batch = x.ncols();

        if x.nrows() != j {
            return Err(SolveError::DimensionMismatch {
                expected: (j, batch),
                actual: x.shape(),
            });
        }

        if y.shape() != (m, batch) {
            return Err(SolveError::DimensionMismatch {
                expected: (m, batch),
                actual: y.shape(),
            });
        }

        let mut stats = MetalBlrStats {
            nrows: m,
            ncols: j,
            batch,
            fp32_tiles: self.fp32_tiles,
            fp16_tiles: self.fp16_tiles,
            used_gpu: false,
            gpu_us: 0,
        };

        if m == 0 || batch == 0 {
            return Ok(stats);
        }

        if j == 0 {
            y.fill(0.0);
            return Ok(stats);
        }

        if let Some(gpu) = self.gpu.as_ref()
            && let Ok(gpu_us) = dispatch_blr_gpu(gpu, &self.blr, x, y.reborrow())
        {
            stats.used_gpu = true;
            stats.gpu_us = gpu_us;
            return Ok(stats);
        }

        let need = self.blr.apply_batch_scratch_req_f32(batch);

        if self.cpu_scratch.len() < need.size_bytes() {
            self.cpu_scratch = MemBuffer::new(need);
        }

        self.blr
            .apply_batch_f32(x, y, MemStack::new(&mut self.cpu_scratch))?;
        Ok(stats)
    }
}

fn alloc_and_write_pod<T: MetalPod>(
    ctx: &MetalContext,
    data: &[T],
    fallback_val: T,
) -> Result<SharedMetalBuffer, MetalError> {
    if data.is_empty() {
        let mut buf = ctx.alloc_shared::<T>(1)?;
        buf.as_mut_slice::<T>(1)[0] = fallback_val;
        return Ok(buf);
    }

    let mut buf = ctx.alloc_shared::<T>(data.len())?;
    buf.write_slice(data)?;
    Ok(buf)
}

fn build_gpu_state(ctx: &'static MetalContext, blr: &BlrMatrix) -> Result<BlrGpuState, MetalError> {
    let pipes = blr_pipelines(ctx)?;
    let m = blr.nrows();
    let nr = blr.num_row_tiles();
    let nc = blr.num_col_tiles();

    let mut dense_descs: Vec<BlrDenseTileDesc> = Vec::new();
    let mut lr_descs: Vec<BlrLrTileDesc> = Vec::new();
    let mut z_to_tile: Vec<u32> = Vec::new();
    let mut z_to_mode: Vec<u32> = Vec::new();

    let mut d_f32: Vec<f32> = Vec::new();
    let mut d_f16: Vec<u16> = Vec::new();
    let mut u_f32: Vec<f32> = Vec::new();
    let mut u_f16: Vec<u16> = Vec::new();
    let mut v_f32: Vec<f32> = Vec::new();
    let mut v_f16: Vec<u16> = Vec::new();

    let mut row_dense_ids: Vec<u32> = Vec::new();
    let mut row_lr_ids: Vec<u32> = Vec::new();
    let mut row_info = vec![
        BlrRowInfo {
            local_row: 0,
            lr_ptr: 0,
            lr_len: 0,
            dense_ptr: 0,
            dense_len: 0,
            _pad0: 0,
        };
        m
    ];

    for (bi, r_range) in blr.row_ranges().iter().enumerate() {
        let r0 = r_range.start;
        let r_len = r_range.len();
        let block_dense_ptr = row_dense_ids.len();
        let block_lr_ptr = row_lr_ids.len();

        for (bj, c_range) in blr.col_ranges().iter().enumerate() {
            let c0 = c_range.start;
            let c_len = c_range.len();
            let Some(tile) = blr.tile(bi, bj) else {
                continue;
            };

            match tile {
                BlrTile::Zero { .. } => {}
                BlrTile::Dense(d) => {
                    let d_id = dense_descs.len() as u32;
                    let (d_off, is_fp16, scale) = match d.precision() {
                        BlrTilePrecision::Fp32 => {
                            let off = d_f32.len();
                            d_f32.extend_from_slice(d.data_f32());
                            (off, 0u32, 1.0_f32)
                        }
                        BlrTilePrecision::ScaledFp16 => {
                            let off = d_f16.len();
                            d_f16.extend_from_slice(d.data_f16_bits());
                            (off, 1u32, d.fp16_scale())
                        }
                    };

                    dense_descs.push(BlrDenseTileDesc {
                        row_start: u32::try_from(r0).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR row_start exceeds u32".into(),
                        })?,
                        row_len: u32::try_from(r_len).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR row_len exceeds u32".into(),
                        })?,
                        col_start: u32::try_from(c0).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR col_start exceeds u32".into(),
                        })?,
                        col_len: u32::try_from(c_len).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR col_len exceeds u32".into(),
                        })?,
                        d_offset: u32::try_from(d_off).map_err(|_| {
                            MetalError::InvalidArgument {
                                message: "BLR dense payload exceeds u32".into(),
                            }
                        })?,
                        is_fp16,
                        scale,
                        _pad0: 0,
                    });
                    row_dense_ids.push(d_id);
                }
                BlrTile::LowRank(lr) => {
                    let rank = lr.rank();

                    if rank == 0 {
                        continue;
                    }

                    let lr_id = lr_descs.len() as u32;
                    let z_off = z_to_tile.len();

                    for q in 0..rank {
                        z_to_tile.push(lr_id);
                        z_to_mode.push(q as u32);
                    }

                    let (u_off, v_off, is_fp16, scale) = match lr.precision() {
                        BlrTilePrecision::Fp32 => {
                            let uo = u_f32.len();
                            let vo = v_f32.len();
                            u_f32.extend_from_slice(lr.u_f32());
                            v_f32.extend_from_slice(lr.v_scaled_f32());
                            (uo, vo, 0u32, 1.0_f32)
                        }
                        BlrTilePrecision::ScaledFp16 => {
                            let uo = u_f16.len();
                            let vo = v_f16.len();
                            u_f16.extend_from_slice(lr.u_f16_bits());
                            v_f16.extend_from_slice(lr.v_scaled_f16_bits());
                            (uo, vo, 1u32, lr.fp16_scale())
                        }
                    };

                    lr_descs.push(BlrLrTileDesc {
                        row_start: u32::try_from(r0).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR row_start exceeds u32".into(),
                        })?,
                        row_len: u32::try_from(r_len).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR row_len exceeds u32".into(),
                        })?,
                        col_start: u32::try_from(c0).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR col_start exceeds u32".into(),
                        })?,
                        col_len: u32::try_from(c_len).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR col_len exceeds u32".into(),
                        })?,
                        rank: u32::try_from(rank).map_err(|_| MetalError::InvalidArgument {
                            message: "BLR rank exceeds u32".into(),
                        })?,
                        u_offset: u32::try_from(u_off).map_err(|_| {
                            MetalError::InvalidArgument {
                                message: "BLR U payload exceeds u32".into(),
                            }
                        })?,
                        v_offset: u32::try_from(v_off).map_err(|_| {
                            MetalError::InvalidArgument {
                                message: "BLR V payload exceeds u32".into(),
                            }
                        })?,
                        z_offset: u32::try_from(z_off).map_err(|_| {
                            MetalError::InvalidArgument {
                                message: "BLR Z offset exceeds u32".into(),
                            }
                        })?,
                        is_fp16,
                        scale,
                    });
                    row_lr_ids.push(lr_id);
                }
            }
        }

        let dense_len = (row_dense_ids.len() - block_dense_ptr) as u32;
        let lr_len = (row_lr_ids.len() - block_lr_ptr) as u32;

        for (local_r, gr) in r_range.clone().enumerate() {
            row_info[gr] = BlrRowInfo {
                local_row: local_r as u32,
                lr_ptr: block_lr_ptr as u32,
                lr_len,
                dense_ptr: block_dense_ptr as u32,
                dense_len,
                _pad0: 0,
            };
        }
    }

    let _ = (nr, nc);
    let total_z_rows = z_to_tile.len();

    let dummy_row = BlrRowInfo {
        local_row: 0,
        lr_ptr: 0,
        lr_len: 0,
        dense_ptr: 0,
        dense_len: 0,
        _pad0: 0,
    };
    let dummy_dense = BlrDenseTileDesc {
        row_start: 0,
        row_len: 0,
        col_start: 0,
        col_len: 0,
        d_offset: 0,
        is_fp16: 0,
        scale: 1.0,
        _pad0: 0,
    };
    let dummy_lr = BlrLrTileDesc {
        row_start: 0,
        row_len: 0,
        col_start: 0,
        col_len: 0,
        rank: 0,
        u_offset: 0,
        v_offset: 0,
        z_offset: 0,
        is_fp16: 0,
        scale: 1.0,
    };

    Ok(BlrGpuState {
        ctx,
        pipes,
        arena: SharedMetalArena::new(ctx),
        row_info_buf: alloc_and_write_pod(ctx, &row_info, dummy_row)?,
        row_dense_ids_buf: alloc_and_write_pod(ctx, &row_dense_ids, 0u32)?,
        row_lr_ids_buf: alloc_and_write_pod(ctx, &row_lr_ids, 0u32)?,
        dense_descs_buf: alloc_and_write_pod(ctx, &dense_descs, dummy_dense)?,
        lr_descs_buf: alloc_and_write_pod(ctx, &lr_descs, dummy_lr)?,
        z_to_tile_buf: alloc_and_write_pod(ctx, &z_to_tile, 0u32)?,
        z_to_mode_buf: alloc_and_write_pod(ctx, &z_to_mode, 0u32)?,
        d_f32_buf: alloc_and_write_pod(ctx, &d_f32, 0.0_f32)?,
        d_f16_buf: alloc_and_write_pod(ctx, &d_f16, 0u16)?,
        u_f32_buf: alloc_and_write_pod(ctx, &u_f32, 0.0_f32)?,
        u_f16_buf: alloc_and_write_pod(ctx, &u_f16, 0u16)?,
        v_f32_buf: alloc_and_write_pod(ctx, &v_f32, 0.0_f32)?,
        v_f16_buf: alloc_and_write_pod(ctx, &v_f16, 0u16)?,
        total_z_rows,
    })
}

fn dispatch_blr_gpu(
    gpu: &BlrGpuState,
    blr: &BlrMatrix,
    x: MatrixView<'_, f32>,
    mut y: MatrixViewMut<'_, f32>,
) -> Result<u64, MetalError> {
    let m = blr.nrows();
    let j = blr.ncols();
    let batch = x.ncols();

    let m_u32 = u32::try_from(m).map_err(|_| MetalError::InvalidArgument {
        message: "BLR nrows exceeds u32".into(),
    })?;
    let j_u32 = u32::try_from(j).map_err(|_| MetalError::InvalidArgument {
        message: "BLR ncols exceeds u32".into(),
    })?;
    let b_u32 = u32::try_from(batch).map_err(|_| MetalError::InvalidArgument {
        message: "BLR batch exceeds u32".into(),
    })?;
    let z_u32 = u32::try_from(gpu.total_z_rows).map_err(|_| MetalError::InvalidArgument {
        message: "BLR total_z_rows exceeds u32".into(),
    })?;

    let x_elems = j
        .checked_mul(batch)
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "BLR x size overflow".into(),
        })?;
    let y_elems = m
        .checked_mul(batch)
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "BLR y size overflow".into(),
        })?;
    let z_elems =
        gpu.total_z_rows
            .max(1)
            .checked_mul(batch)
            .ok_or_else(|| MetalError::InvalidArgument {
                message: "BLR z size overflow".into(),
            })?;

    let mut x_perm_buf = gpu.arena.lease::<f32>(x_elems)?;
    let z_buf = gpu.arena.lease::<f32>(z_elems)?;
    let y_perm_buf = gpu.arena.lease::<f32>(y_elems)?;

    // Gather `X` directly into UMA `SharedMetalBuffer` (0 CPU->GPU copies).
    {
        let dst = x_perm_buf.as_mut_slice::<f32>(x_elems);

        for (gc, &orig_c) in blr.col_perm().iter().enumerate() {
            let row = &mut dst[gc * batch..(gc + 1) * batch];

            for (b, slot) in row.iter_mut().enumerate() {
                let v = x[(orig_c, b)];

                if !v.is_finite() {
                    return Err(MetalError::InvalidArgument {
                        message: "BLR input contains non-finite value".into(),
                    });
                }

                *slot = v;
            }
        }
    }

    let params = BlrApplyParams {
        nrows: m_u32,
        ncols: j_u32,
        batch: b_u32,
        total_z_rows: z_u32,
    };

    let p1_buffers = [
        MetalBufferBinding::new(0, &gpu.lr_descs_buf),
        MetalBufferBinding::new(1, &gpu.z_to_tile_buf),
        MetalBufferBinding::new(2, &gpu.z_to_mode_buf),
        MetalBufferBinding::new(3, &gpu.v_f32_buf),
        MetalBufferBinding::new(4, &gpu.v_f16_buf),
        MetalBufferBinding::new(5, &x_perm_buf),
        MetalBufferBinding::new(6, &z_buf),
    ];
    let p1_bytes = [MetalBytesBinding::from_pod(7, &params)];

    let p2_buffers = [
        MetalBufferBinding::new(0, &gpu.row_info_buf),
        MetalBufferBinding::new(1, &gpu.row_dense_ids_buf),
        MetalBufferBinding::new(2, &gpu.row_lr_ids_buf),
        MetalBufferBinding::new(3, &gpu.dense_descs_buf),
        MetalBufferBinding::new(4, &gpu.lr_descs_buf),
        MetalBufferBinding::new(5, &gpu.d_f32_buf),
        MetalBufferBinding::new(6, &gpu.d_f16_buf),
        MetalBufferBinding::new(7, &gpu.u_f32_buf),
        MetalBufferBinding::new(8, &gpu.u_f16_buf),
        MetalBufferBinding::new(9, &x_perm_buf),
        MetalBufferBinding::new(10, &z_buf),
        MetalBufferBinding::new(11, &y_perm_buf),
    ];
    let p2_bytes = [MetalBytesBinding::from_pod(12, &params)];

    let tg_x = batch.clamp(1, 16);
    let tg_y = (256 / tg_x).max(1);
    let tg_size = MtlSize::new_2d(tg_x, tg_y);

    let receipt = if gpu.total_z_rows > 0 {
        let specs = [
            MetalDispatchSpec {
                pipeline: &gpu.pipes.lr_project_v,
                buffers: &p1_buffers,
                bytes: &p1_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_2d(batch, gpu.total_z_rows),
                threadgroup: tg_size,
                memory_barrier: false,
            },
            MetalDispatchSpec {
                pipeline: &gpu.pipes.accum_rows,
                buffers: &p2_buffers,
                bytes: &p2_bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_2d(batch, m),
                threadgroup: tg_size,
                memory_barrier: true,
            },
        ];

        // SAFETY: Every descriptor/payload buffer is sized for all tile indices, pass 0 writes
        // exclusively to `z_buf` (`total_z_rows * batch`), pass 1 inserts `MTLBarrierScopeBuffers`
        // before reading `z_buf` and writing exclusively to `y_perm_buf` (`m * batch`), and
        // execution finishes synchronously before CPU reads `y_perm_buf`.
        unsafe { gpu.ctx.execute_batch_timed(&specs) }?
    } else {
        let spec = MetalDispatchSpec {
            pipeline: &gpu.pipes.accum_rows,
            buffers: &p2_buffers,
            bytes: &p2_bytes,
            threadgroup_mem: &[],
            dispatch_by_threadgroups: false,
            grid: MtlSize::new_2d(batch, m),
            threadgroup: tg_size,
            memory_barrier: false,
        };

        // SAFETY: No low-rank tiles exist (`total_z_rows == 0`); every thread `(b, gr)` writes
        // exclusively to `y_perm_buf[gr * batch + b]` within validated bounds.
        unsafe { gpu.ctx.execute_batch_timed(&[spec]) }?
    };

    // Scatter `Y_perm` directly from UMA `SharedMetalBuffer` back into caller `y`.
    let src = y_perm_buf.as_slice::<f32>(y_elems);

    for (gr, &orig_r) in blr.row_perm().iter().enumerate() {
        let row = &src[gr * batch..(gr + 1) * batch];

        for (b, &v) in row.iter().enumerate() {
            y[(orig_r, b)] = v;
        }
    }

    Ok(receipt.effective_elapsed_us())
}
