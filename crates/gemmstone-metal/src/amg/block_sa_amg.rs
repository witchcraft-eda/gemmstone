//! GPU-resident Unified-Memory Metal `FP32` Block Smoothed-Aggregation AMG
//! ([`MetalBlockSaAmgPreconditioner`]) with `BcsrMat` Chebyshev / `ℓ₁`-Jacobi smoothers,
//! GPU smoothed prolongation `x_fine += P x_coarse`, and GPU restriction `r_coarse = R r_fine`.
//!
//! Encodes the entire downward pass into **one `MTLCommandBuffer`** and the entire upward pass
//! into **one `MTLCommandBuffer`**, solving the small coarsest grid in `FP64` Cholesky on CPU
//! directly out of Unified Memory. Falls back transparently to CPU [`BlockSaAmgPreconditioner`]
//! when Metal is unavailable, below `min_level_nodes`, or when `CAULDRUN_DISABLE_METAL=1`.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalContext, MetalDispatchSpec, MetalError,
    MetalPipeline, MetalPod, MtlSize, SharedMetalBuffer, metal_disabled_by_env,
};
use gemmstone_core::{
    ConjTrans, Executor, MatrixView, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    BcsrMat, BlockSaAmgLevel, BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother,
    SparseIndex,
};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BcsrSpmvParams {
    nrows: u32,
    block_rows: u32,
    block_cols: u32,
    _pad: u32,
    alpha: f32,
    beta: f32,
    _pad2: u32,
    _pad3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BcsrSmoothParams {
    nrows: u32,
    block_rows: u32,
    block_cols: u32,
    omega: f32,
}

// SAFETY: Both structs are `#[repr(C)]` of `u32`/`f32` fields with explicit padding.
const _: () = {
    assert!(size_of::<BcsrSpmvParams>() == 32);
    assert!(size_of::<BcsrSmoothParams>() == 16);
};
unsafe impl MetalPod for BcsrSpmvParams {}
unsafe impl MetalPod for BcsrSmoothParams {}

const BLOCK_SA_AMG_MSL: &str = r#"
#include <metal_stdlib>

struct BcsrSpmvParams {
    uint nrows;
    uint block_rows;
    uint block_cols;
    uint _pad;
    float alpha;
    float beta;
    uint _pad2;
    uint _pad3;
};

struct BcsrSmoothParams {
    uint nrows;
    uint block_rows;
    uint block_cols;
    float omega;
};

kernel void bcsr_spmv_f32(
    device const uint* block_ptrs [[buffer(0)]],
    device const uint* block_col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant BcsrSpmvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    uint br = gid / p.block_rows;
    uint lr = gid - br * p.block_rows;
    uint s = block_ptrs[br];
    uint e = block_ptrs[br + 1];
    uint block_elems = p.block_rows * p.block_cols;
    float acc = 0.0f;
    for (uint b = s; b < e; ++b) {
        uint bc = block_col_idx[b];
        uint x_base = bc * p.block_cols;
        uint v_base = b * block_elems + lr * p.block_cols;
        for (uint lc = 0u; lc < p.block_cols; ++lc) {
            acc = metal::fma(values[v_base + lc], x[x_base + lc], acc);
        }
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * acc;
    } else if (p.beta == 1.0f) {
        y[gid] = metal::fma(p.alpha, acc, y[gid]);
    } else {
        y[gid] = metal::fma(p.alpha, acc, p.beta * y[gid]);
    }
}

kernel void bcsr_residual_f32(
    device const uint* block_ptrs [[buffer(0)]],
    device const uint* block_col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device float* r_out [[buffer(5)]],
    constant BcsrSmoothParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    uint br = gid / p.block_rows;
    uint lr = gid - br * p.block_rows;
    uint s = block_ptrs[br];
    uint e = block_ptrs[br + 1];
    uint block_elems = p.block_rows * p.block_cols;
    float acc = 0.0f;
    for (uint blk = s; blk < e; ++blk) {
        uint bc = block_col_idx[blk];
        uint x_base = bc * p.block_cols;
        uint v_base = blk * block_elems + lr * p.block_cols;
        for (uint lc = 0u; lc < p.block_cols; ++lc) {
            acc = metal::fma(values[v_base + lc], x[x_base + lc], acc);
        }
    }
    r_out[gid] = b[gid] - acc;
}

kernel void bcsr_first_smooth_f32(
    device const float* inv_diag [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant BcsrSmoothParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

kernel void bcsr_jacobi_smooth_f32(
    device const uint* block_ptrs [[buffer(0)]],
    device const uint* block_col_idx [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* inv_diag [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* x_in [[buffer(5)]],
    device float* x_out [[buffer(6)]],
    constant BcsrSmoothParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.nrows) {
        return;
    }
    uint br = gid / p.block_rows;
    uint lr = gid - br * p.block_rows;
    uint s = block_ptrs[br];
    uint e = block_ptrs[br + 1];
    uint block_elems = p.block_rows * p.block_cols;
    float ax = 0.0f;
    for (uint blk = s; blk < e; ++blk) {
        uint bc = block_col_idx[blk];
        uint x_base = bc * p.block_cols;
        uint v_base = blk * block_elems + lr * p.block_cols;
        for (uint lc = 0u; lc < p.block_cols; ++lc) {
            ax = metal::fma(values[v_base + lc], x_in[x_base + lc], ax);
        }
    }
    float res = b[gid] - ax;
    x_out[gid] = metal::fma(p.omega * inv_diag[gid], res, x_in[gid]);
}
"#;

struct MetalBlockSaKernels {
    spmv: Arc<MetalPipeline>,
    residual: Arc<MetalPipeline>,
    first_smooth: Arc<MetalPipeline>,
    jacobi_smooth: Arc<MetalPipeline>,
}

impl MetalBlockSaKernels {
    fn global() -> Result<&'static Self, MetalError> {
        static KERNELS: OnceLock<Result<MetalBlockSaKernels, MetalError>> = OnceLock::new();
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        let res = KERNELS.get_or_init(|| {
            let names = [
                "bcsr_spmv_f32",
                "bcsr_residual_f32",
                "bcsr_first_smooth_f32",
                "bcsr_jacobi_smooth_f32",
            ];
            let mut it = ctx
                .compile_library_kernels("gemmstone_block_sa_amg_v1", BLOCK_SA_AMG_MSL, &names)?
                .into_iter();
            let spmv = it.next().ok_or_else(|| MetalError::CompileFailed {
                kernel: "bcsr_spmv_f32".into(),
                message: "missing bcsr_spmv_f32".into(),
            })?;
            let residual = it.next().ok_or_else(|| MetalError::CompileFailed {
                kernel: "bcsr_residual_f32".into(),
                message: "missing bcsr_residual_f32".into(),
            })?;
            let first_smooth = it.next().ok_or_else(|| MetalError::CompileFailed {
                kernel: "bcsr_first_smooth_f32".into(),
                message: "missing bcsr_first_smooth_f32".into(),
            })?;
            let jacobi_smooth = it.next().ok_or_else(|| MetalError::CompileFailed {
                kernel: "bcsr_jacobi_smooth_f32".into(),
                message: "missing bcsr_jacobi_smooth_f32".into(),
            })?;

            Ok(Self {
                spmv,
                residual,
                first_smooth,
                jacobi_smooth,
            })
        });

        res.as_ref().map_err(Clone::clone)
    }
}

struct UploadedBcsr {
    block_rows: u32,
    block_cols: u32,
    block_ptrs: SharedMetalBuffer,
    block_col_idx: SharedMetalBuffer,
    values: SharedMetalBuffer,
}

impl UploadedBcsr {
    fn upload(ctx: &MetalContext, mat: &BcsrMat<f32, usize, usize>) -> Result<Self, MetalError> {
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let num_blocks = mat.num_blocks();

        if nrows >= u32::MAX as usize
            || ncols >= u32::MAX as usize
            || num_blocks >= u32::MAX as usize
        {
            return Err(MetalError::InvalidArgument {
                message: "BcsrMat dimensions exceed u32::MAX".into(),
            });
        }

        let ptrs_len = mat.block_ptrs().len();
        let mut block_ptrs = ctx.alloc_shared::<u32>(ptrs_len.max(1))?;

        for (dst, &src) in block_ptrs
            .as_mut_slice::<u32>(ptrs_len)
            .iter_mut()
            .zip(mat.block_ptrs().iter())
        {
            *dst = src as u32;
        }

        let mut block_col_idx = ctx.alloc_shared::<u32>(num_blocks.max(1))?;

        if num_blocks > 0 {
            for (dst, &src) in block_col_idx
                .as_mut_slice::<u32>(num_blocks)
                .iter_mut()
                .zip(mat.block_col_idx().iter())
            {
                *dst = src as u32;
            }
        }

        let vals_len = mat.values().len();
        let mut values = ctx.alloc_shared::<f32>(vals_len.max(1))?;

        if vals_len > 0 {
            values
                .as_mut_slice::<f32>(vals_len)
                .copy_from_slice(mat.values());
        }

        Ok(Self {
            block_rows: mat.block_rows() as u32,
            block_cols: mat.block_cols() as u32,
            block_ptrs,
            block_col_idx,
            values,
        })
    }
}

struct GpuBlockSaLevel {
    n_fine: usize,
    n_coarse: usize,
    a: UploadedBcsr,
    p: UploadedBcsr,
    r: UploadedBcsr,
    inv_diag: SharedMetalBuffer,
    rhs_buf: SharedMetalBuffer,
    x_buf: SharedMetalBuffer,
    x_tmp_buf: SharedMetalBuffer,
    res_buf: SharedMetalBuffer,
    smooth_p0: BcsrSmoothParams,
    smooth_p1: BcsrSmoothParams,
    restrict_params: BcsrSpmvParams,
    prolong_params: BcsrSpmvParams,
}

struct MetalBlockSaGpu {
    ctx: &'static MetalContext,
    kernels: &'static MetalBlockSaKernels,
    levels: Vec<GpuBlockSaLevel>,
    coarse_rhs_buf: SharedMetalBuffer,
    coarse_x_buf: SharedMetalBuffer,
    coarse_n: usize,
    cpu_coarse_scratch: MemBuffer,
    gpu_cycles_executed: usize,
}

fn chebyshev_degree2_omegas(lambda_max: f64, smoother: BlockSaSmoother) -> (f32, f32) {
    match smoother {
        BlockSaSmoother::L1Jacobi { damping, .. } => (damping as f32, damping as f32),
        BlockSaSmoother::Chebyshev { lower_ratio, .. } => {
            let upper = (if lambda_max.is_finite() && lambda_max > 1e-6 {
                lambda_max
            } else {
                2.0
            }) * 1.05;
            let lower = (lower_ratio.clamp(0.05, 0.5) * upper).min(upper * 0.9);
            let center = 0.5 * (upper + lower);
            let half = 0.5 * (upper - lower);
            let cos_pi_4 = std::f64::consts::FRAC_1_SQRT_2;
            let r0 = center + half * cos_pi_4;
            let r1 = center - half * cos_pi_4;
            ((1.0 / r0) as f32, (1.0 / r1) as f32)
        }
    }
}

impl MetalBlockSaGpu {
    fn upload(
        cpu_amg: &BlockSaAmgPreconditioner<f32>,
        min_level_nodes: usize,
    ) -> Result<Self, MetalError> {
        if metal_disabled_by_env() {
            return Err(MetalError::Unavailable);
        }

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;

        if !ctx.has_unified_memory() {
            return Err(MetalError::Unavailable);
        }

        let kernels = MetalBlockSaKernels::global()?;
        let cpu_levels: &[BlockSaAmgLevel<f32>] = cpu_amg.levels();
        let mut gpu_levels = Vec::new();

        for lvl in cpu_levels {
            if lvl.matrix.nrows() < min_level_nodes {
                break;
            }

            let n_fine = lvl.matrix.nrows();
            let n_coarse = lvl.prolongator.ncols();
            let a = UploadedBcsr::upload(ctx, &lvl.matrix)?;
            let p = UploadedBcsr::upload(ctx, &lvl.prolongator)?;
            let r = UploadedBcsr::upload(ctx, &lvl.restrictor)?;

            let mut inv_diag = ctx.alloc_shared::<f32>(n_fine.max(1))?;
            inv_diag
                .as_mut_slice::<f32>(n_fine)
                .copy_from_slice(&lvl.smoother_inv_diag);

            let rhs_buf = ctx.alloc_shared::<f32>(n_fine.max(1))?;
            let x_buf = ctx.alloc_shared::<f32>(n_fine.max(1))?;
            let x_tmp_buf = ctx.alloc_shared::<f32>(n_fine.max(1))?;
            let res_buf = ctx.alloc_shared::<f32>(n_fine.max(1))?;

            let (omega_0, omega_1) =
                chebyshev_degree2_omegas(lvl.lambda_max, cpu_amg.options().smoother);

            let smooth_p0 = BcsrSmoothParams {
                nrows: n_fine as u32,
                block_rows: a.block_rows,
                block_cols: a.block_cols,
                omega: omega_0,
            };
            let smooth_p1 = BcsrSmoothParams {
                nrows: n_fine as u32,
                block_rows: a.block_rows,
                block_cols: a.block_cols,
                omega: omega_1,
            };
            let restrict_params = BcsrSpmvParams {
                nrows: n_coarse as u32,
                block_rows: r.block_rows,
                block_cols: r.block_cols,
                _pad: 0,
                alpha: 1.0,
                beta: 0.0,
                _pad2: 0,
                _pad3: 0,
            };
            let prolong_params = BcsrSpmvParams {
                nrows: n_fine as u32,
                block_rows: p.block_rows,
                block_cols: p.block_cols,
                _pad: 0,
                alpha: 1.0,
                beta: 1.0,
                _pad2: 0,
                _pad3: 0,
            };

            gpu_levels.push(GpuBlockSaLevel {
                n_fine,
                n_coarse,
                a,
                p,
                r,
                inv_diag,
                rhs_buf,
                x_buf,
                x_tmp_buf,
                res_buf,
                smooth_p0,
                smooth_p1,
                restrict_params,
                prolong_params,
            });
        }

        let Some(last) = gpu_levels.last() else {
            return Err(MetalError::InvalidArgument {
                message: "no Block SA-AMG level meets min_level_nodes cutoff".into(),
            });
        };

        let coarse_n = last.n_coarse;
        let coarse_rhs_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let coarse_x_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let cpu_coarse_scratch =
            MemBuffer::new(cpu_amg.cycle_scratch_req(gpu_levels.len(), Executor::Seq));

        Ok(Self {
            ctx,
            kernels,
            levels: gpu_levels,
            coarse_rhs_buf,
            coarse_x_buf,
            coarse_n,
            cpu_coarse_scratch,
            gpu_cycles_executed: 0,
        })
    }

    fn execute_vcycle(
        &mut self,
        cpu_amg: &BlockSaAmgPreconditioner<f32>,
        rhs: &[f32],
        x_out: &mut [f32],
    ) -> Result<(), SolveError> {
        let num_g = self.levels.len();
        let n0 = self.levels[0].n_fine;
        self.levels[0]
            .rhs_buf
            .as_mut_slice::<f32>(n0)
            .copy_from_slice(rhs);

        // 1. Batched downward V-cycle (pre-smooth + BCSR residual + BCSR restriction).
        {
            let mut bufs: Vec<[MetalBufferBinding<'_>; 7]> = Vec::with_capacity(num_g * 4);
            let mut buf_lens: Vec<usize> = Vec::with_capacity(num_g * 4);
            let mut bytes: Vec<MetalBytesBinding<'_>> = Vec::with_capacity(num_g * 4);
            let mut meta: Vec<(&MetalPipeline, usize)> = Vec::with_capacity(num_g * 4);

            for l in 0..num_g {
                let lvl = &self.levels[l];
                let next_rhs = if l + 1 < num_g {
                    &self.levels[l + 1].rhs_buf
                } else {
                    &self.coarse_rhs_buf
                };

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.inv_diag),
                    MetalBufferBinding::new(1, &lvl.rhs_buf),
                    MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(2, &lvl.x_tmp_buf),
                ]);
                buf_lens.push(3);
                bytes.push(MetalBytesBinding::from_pod(3, &lvl.smooth_p0));
                meta.push((&self.kernels.first_smooth, lvl.n_fine));

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.a.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.a.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.a.values),
                    MetalBufferBinding::new(3, &lvl.inv_diag),
                    MetalBufferBinding::new(4, &lvl.rhs_buf),
                    MetalBufferBinding::new(5, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(6, &lvl.x_buf),
                ]);
                buf_lens.push(7);
                bytes.push(MetalBytesBinding::from_pod(7, &lvl.smooth_p1));
                meta.push((&self.kernels.jacobi_smooth, lvl.n_fine));

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.a.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.a.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.a.values),
                    MetalBufferBinding::new(3, &lvl.x_buf),
                    MetalBufferBinding::new(4, &lvl.rhs_buf),
                    MetalBufferBinding::new(5, &lvl.res_buf),
                    MetalBufferBinding::new(5, &lvl.res_buf),
                ]);
                buf_lens.push(6);
                bytes.push(MetalBytesBinding::from_pod(6, &lvl.smooth_p0));
                meta.push((&self.kernels.residual, lvl.n_fine));

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.r.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.r.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.r.values),
                    MetalBufferBinding::new(3, &lvl.res_buf),
                    MetalBufferBinding::new(4, next_rhs),
                    MetalBufferBinding::new(4, next_rhs),
                    MetalBufferBinding::new(4, next_rhs),
                ]);
                buf_lens.push(5);
                bytes.push(MetalBytesBinding::from_pod(5, &lvl.restrict_params));
                meta.push((&self.kernels.spmv, lvl.n_coarse));
            }

            let mut specs = Vec::with_capacity(meta.len());

            for idx in 0..meta.len() {
                let (pipe, threads) = meta[idx];
                let tg = pipe.recommended_1d_threadgroup(threads);
                specs.push(MetalDispatchSpec {
                    pipeline: pipe,
                    buffers: &bufs[idx][..buf_lens[idx]],
                    bytes: &bytes[idx..idx + 1],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(threads),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: idx > 0,
                });
            }

            // SAFETY: All uploaded BCSR buffers were validated from `BcsrMat` invariants, every
            // buffer length matches `nrows` / `ncols`, and `&mut self` guarantees exclusive access.
            unsafe { self.ctx.execute_batch(&specs) }.map_err(|_| SolveError::OutOfRange)?;
        }

        // 2. Solve coarse cutoff directly out of Unified Memory on CPU (`FP64` Cholesky).
        let coarse_rhs = self.coarse_rhs_buf.as_slice::<f32>(self.coarse_n);
        let coarse_x = self.coarse_x_buf.as_mut_slice::<f32>(self.coarse_n);
        cpu_amg.solve_from_level(
            num_g,
            coarse_rhs,
            coarse_x,
            (
                Executor::Seq,
                Scratch::Growable(&mut self.cpu_coarse_scratch),
            ),
        )?;

        // 3. Batched upward V-cycle (GPU smoothed BCSR prolongation + reversed Chebyshev post-smooth).
        {
            let mut bufs: Vec<[MetalBufferBinding<'_>; 7]> = Vec::with_capacity(num_g * 3);
            let mut buf_lens: Vec<usize> = Vec::with_capacity(num_g * 3);
            let mut bytes: Vec<MetalBytesBinding<'_>> = Vec::with_capacity(num_g * 3);
            let mut meta: Vec<(&MetalPipeline, usize)> = Vec::with_capacity(num_g * 3);

            for l in (0..num_g).rev() {
                let lvl = &self.levels[l];
                let next_x = if l + 1 < num_g {
                    &self.levels[l + 1].x_buf
                } else {
                    &self.coarse_x_buf
                };

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.p.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.p.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.p.values),
                    MetalBufferBinding::new(3, next_x),
                    MetalBufferBinding::new(4, &lvl.x_buf),
                    MetalBufferBinding::new(4, &lvl.x_buf),
                    MetalBufferBinding::new(4, &lvl.x_buf),
                ]);
                buf_lens.push(5);
                bytes.push(MetalBytesBinding::from_pod(5, &lvl.prolong_params));
                meta.push((&self.kernels.spmv, lvl.n_fine));

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.a.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.a.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.a.values),
                    MetalBufferBinding::new(3, &lvl.inv_diag),
                    MetalBufferBinding::new(4, &lvl.rhs_buf),
                    MetalBufferBinding::new(5, &lvl.x_buf),
                    MetalBufferBinding::new(6, &lvl.x_tmp_buf),
                ]);
                buf_lens.push(7);
                bytes.push(MetalBytesBinding::from_pod(7, &lvl.smooth_p1));
                meta.push((&self.kernels.jacobi_smooth, lvl.n_fine));

                bufs.push([
                    MetalBufferBinding::new(0, &lvl.a.block_ptrs),
                    MetalBufferBinding::new(1, &lvl.a.block_col_idx),
                    MetalBufferBinding::new(2, &lvl.a.values),
                    MetalBufferBinding::new(3, &lvl.inv_diag),
                    MetalBufferBinding::new(4, &lvl.rhs_buf),
                    MetalBufferBinding::new(5, &lvl.x_tmp_buf),
                    MetalBufferBinding::new(6, &lvl.x_buf),
                ]);
                buf_lens.push(7);
                bytes.push(MetalBytesBinding::from_pod(7, &lvl.smooth_p0));
                meta.push((&self.kernels.jacobi_smooth, lvl.n_fine));
            }

            let mut specs = Vec::with_capacity(meta.len());

            for idx in 0..meta.len() {
                let (pipe, threads) = meta[idx];
                let tg = pipe.recommended_1d_threadgroup(threads);
                specs.push(MetalDispatchSpec {
                    pipeline: pipe,
                    buffers: &bufs[idx][..buf_lens[idx]],
                    bytes: &bytes[idx..idx + 1],
                    threadgroup_mem: &[],
                    dispatch_by_threadgroups: false,
                    grid: MtlSize::new_1d(threads),
                    threadgroup: MtlSize::new_1d(tg),
                    memory_barrier: idx > 0,
                });
            }

            // SAFETY: All uploaded BCSR buffers were validated and `&mut self` grants exclusive access.
            unsafe { self.ctx.execute_batch(&specs) }.map_err(|_| SolveError::OutOfRange)?;
        }

        x_out.copy_from_slice(self.levels[0].x_buf.as_slice::<f32>(n0));
        self.gpu_cycles_executed += 1;

        Ok(())
    }
}

/// Hybrid Unified-Memory Metal GPU / CPU `FP32` Block Smoothed-Aggregation AMG preconditioner.
///
/// Executes fine/intermediate `BcsrMat` Chebyshev smoothing, smoothed prolongation `P`, and
/// restriction `R` directly on Apple Silicon GPU in Unified Memory, solves the small coarse grid
/// in `FP64` Cholesky on CPU, and falls back transparently to CPU [`BlockSaAmgPreconditioner`]
/// when `CAULDRUN_DISABLE_METAL=1` is set or Metal is unavailable.
///
/// Implements both [`Preconditioner<f32>`] and [`Preconditioner<f64>`] (mixed-precision `FP32` GPU
/// V-cycle preconditioning for `FP64` `FlexibleCg` / `Cg`).
pub struct MetalBlockSaAmgPreconditioner {
    cpu_amg: BlockSaAmgPreconditioner<f32>,
    gpu: Option<Mutex<MetalBlockSaGpu>>,
}

impl MetalBlockSaAmgPreconditioner {
    /// Default scalar DOF cutoff below which levels execute on CPU cache rather than Metal GPU.
    pub const DEFAULT_GPU_MIN_LEVEL_NODES: usize = 1024;

    /// Build a [`MetalBlockSaAmgPreconditioner`] from a square [`BcsrMat<f32, P, I>`] with
    /// optional explicit near-nullspace modes (`near_nullspace`) and GPU level cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU [`BlockSaAmgPreconditioner`] setup fails. Metal upload
    /// failures fall back transparently to CPU execution.
    pub fn build<P: SparseIndex, I: SparseIndex>(
        fine: &BcsrMat<f32, P, I>,
        near_nullspace: Option<MatrixView<'_, f32>>,
        options: BlockSaAmgOptions,
        min_level_nodes: usize,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let cpu_amg = match near_nullspace {
            Some(ns) => {
                BlockSaAmgPreconditioner::build_with_near_nullspace(fine, ns, options, exec)?
            }
            None => BlockSaAmgPreconditioner::build(fine, options, exec)?,
        };

        let gpu = MetalBlockSaGpu::upload(&cpu_amg, min_level_nodes)
            .ok()
            .map(Mutex::new);

        Ok(Self { cpu_amg, gpu })
    }

    /// Build a [`MetalBlockSaAmgPreconditioner`] from an `f64` [`BcsrMat`] (converting operator
    /// and near-nullspace to `f32` for GPU-accelerated mixed-precision preconditioning).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if conversion or CPU hierarchy setup fails.
    pub fn build_from_f64<P: SparseIndex, I: SparseIndex>(
        fine: &BcsrMat<f64, P, I>,
        near_nullspace: Option<MatrixView<'_, f64>>,
        options: BlockSaAmgOptions,
        min_level_nodes: usize,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let vals32: Vec<f32> = fine.values().iter().map(|&v| v as f32).collect();
        let ptrs: Vec<usize> = fine.block_ptrs().iter().map(|p| p.to_usize()).collect();
        let cols: Vec<usize> = fine.block_col_idx().iter().map(|c| c.to_usize()).collect();
        let fine32 = BcsrMat::from_parts(
            fine.nrows(),
            fine.ncols(),
            fine.block_rows(),
            fine.block_cols(),
            ptrs,
            cols,
            vals32,
        )?;

        let ns32_data: Option<(Vec<f32>, usize, usize)> = near_nullspace.map(|ns| {
            let nrows = ns.nrows();
            let ncols = ns.ncols();
            let mut data = Vec::with_capacity(nrows * ncols);

            for c in 0..ncols {
                for r in 0..nrows {
                    data.push(ns[(r, c)] as f32);
                }
            }

            (data, nrows, ncols)
        });

        let ns32_view = match ns32_data {
            Some((ref data, nrows, ncols)) => Some(MatrixView::from_col_major(data, nrows, ncols)?),
            None => None,
        };

        Self::build(&fine32, ns32_view, options, min_level_nodes, exec)
    }

    /// Fine-level scalar operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    /// Whether fine/intermediate levels are executing on the Metal GPU.
    #[inline]
    pub fn is_using_metal(&self) -> bool {
        self.gpu.is_some()
    }

    /// Number of hierarchy levels executing on Metal GPU (`0` on CPU fallback).
    pub fn num_gpu_levels(&self) -> usize {
        self.gpu
            .as_ref()
            .and_then(|g| g.lock().ok().map(|guard| guard.levels.len()))
            .unwrap_or(0)
    }

    /// Number of GPU V-cycles executed so far.
    pub fn gpu_vcycles_executed(&self) -> usize {
        self.gpu
            .as_ref()
            .and_then(|g| g.lock().ok().map(|guard| guard.gpu_cycles_executed))
            .unwrap_or(0)
    }

    /// Borrow the underlying CPU [`BlockSaAmgPreconditioner<f32>`].
    #[inline]
    pub fn cpu_hierarchy(&self) -> &BlockSaAmgPreconditioner<f32> {
        &self.cpu_amg
    }

    fn apply_f32_slices(
        &self,
        r: &[f32],
        z: &mut [f32],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if let Some(ref gpu_lock) = self.gpu
            && let Ok(mut guard) = gpu_lock.lock()
        {
            return guard.execute_vcycle(&self.cpu_amg, r, z);
        }

        self.cpu_amg
            .solve_from_level(0, r, z, (exec, Scratch::Fixed(stack)))
    }
}

impl Preconditioner<f32> for MetalBlockSaAmgPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.cpu_amg.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, f32>,
        mut z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        match (r.as_slice(), z.as_mut_slice()) {
            (Some(rs), Some(zs)) => self.apply_f32_slices(rs, zs, exec, stack),
            _ => {
                let (r_buf, stack) = stack.make_with::<f32>(n, |i| r[i]);
                let (mut z_buf, stack) = stack.make_with::<f32>(n, |_| 0.0_f32);
                self.apply_f32_slices(&r_buf, &mut z_buf, exec, stack)?;

                for i in 0..n {
                    z[i] = z_buf[i];
                }

                Ok(())
            }
        }
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, f32>,
        z: VectorViewMut<'_, f32>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply(r, z, exec, stack)
    }
}

impl Preconditioner<f64> for MetalBlockSaAmgPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();
        let vecs = StackReq::new::<f32>(n).array(2);

        vecs.and(self.cpu_amg.apply_scratch_req(exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, f64>,
        mut z: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        let (r32, stack) = stack.make_with::<f32>(n, |i| r[i] as f32);
        let (mut z32, stack) = stack.make_with::<f32>(n, |_| 0.0_f32);
        self.apply_f32_slices(&r32, &mut z32, exec, stack)?;

        for i in 0..n {
            z[i] = f64::from(z32[i]);
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, f64>,
        z: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply(r, z, exec, stack)
    }
}
