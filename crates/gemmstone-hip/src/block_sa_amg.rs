//! AMD HIP/ROCm GPU-resident `FP32` Block Smoothed-Aggregation AMG
//! ([`HipBlockSaAmgPreconditioner`]) operating directly over [`BcsrMat`] levels with HIP BCSR
//! Chebyshev/`ℓ₁`-Jacobi smoothing, smoothed prolongation `x_fine += P x_coarse`, and restriction
//! `r_coarse = R r_fine`.
//!
//! Compiles cleanly on all platforms (including macOS without ROCm hardware) and falls back
//! transparently to CPU [`BlockSaAmgPreconditioner`] whenever HIP is unavailable or
//! `CAULDRUN_DISABLE_HIP=1`.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight, HipKernelArgs,
    HipPipeline, HipPod, PinnedHostBuffer, hip_disabled_by_env,
};
use gemmstone_core::{
    ConjTrans, Executor, MatrixView, MemBuffer, MemStack, Preconditioner, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    BcsrMat, BlockSaAmgLevel, BlockSaAmgOptions, BlockSaAmgPreconditioner, BlockSaSmoother,
    SparseIndex,
};

use crate::kernels::hip_alloc_guard;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HipBcsrSpmvParams {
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
struct HipBcsrSmoothParams {
    nrows: u32,
    block_rows: u32,
    block_cols: u32,
    omega: f32,
}

// SAFETY: Both structs are `#[repr(C)]` of `u32`/`f32` fields with no padding gaps.
unsafe impl HipPod for HipBcsrSpmvParams {}
unsafe impl HipPod for HipBcsrSmoothParams {}

const HIP_BLOCK_SA_AMG_SRC: &str = r#"
struct HipBcsrSpmvParams {
    unsigned int nrows;
    unsigned int block_rows;
    unsigned int block_cols;
    unsigned int _pad;
    float alpha;
    float beta;
    unsigned int _pad2;
    unsigned int _pad3;
};

struct HipBcsrSmoothParams {
    unsigned int nrows;
    unsigned int block_rows;
    unsigned int block_cols;
    float omega;
};

extern "C" __global__ __launch_bounds__(256) void hip_bcsr_spmv_f32(
    const unsigned int* block_ptrs,
    const unsigned int* block_col_idx,
    const float* values,
    const float* x,
    float* y,
    HipBcsrSpmvParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.nrows) { return; }
    unsigned int br = gid / p.block_rows;
    unsigned int lr = gid - br * p.block_rows;
    unsigned int s = block_ptrs[br];
    unsigned int e = block_ptrs[br + 1];
    unsigned int block_elems = p.block_rows * p.block_cols;
    float acc = 0.0f;
    for (unsigned int b = s; b < e; ++b) {
        unsigned int bc = block_col_idx[b];
        unsigned int x_base = bc * p.block_cols;
        unsigned int v_base = b * block_elems + lr * p.block_cols;
        for (unsigned int lc = 0u; lc < p.block_cols; ++lc) {
            acc = fmaf(values[v_base + lc], x[x_base + lc], acc);
        }
    }
    if (p.beta == 0.0f) {
        y[gid] = p.alpha * acc;
    } else if (p.beta == 1.0f) {
        y[gid] = fmaf(p.alpha, acc, y[gid]);
    } else {
        y[gid] = fmaf(p.alpha, acc, p.beta * y[gid]);
    }
}

extern "C" __global__ __launch_bounds__(256) void hip_bcsr_residual_f32(
    const unsigned int* block_ptrs,
    const unsigned int* block_col_idx,
    const float* values,
    const float* x,
    const float* b,
    float* r_out,
    HipBcsrSmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.nrows) { return; }
    unsigned int br = gid / p.block_rows;
    unsigned int lr = gid - br * p.block_rows;
    unsigned int s = block_ptrs[br];
    unsigned int e = block_ptrs[br + 1];
    unsigned int block_elems = p.block_rows * p.block_cols;
    float acc = 0.0f;
    for (unsigned int blk = s; blk < e; ++blk) {
        unsigned int bc = block_col_idx[blk];
        unsigned int x_base = bc * p.block_cols;
        unsigned int v_base = blk * block_elems + lr * p.block_cols;
        for (unsigned int lc = 0u; lc < p.block_cols; ++lc) {
            acc = fmaf(values[v_base + lc], x[x_base + lc], acc);
        }
    }
    r_out[gid] = b[gid] - acc;
}

extern "C" __global__ __launch_bounds__(256) void hip_bcsr_first_smooth_f32(
    const float* inv_diag,
    const float* b,
    float* x_out,
    HipBcsrSmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.nrows) { return; }
    x_out[gid] = p.omega * inv_diag[gid] * b[gid];
}

extern "C" __global__ __launch_bounds__(256) void hip_bcsr_jacobi_smooth_f32(
    const unsigned int* block_ptrs,
    const unsigned int* block_col_idx,
    const float* values,
    const float* inv_diag,
    const float* b,
    const float* x_in,
    float* x_out,
    HipBcsrSmoothParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.nrows) { return; }
    unsigned int br = gid / p.block_rows;
    unsigned int lr = gid - br * p.block_rows;
    unsigned int s = block_ptrs[br];
    unsigned int e = block_ptrs[br + 1];
    unsigned int block_elems = p.block_rows * p.block_cols;
    float ax = 0.0f;
    for (unsigned int blk = s; blk < e; ++blk) {
        unsigned int bc = block_col_idx[blk];
        unsigned int x_base = bc * p.block_cols;
        unsigned int v_base = blk * block_elems + lr * p.block_cols;
        for (unsigned int lc = 0u; lc < p.block_cols; ++lc) {
            ax = fmaf(values[v_base + lc], x_in[x_base + lc], ax);
        }
    }
    float res = b[gid] - ax;
    x_out[gid] = fmaf(p.omega * inv_diag[gid], res, x_in[gid]);
}
"#;

struct HipBlockSaKernels {
    spmv: Arc<HipPipeline>,
    residual: Arc<HipPipeline>,
    first_smooth: Arc<HipPipeline>,
    jacobi_smooth: Arc<HipPipeline>,
}

impl HipBlockSaKernels {
    fn global() -> Result<&'static Self, HipError> {
        static KERNELS: OnceLock<Result<HipBlockSaKernels, HipError>> = OnceLock::new();
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

        let res = KERNELS.get_or_init(|| {
            let names = [
                "hip_bcsr_spmv_f32",
                "hip_bcsr_residual_f32",
                "hip_bcsr_first_smooth_f32",
                "hip_bcsr_jacobi_smooth_f32",
            ];
            let mut it = ctx
                .compile_module_kernels(
                    "gemmstone_hip_block_sa_amg_v1",
                    HIP_BLOCK_SA_AMG_SRC,
                    &names,
                    &HipCompileOptions::fast_math(),
                )?
                .into_iter();
            let spmv = it.next().ok_or_else(|| HipError::CompileFailed {
                kernel: "hip_bcsr_spmv_f32".into(),
                message: "missing hip_bcsr_spmv_f32".into(),
            })?;
            let residual = it.next().ok_or_else(|| HipError::CompileFailed {
                kernel: "hip_bcsr_residual_f32".into(),
                message: "missing hip_bcsr_residual_f32".into(),
            })?;
            let first_smooth = it.next().ok_or_else(|| HipError::CompileFailed {
                kernel: "hip_bcsr_first_smooth_f32".into(),
                message: "missing hip_bcsr_first_smooth_f32".into(),
            })?;
            let jacobi_smooth = it.next().ok_or_else(|| HipError::CompileFailed {
                kernel: "hip_bcsr_jacobi_smooth_f32".into(),
                message: "missing hip_bcsr_jacobi_smooth_f32".into(),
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

struct UploadedHipBcsr {
    block_rows: u32,
    block_cols: u32,
    block_ptrs: HipBuffer,
    block_col_idx: HipBuffer,
    values: HipBuffer,
}

impl UploadedHipBcsr {
    fn upload(ctx: &HipContext, mat: &BcsrMat<f32, usize, usize>) -> Result<Self, HipError> {
        let num_blocks = mat.num_blocks();

        if mat.nrows() >= u32::MAX as usize
            || mat.ncols() >= u32::MAX as usize
            || num_blocks >= u32::MAX as usize
        {
            return Err(HipError::InvalidArgument {
                message: "BcsrMat dimensions exceed u32::MAX".into(),
            });
        }

        let ptrs_u32: Vec<u32> = mat.block_ptrs().iter().map(|&p| p as u32).collect();
        let cols_u32: Vec<u32> = mat.block_col_idx().iter().map(|&c| c as u32).collect();
        let block_ptrs = ctx.upload_device(&ptrs_u32)?;
        let block_col_idx = if cols_u32.is_empty() {
            ctx.alloc_device::<u32>(1)?
        } else {
            ctx.upload_device(&cols_u32)?
        };
        let values = if mat.values().is_empty() {
            ctx.alloc_device::<f32>(1)?
        } else {
            ctx.upload_device(mat.values())?
        };

        Ok(Self {
            block_rows: mat.block_rows() as u32,
            block_cols: mat.block_cols() as u32,
            block_ptrs,
            block_col_idx,
            values,
        })
    }
}

struct HipBlockSaLevel {
    n_fine: usize,
    n_coarse: usize,
    a: UploadedHipBcsr,
    p: UploadedHipBcsr,
    r: UploadedHipBcsr,
    inv_diag: HipBuffer,
    rhs_buf: HipBuffer,
    x_buf: HipBuffer,
    x_tmp_buf: HipBuffer,
    res_buf: HipBuffer,
    smooth_p0: HipBcsrSmoothParams,
    smooth_p1: HipBcsrSmoothParams,
    restrict_params: HipBcsrSpmvParams,
    prolong_params: HipBcsrSpmvParams,
}

struct HipBlockSaGpu {
    kernels: &'static HipBlockSaKernels,
    flight: HipFlight,
    levels: Vec<HipBlockSaLevel>,
    coarse_rhs_dev: HipBuffer,
    coarse_x_dev: HipBuffer,
    coarse_rhs_pin: PinnedHostBuffer,
    coarse_x_pin: PinnedHostBuffer,
    fine_rhs_pin: PinnedHostBuffer,
    fine_x_pin: PinnedHostBuffer,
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

impl HipBlockSaGpu {
    fn upload(
        cpu_amg: &BlockSaAmgPreconditioner<f32>,
        min_level_nodes: usize,
    ) -> Result<Self, HipError> {
        if hip_disabled_by_env() {
            return Err(HipError::Unavailable);
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let kernels = HipBlockSaKernels::global()?;
        let _alloc_guard = hip_alloc_guard();
        let flight = ctx.create_flight()?;

        let cpu_levels: &[BlockSaAmgLevel<f32>] = cpu_amg.levels();
        let mut gpu_levels = Vec::new();

        for lvl in cpu_levels {
            if lvl.matrix.nrows() < min_level_nodes {
                break;
            }

            let n_fine = lvl.matrix.nrows();
            let n_coarse = lvl.prolongator.ncols();
            let a = UploadedHipBcsr::upload(ctx, &lvl.matrix)?;
            let p = UploadedHipBcsr::upload(ctx, &lvl.prolongator)?;
            let r = UploadedHipBcsr::upload(ctx, &lvl.restrictor)?;
            let inv_diag = ctx.upload_device(&lvl.smoother_inv_diag)?;
            let rhs_buf = ctx.alloc_device::<f32>(n_fine.max(1))?;
            let x_buf = ctx.alloc_device::<f32>(n_fine.max(1))?;
            let x_tmp_buf = ctx.alloc_device::<f32>(n_fine.max(1))?;
            let res_buf = ctx.alloc_device::<f32>(n_fine.max(1))?;

            let (omega_0, omega_1) =
                chebyshev_degree2_omegas(lvl.lambda_max, cpu_amg.options().smoother);

            let smooth_p0 = HipBcsrSmoothParams {
                nrows: n_fine as u32,
                block_rows: a.block_rows,
                block_cols: a.block_cols,
                omega: omega_0,
            };
            let smooth_p1 = HipBcsrSmoothParams {
                nrows: n_fine as u32,
                block_rows: a.block_rows,
                block_cols: a.block_cols,
                omega: omega_1,
            };
            let restrict_params = HipBcsrSpmvParams {
                nrows: n_coarse as u32,
                block_rows: r.block_rows,
                block_cols: r.block_cols,
                _pad: 0,
                alpha: 1.0,
                beta: 0.0,
                _pad2: 0,
                _pad3: 0,
            };
            let prolong_params = HipBcsrSpmvParams {
                nrows: n_fine as u32,
                block_rows: p.block_rows,
                block_cols: p.block_cols,
                _pad: 0,
                alpha: 1.0,
                beta: 1.0,
                _pad2: 0,
                _pad3: 0,
            };

            gpu_levels.push(HipBlockSaLevel {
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
            return Err(HipError::InvalidArgument {
                message: "no Block SA-AMG level meets min_level_nodes cutoff".into(),
            });
        };

        let n0 = gpu_levels[0].n_fine;
        let coarse_n = last.n_coarse;
        let coarse_rhs_dev = ctx.alloc_device::<f32>(coarse_n.max(1))?;
        let coarse_x_dev = ctx.alloc_device::<f32>(coarse_n.max(1))?;
        let coarse_rhs_pin = ctx.alloc_pinned::<f32>(coarse_n.max(1))?;
        let coarse_x_pin = ctx.alloc_pinned::<f32>(coarse_n.max(1))?;
        let fine_rhs_pin = ctx.alloc_pinned::<f32>(n0.max(1))?;
        let fine_x_pin = ctx.alloc_pinned::<f32>(n0.max(1))?;
        let cpu_coarse_scratch =
            MemBuffer::new(cpu_amg.cycle_scratch_req(gpu_levels.len(), Executor::Seq));

        Ok(Self {
            kernels,
            flight,
            levels: gpu_levels,
            coarse_rhs_dev,
            coarse_x_dev,
            coarse_rhs_pin,
            coarse_x_pin,
            fine_rhs_pin,
            fine_x_pin,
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
        let block = Dim3::new_1d(256);

        self.fine_rhs_pin
            .as_mut_slice::<f32>(n0)
            .copy_from_slice(rhs);
        // SAFETY: `fine_rhs_pin` and `levels[0].rhs_buf` remain live through `flight.synchronize()`.
        unsafe {
            self.flight.upload_async(
                &self.fine_rhs_pin,
                &mut self.levels[0].rhs_buf,
                n0 * size_of::<f32>(),
            )
        }
        .map_err(|_| SolveError::OutOfRange)?;

        // 1. Downward pass on HIP GPU.
        for l in 0..num_g {
            let n_fine = self.levels[l].n_fine;
            let n_coarse = self.levels[l].n_coarse;
            let grid_f = Dim3::grid_1d_for(n_fine as u32, 256);
            let grid_c = Dim3::grid_1d_for(n_coarse as u32, 256);

            {
                let lvl = &self.levels[l];
                let mut args = HipKernelArgs::new();
                args.push_buffer(&lvl.inv_diag)
                    .push_buffer(&lvl.rhs_buf)
                    .push_buffer(&lvl.x_tmp_buf)
                    .push_pod(&lvl.smooth_p0);
                // SAFETY: All buffers were validated at upload and live across stream execution.
                unsafe {
                    self.flight
                        .launch(&self.kernels.first_smooth, grid_f, block, 0, &args)
                }
                .map_err(|_| SolveError::OutOfRange)?;

                let mut args2 = HipKernelArgs::new();
                args2
                    .push_buffer(&lvl.a.block_ptrs)
                    .push_buffer(&lvl.a.block_col_idx)
                    .push_buffer(&lvl.a.values)
                    .push_buffer(&lvl.inv_diag)
                    .push_buffer(&lvl.rhs_buf)
                    .push_buffer(&lvl.x_tmp_buf)
                    .push_buffer(&lvl.x_buf)
                    .push_pod(&lvl.smooth_p1);
                // SAFETY: Validated BCSR buffers; exclusive stream order.
                unsafe {
                    self.flight
                        .launch(&self.kernels.jacobi_smooth, grid_f, block, 0, &args2)
                }
                .map_err(|_| SolveError::OutOfRange)?;

                let mut args3 = HipKernelArgs::new();
                args3
                    .push_buffer(&lvl.a.block_ptrs)
                    .push_buffer(&lvl.a.block_col_idx)
                    .push_buffer(&lvl.a.values)
                    .push_buffer(&lvl.x_buf)
                    .push_buffer(&lvl.rhs_buf)
                    .push_buffer(&lvl.res_buf)
                    .push_pod(&lvl.smooth_p0);
                // SAFETY: Validated BCSR buffers; exclusive stream order.
                unsafe {
                    self.flight
                        .launch(&self.kernels.residual, grid_f, block, 0, &args3)
                }
                .map_err(|_| SolveError::OutOfRange)?;
            }

            let next_rhs = if l + 1 < num_g {
                &self.levels[l + 1].rhs_buf
            } else {
                &self.coarse_rhs_dev
            };
            let lvl = &self.levels[l];
            let mut args4 = HipKernelArgs::new();
            args4
                .push_buffer(&lvl.r.block_ptrs)
                .push_buffer(&lvl.r.block_col_idx)
                .push_buffer(&lvl.r.values)
                .push_buffer(&lvl.res_buf)
                .push_buffer(next_rhs)
                .push_pod(&lvl.restrict_params);
            // SAFETY: Validated BCSR restrictor; exclusive stream order.
            unsafe {
                self.flight
                    .launch(&self.kernels.spmv, grid_c, block, 0, &args4)
            }
            .map_err(|_| SolveError::OutOfRange)?;
        }

        // SAFETY: `coarse_rhs_dev` and `coarse_rhs_pin` remain live through `flight.synchronize()`.
        unsafe {
            self.flight.download_async(
                &self.coarse_rhs_dev,
                &mut self.coarse_rhs_pin,
                self.coarse_n * size_of::<f32>(),
            )
        }
        .map_err(|_| SolveError::OutOfRange)?;
        self.flight
            .synchronize()
            .map_err(|_| SolveError::OutOfRange)?;

        // 2. CPU coarse FP64 Cholesky solve.
        let c_rhs = self.coarse_rhs_pin.as_slice::<f32>(self.coarse_n);
        let c_x = self.coarse_x_pin.as_mut_slice::<f32>(self.coarse_n);
        cpu_amg.solve_from_level(
            num_g,
            c_rhs,
            c_x,
            (
                Executor::Seq,
                Scratch::Growable(&mut self.cpu_coarse_scratch),
            ),
        )?;

        // SAFETY: `coarse_x_pin` and `coarse_x_dev` remain live through `flight.synchronize()`.
        unsafe {
            self.flight.upload_async(
                &self.coarse_x_pin,
                &mut self.coarse_x_dev,
                self.coarse_n * size_of::<f32>(),
            )
        }
        .map_err(|_| SolveError::OutOfRange)?;

        // 3. Upward pass on HIP GPU.
        for l in (0..num_g).rev() {
            let n_fine = self.levels[l].n_fine;
            let grid_f = Dim3::grid_1d_for(n_fine as u32, 256);
            let next_x = if l + 1 < num_g {
                &self.levels[l + 1].x_buf
            } else {
                &self.coarse_x_dev
            };
            let lvl = &self.levels[l];

            let mut args_p = HipKernelArgs::new();
            args_p
                .push_buffer(&lvl.p.block_ptrs)
                .push_buffer(&lvl.p.block_col_idx)
                .push_buffer(&lvl.p.values)
                .push_buffer(next_x)
                .push_buffer(&lvl.x_buf)
                .push_pod(&lvl.prolong_params);
            // SAFETY: Validated BCSR prolongator; exclusive stream order.
            unsafe {
                self.flight
                    .launch(&self.kernels.spmv, grid_f, block, 0, &args_p)
            }
            .map_err(|_| SolveError::OutOfRange)?;

            let mut args_s1 = HipKernelArgs::new();
            args_s1
                .push_buffer(&lvl.a.block_ptrs)
                .push_buffer(&lvl.a.block_col_idx)
                .push_buffer(&lvl.a.values)
                .push_buffer(&lvl.inv_diag)
                .push_buffer(&lvl.rhs_buf)
                .push_buffer(&lvl.x_buf)
                .push_buffer(&lvl.x_tmp_buf)
                .push_pod(&lvl.smooth_p1);
            // SAFETY: Validated BCSR matrix; exclusive stream order.
            unsafe {
                self.flight
                    .launch(&self.kernels.jacobi_smooth, grid_f, block, 0, &args_s1)
            }
            .map_err(|_| SolveError::OutOfRange)?;

            let mut args_s0 = HipKernelArgs::new();
            args_s0
                .push_buffer(&lvl.a.block_ptrs)
                .push_buffer(&lvl.a.block_col_idx)
                .push_buffer(&lvl.a.values)
                .push_buffer(&lvl.inv_diag)
                .push_buffer(&lvl.rhs_buf)
                .push_buffer(&lvl.x_tmp_buf)
                .push_buffer(&lvl.x_buf)
                .push_pod(&lvl.smooth_p0);
            // SAFETY: Validated BCSR matrix; exclusive stream order.
            unsafe {
                self.flight
                    .launch(&self.kernels.jacobi_smooth, grid_f, block, 0, &args_s0)
            }
            .map_err(|_| SolveError::OutOfRange)?;
        }

        // SAFETY: `levels[0].x_buf` and `fine_x_pin` remain live through `flight.synchronize()`.
        unsafe {
            self.flight.download_async(
                &self.levels[0].x_buf,
                &mut self.fine_x_pin,
                n0 * size_of::<f32>(),
            )
        }
        .map_err(|_| SolveError::OutOfRange)?;
        self.flight
            .synchronize()
            .map_err(|_| SolveError::OutOfRange)?;

        x_out.copy_from_slice(self.fine_x_pin.as_slice::<f32>(n0));
        self.gpu_cycles_executed += 1;

        Ok(())
    }
}

/// Hybrid AMD HIP GPU / CPU `FP32` Block Smoothed-Aggregation AMG preconditioner.
///
/// Compiles cleanly on all platforms (including macOS without ROCm hardware) and falls back
/// transparently to CPU [`BlockSaAmgPreconditioner`] when HIP is unavailable or
/// `CAULDRUN_DISABLE_HIP=1`. Implements both [`Preconditioner<f32>`] and [`Preconditioner<f64>`].
pub struct HipBlockSaAmgPreconditioner {
    cpu_amg: BlockSaAmgPreconditioner<f32>,
    gpu: Option<Mutex<HipBlockSaGpu>>,
}

impl HipBlockSaAmgPreconditioner {
    /// Default scalar DOF threshold for offloading Block SA-AMG levels to HIP GPU.
    pub const DEFAULT_GPU_MIN_LEVEL_NODES: usize = 2048;

    /// Build a [`HipBlockSaAmgPreconditioner`] from a square [`BcsrMat<f32, P, I>`] with optional
    /// near-nullspace modes and GPU level cutoff.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CPU [`BlockSaAmgPreconditioner`] setup fails.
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

        let gpu = HipBlockSaGpu::upload(&cpu_amg, min_level_nodes)
            .ok()
            .map(Mutex::new);

        Ok(Self { cpu_amg, gpu })
    }

    /// Fine-level scalar operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.cpu_amg.dim()
    }

    /// Whether fine/intermediate levels are executing on a HIP GPU.
    #[inline]
    pub fn is_using_hip(&self) -> bool {
        self.gpu.is_some()
    }

    /// Number of hierarchy levels executing on HIP GPU (`0` on CPU fallback).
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

impl Preconditioner<f32> for HipBlockSaAmgPreconditioner {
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

impl Preconditioner<f64> for HipBlockSaAmgPreconditioner {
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
