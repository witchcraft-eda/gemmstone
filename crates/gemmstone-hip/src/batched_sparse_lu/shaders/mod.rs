//! Runtime-compiled (`hiprtc`) `wave32`-friendly AMD HIP C++ kernels and `OnceLock`-cached
//! pipelines for [`super::HipBatchedSparseLu`] across `Fp32`, `DoubleSingle` (via
//! [`cauldrun_hip::DS_FLOAT2_HIP_HEADER`]), `Fp64`, `Complex32`, `DoubleSingleComplex`, and
//! `Complex64`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, HipCompileOptions, HipContext, HipError, HipPipeline, HipPod,
};

use super::HipBatchedSparsePrecision;

/// Uniform parameter block passed by value to every batched sparse LU HIP kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BatchedSparseLuParams {
    pub(super) n: u32,
    pub(super) nnz: u32,
    pub(super) num_slots: u32,
    pub(super) batch_size: u32,
    pub(super) slot_stride: u32,
    pub(super) work_stride: u32,
    pub(super) lane_offset: u32,
    pub(super) nrhs: u32,
    pub(super) mode: u32,
    pub(super) min_pivot_f32: f32,
    pub(super) min_pivot_f64: f64,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedSparseLuParams>() == 48);
    assert!(std::mem::align_of::<BatchedSparseLuParams>() == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, n) == 0);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nnz) == 4);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, num_slots) == 8);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, batch_size) == 12);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, slot_stride) == 16);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, work_stride) == 20);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, lane_offset) == 24);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, nrhs) == 28);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, mode) == 32);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f32) == 36);
    assert!(std::mem::offset_of!(BatchedSparseLuParams, min_pivot_f64) == 40);
};

// SAFETY: `BatchedSparseLuParams` is `#[repr(C)]` composed solely of initialized `u32`, `f32`,
// and `f64` fields with zero implicit padding bytes and every bit pattern valid.
unsafe impl HipPod for BatchedSparseLuParams {}

/// Kernel execution mode: fused scatter + Doolittle LU factorization + multi-RHS triangular solve.
pub(super) const MODE_FACTOR_AND_SOLVE: u32 = 0;

/// Kernel execution mode: fused scatter + Doolittle LU factorization into persistent VRAM slots.
pub(super) const MODE_FACTOR_ONLY: u32 = 1;

/// Kernel execution mode: multi-RHS row-permute + triangular solve + col-unpermute from VRAM slots.
pub(super) const MODE_SOLVE_ONLY: u32 = 2;

/// Kernel execution mode: fused scatter + LU + solve without writing factored slots back to VRAM.
pub(super) const MODE_FACTOR_AND_SOLVE_NO_STORE: u32 = 3;

/// Maximum `64 KiB` LDS budget per `wave32` workgroup on RDNA 4 (`gfx1201`).
pub(super) const LDS_BUDGET_BYTES: usize = 65_536;

const SPARSE_COMMON_HIP: &str = r#"
struct BatchedSparseLuParams {
    unsigned int n;
    unsigned int nnz;
    unsigned int num_slots;
    unsigned int batch_size;
    unsigned int slot_stride;
    unsigned int work_stride;
    unsigned int lane_offset;
    unsigned int nrhs;
    unsigned int mode;
    float min_pivot_f32;
    double min_pivot_f64;
};

static_assert(sizeof(BatchedSparseLuParams) == 48, "BatchedSparseLuParams ABI size");
static_assert(sizeof(uint2) == 8, "uint2 ABI size");

// Bank-conflict-free XOR swizzle for 32-lane wave32 split-planar LDS rows:
// `(row << 5) + (lane ^ (row & 31u))` maps lanes 0..31 bijectively across all 32 LDS banks.
__device__ __forceinline__ unsigned int lds_swiz32(unsigned int row, unsigned int lane) {
    return (row << 5) + (lane ^ (row & 31u));
}
"#;

mod ds_hip;
mod fast_hip;

use ds_hip::SPARSE_DS_BODY_HIP;
use fast_hip::SPARSE_FAST_HIP;

pub(super) struct SparseLuPipelines {
    pub(super) real_f32: Arc<HipPipeline>,
    pub(super) real_ds: Arc<HipPipeline>,
    pub(super) real_ds_vopd2x: Arc<HipPipeline>,
    pub(super) real_f64: Arc<HipPipeline>,
    pub(super) cplx_f32: Arc<HipPipeline>,
    pub(super) cplx_ds: Arc<HipPipeline>,
    pub(super) cplx_f64: Arc<HipPipeline>,
    pub(super) lds_f32: Arc<HipPipeline>,
    pub(super) lds_c32: Arc<HipPipeline>,
    pub(super) lds_ds: Arc<HipPipeline>,
    pub(super) lds_dsc: Arc<HipPipeline>,
}

static SPARSE_LU_PIPES: OnceLock<Result<SparseLuPipelines, HipError>> = OnceLock::new();

pub(super) fn sparse_lu_pipelines(
    ctx: &HipContext,
) -> Result<&'static SparseLuPipelines, HipError> {
    let res = SPARSE_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{SPARSE_COMMON_HIP}\n{SPARSE_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_sparse_lu_fast_v3",
                &fast_src,
                &[
                    "batched_sparse_lu_f32",
                    "batched_sparse_lu_f64",
                    "batched_sparse_lu_c32",
                    "batched_sparse_lu_c64",
                    "batched_sparse_lu_lds_f32",
                    "batched_sparse_lu_lds_c32",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();

        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{SPARSE_COMMON_HIP}\n{SPARSE_DS_BODY_HIP}");
        let ds_opts = HipCompileOptions::strict_ieee()
            .with_flag("-mllvm")
            .with_flag("-amdgpu-enable-vopd=true");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_sparse_lu_ds_v3",
                &ds_src,
                &[
                    "batched_sparse_lu_ds",
                    "batched_sparse_lu_dsc",
                    "batched_sparse_lu_lds_ds",
                    "batched_sparse_lu_lds_dsc",
                    "batched_sparse_lu_ds_vopd2x",
                ],
                &ds_opts,
            )?
            .into_iter();

        Ok(SparseLuPipelines {
            real_f32: fast_it.next().expect("batched_sparse_lu_f32"),
            real_f64: fast_it.next().expect("batched_sparse_lu_f64"),
            cplx_f32: fast_it.next().expect("batched_sparse_lu_c32"),
            cplx_f64: fast_it.next().expect("batched_sparse_lu_c64"),
            lds_f32: fast_it.next().expect("batched_sparse_lu_lds_f32"),
            lds_c32: fast_it.next().expect("batched_sparse_lu_lds_c32"),
            real_ds: ds_it.next().expect("batched_sparse_lu_ds"),
            cplx_ds: ds_it.next().expect("batched_sparse_lu_dsc"),
            lds_ds: ds_it.next().expect("batched_sparse_lu_lds_ds"),
            lds_dsc: ds_it.next().expect("batched_sparse_lu_lds_dsc"),
            real_ds_vopd2x: ds_it.next().expect("batched_sparse_lu_ds_vopd2x"),
        })
    });

    res.as_ref().map_err(Clone::clone)
}

impl SparseLuPipelines {
    #[inline]
    pub(super) fn select(&self, precision: HipBatchedSparsePrecision) -> &Arc<HipPipeline> {
        match precision {
            HipBatchedSparsePrecision::Fp32 => &self.real_f32,
            HipBatchedSparsePrecision::DoubleSingle => &self.real_ds,
            HipBatchedSparsePrecision::Fp64 => &self.real_f64,
            HipBatchedSparsePrecision::Complex32 => &self.cplx_f32,
            HipBatchedSparsePrecision::DoubleSingleComplex => &self.cplx_ds,
            HipBatchedSparsePrecision::Complex64 => &self.cplx_f64,
            HipBatchedSparsePrecision::Auto => unreachable!("precision must be resolved first"),
        }
    }

    /// Choose Tier-1 `64 KiB` XOR-swizzled Full-LDS `wave32` kernel when `(num_slots + n)` fits
    /// in `64 KiB` LDS (and either factoring or solving multi-RHS), else Tier-2 (using 2x-ILP
    /// VOPD `ds_float2` for `DoubleSingle` batches >= 64 lanes).
    /// Returns `(pipeline, grid_blocks, block_size, dynamic_lds_bytes)`.
    #[inline]
    pub(super) fn select_with_lds(
        &self,
        precision: HipBatchedSparsePrecision,
        num_slots: usize,
        n: usize,
        batch_size: usize,
        mode: u32,
        nrhs: usize,
    ) -> (&Arc<HipPipeline>, u32, u32, u32) {
        let elem = precision.elem_bytes();
        let lds_bytes = num_slots
            .saturating_add(n)
            .saturating_mul(32)
            .saturating_mul(elem);
        let prefer_lds = mode != MODE_SOLVE_ONLY || nrhs > 1;

        if prefer_lds && lds_bytes > 0 && lds_bytes <= LDS_BUDGET_BYTES {
            let lds_pipe = match precision {
                HipBatchedSparsePrecision::Fp32 => Some(&self.lds_f32),
                HipBatchedSparsePrecision::DoubleSingle => Some(&self.lds_ds),
                HipBatchedSparsePrecision::Complex32 => Some(&self.lds_c32),
                HipBatchedSparsePrecision::DoubleSingleComplex => Some(&self.lds_dsc),
                HipBatchedSparsePrecision::Fp64
                | HipBatchedSparsePrecision::Complex64
                | HipBatchedSparsePrecision::Auto => None,
            };

            if let Some(pipe) = lds_pipe {
                let grid = (batch_size as u32).div_ceil(32);
                return (pipe, grid, 32u32, lds_bytes as u32);
            }
        }

        if precision == HipBatchedSparsePrecision::DoubleSingle
            && batch_size >= 64
            && self.real_ds_vopd2x.max_threads_per_block() >= 64
        {
            // Each wave32 (32 threads) processes 64 circuits (2 per thread), so 64-thread blocks
            // process 128 circuits per workgroup with 100% coalesced wave32 loads/stores.
            let grid = (batch_size as u32).div_ceil(128);
            return (&self.real_ds_vopd2x, grid, 64u32, 0u32);
        }

        let pipe = self.select(precision);
        let blk = wave32_block_size(pipe, batch_size, precision);
        let grid = (batch_size as u32).div_ceil(blk);
        (pipe, grid, blk, 0u32)
    }
}

/// Select a `wave32`-friendly (`64` or `128`) block size for `pipe`, respecting register pressure
/// on double-single / FP64 kernels and hardware block limits.
#[inline]
pub(super) fn wave32_block_size(
    pipe: &HipPipeline,
    batch_size: usize,
    precision: HipBatchedSparsePrecision,
) -> u32 {
    let max_blk = pipe.max_threads_per_block().max(1);
    let preferred = match precision {
        HipBatchedSparsePrecision::DoubleSingle
        | HipBatchedSparsePrecision::DoubleSingleComplex
        | HipBatchedSparsePrecision::Fp64
        | HipBatchedSparsePrecision::Complex64 => 64usize,
        _ if batch_size <= 128 => 64usize,
        _ => 128usize,
    };

    preferred.min(max_blk).max(1) as u32
}
