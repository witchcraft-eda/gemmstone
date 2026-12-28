//! Metal Shading Language kernels, ABI parameter structs, and cached compute pipelines for
//! [`super::MetalFrontalOffload`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalContext, MetalError, MetalPipeline, MetalPod, SharedMetalArena,
};

pub(super) const GEMM_SYRK_TILE_DIM: usize = 32;
pub(super) const FP32_TG_THREADS: usize = 128;
pub(super) const DS_TG_DIM: usize = 8;
pub(super) const TRSM_TILE_DIM: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontalGemmF32Params {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) a_row_off: u32,
    pub(super) a_col_off: u32,
    pub(super) b_row_off: u32,
    pub(super) b_col_off: u32,
    pub(super) c_row_off: u32,
    pub(super) c_col_off: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontalGemmDsParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) a_row_off: u32,
    pub(super) a_col_off: u32,
    pub(super) b_row_off: u32,
    pub(super) b_col_off: u32,
    pub(super) c_row_off: u32,
    pub(super) c_col_off: u32,
    pub(super) alpha: [f32; 2],
    pub(super) beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontalSyrkF32Params {
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldc: u32,
    pub(super) a_row_off: u32,
    pub(super) a_col_off: u32,
    pub(super) c_row_off: u32,
    pub(super) c_col_off: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
    pub(super) _pad0: u32,
    pub(super) _pad1: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontalSyrkDsParams {
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldc: u32,
    pub(super) a_row_off: u32,
    pub(super) a_col_off: u32,
    pub(super) c_row_off: u32,
    pub(super) c_col_off: u32,
    pub(super) alpha: [f32; 2],
    pub(super) beta: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontalTrsmParams {
    pub(super) m: u32,
    pub(super) k: u32,
    pub(super) ldl: u32,
    pub(super) ldb: u32,
    pub(super) l_row_off: u32,
    pub(super) l_col_off: u32,
    pub(super) b_row_off: u32,
    pub(super) b_col_off: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FrontalGemmF32Params>() == 64);
    assert!(std::mem::size_of::<FrontalGemmDsParams>() == 64);
    assert!(std::mem::align_of::<FrontalGemmDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, alpha) == 48);
    assert!(std::mem::offset_of!(FrontalGemmDsParams, beta) == 56);

    assert!(std::mem::size_of::<FrontalSyrkF32Params>() == 48);
    assert!(std::mem::size_of::<FrontalSyrkDsParams>() == 48);
    assert!(std::mem::align_of::<FrontalSyrkDsParams>() == 8);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, alpha) == 32);
    assert!(std::mem::offset_of!(FrontalSyrkDsParams, beta) == 40);

    assert!(std::mem::size_of::<FrontalTrsmParams>() == 32);
};

// SAFETY: Every params struct above is `#[repr(C)]` composed exclusively of initialized
// `u32`/`f32`/`[f32; 2]` fields with explicit padding and compile-time size/offset assertions.
unsafe impl MetalPod for FrontalGemmF32Params {}
unsafe impl MetalPod for FrontalGemmDsParams {}
unsafe impl MetalPod for FrontalSyrkF32Params {}
unsafe impl MetalPod for FrontalSyrkDsParams {}
unsafe impl MetalPod for FrontalTrsmParams {}

const FRONTAL_MSL_BODY: &str = include_str!("../../shaders/frontal_kernels.metal");

pub(super) struct FrontalPipelines {
    pub(super) gemm_f32: Arc<MetalPipeline>,
    pub(super) gemm_ds: Arc<MetalPipeline>,
    pub(super) syrk_f32: Arc<MetalPipeline>,
    pub(super) syrk_ds: Arc<MetalPipeline>,
    pub(super) trsm_f32: Arc<MetalPipeline>,
    pub(super) trsm_ds: Arc<MetalPipeline>,
}

static FRONTAL_PIPELINES: OnceLock<Result<FrontalPipelines, String>> = OnceLock::new();

pub(super) fn frontal_pipelines(
    ctx: &MetalContext,
) -> Result<&'static FrontalPipelines, MetalError> {
    let res = FRONTAL_PIPELINES.get_or_init(|| {
        let src = format!(
            "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n{DS_FLOAT2_MSL_HEADER}\n{FRONTAL_MSL_BODY}"
        );
        let names = [
            "frontal_gemm_f32",
            "frontal_gemm_ds",
            "frontal_syrk_lower_f32",
            "frontal_syrk_lower_ds",
            "frontal_trsm_right_lower_trans_f32",
            "frontal_trsm_right_lower_trans_ds",
        ];

        // Compile with `fast_math = false` so Knuth/Dekker EFTs in `ds_float2` retain exact IEEE rounding.
        let pipes = ctx
            .compile_library_kernels_with_options("gemmstone_frontal_msl_v2", &src, &names, false)
            .map_err(|e| e.to_string())?;
        let [gemm_f32, gemm_ds, syrk_f32, syrk_ds, trsm_f32, trsm_ds]: [Arc<MetalPipeline>; 6] =
            pipes
                .try_into()
                .map_err(|_| "expected 6 frontal MSL pipelines".to_string())?;

        Ok(FrontalPipelines {
            gemm_f32,
            gemm_ds,
            syrk_f32,
            syrk_ds,
            trsm_f32,
            trsm_ds,
        })
    });

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: "frontal".into(),
        message: msg.clone(),
    })
}

pub(super) struct FrontalGpuState {
    pub(super) ctx: &'static MetalContext,
    pub(super) pipes: &'static FrontalPipelines,
    pub(super) arena: SharedMetalArena,
}

impl FrontalGpuState {
    #[inline]
    pub(super) fn supports_fp32_simdgroup(&self, pipe: &MetalPipeline) -> bool {
        pipe.thread_execution_width() == 32 && pipe.max_threads_per_threadgroup() >= FP32_TG_THREADS
    }
}
