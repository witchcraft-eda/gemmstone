//! Runtime-compiled (`hiprtc`) AMD HIP C++ kernels, parameter ABI layout, and `OnceLock`-cached
//! pipelines for [`super::HipWmmaGemm`] and [`super::HipWmmaGmresIr`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{HipCompileOptions, HipContext, HipError, HipPipeline, HipPod};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct WmmaGemmParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) alpha: f32,
    pub(super) beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct LuPanelParams {
    pub(super) n: u32,
    pub(super) k0: u32,
    pub(super) kb: u32,
    pub(super) rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct LuPanelCfg {
    pub(super) tiny_piv: f32,
    pub(super) tiny_pert: f32,
    pub(super) allow_pivot_perturbation: u32,
    pub(super) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct PackPanelParams {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) src_ld: u32,
    pub(super) dst_ld: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct WmmaInt8GemmParams {
    pub(super) m: u32,
    pub(super) n: u32,
    pub(super) k: u32,
    pub(super) lda: u32,
    pub(super) ldb: u32,
    pub(super) ldc: u32,
    pub(super) accum: u32,
    pub(super) _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<WmmaGemmParams>() == 32);
    assert!(std::mem::size_of::<LuPanelParams>() == 16);
    assert!(std::mem::size_of::<LuPanelCfg>() == 16);
    assert!(std::mem::size_of::<PackPanelParams>() == 16);
    assert!(std::mem::size_of::<WmmaInt8GemmParams>() == 32);
};

// SAFETY: All five structs are `#[repr(C)]` of 32-bit `u32`/`f32` words with zero padding gaps.
unsafe impl HipPod for WmmaGemmParams {}
unsafe impl HipPod for LuPanelParams {}
unsafe impl HipPod for LuPanelCfg {}
unsafe impl HipPod for PackPanelParams {}
unsafe impl HipPod for WmmaInt8GemmParams {}

const WMMA_GEMM_HIP: &str = include_str!("../../shaders/wmma_gmres_ir_kernels.hip");

pub(super) struct WmmaPipelines {
    pub(super) gemm_f16: Arc<HipPipeline>,
    pub(super) gemm_bf16: Arc<HipPipeline>,
    pub(super) gemm_fp8: Arc<HipPipeline>,
    pub(super) gemm_f16_u16: Arc<HipPipeline>,
    pub(super) gemm_bf16_u16: Arc<HipPipeline>,
    pub(super) gemm_fp8_u8: Arc<HipPipeline>,
    pub(super) gemm_i8_i32: Arc<HipPipeline>,
    pub(super) pack_f16: Arc<HipPipeline>,
    pub(super) pack_bf16: Arc<HipPipeline>,
    pub(super) pack_fp8: Arc<HipPipeline>,
    pub(super) pack_panel_f16: Arc<HipPipeline>,
    pub(super) pack_panel_bf16: Arc<HipPipeline>,
    pub(super) pack_panel_fp8: Arc<HipPipeline>,
    pub(super) lu_init_piv: Arc<HipPipeline>,
    pub(super) lu_factor_panel: Arc<HipPipeline>,
    pub(super) lu_apply_swaps: Arc<HipPipeline>,
    pub(super) lu_trsm_u12: Arc<HipPipeline>,
}

static WMMA_PIPES: OnceLock<Result<WmmaPipelines, HipError>> = OnceLock::new();

pub(super) fn wmma_pipelines(ctx: &HipContext) -> Result<&'static WmmaPipelines, HipError> {
    let res = WMMA_PIPES.get_or_init(|| {
        let mut it = ctx
            .compile_module_kernels(
                "gemmstone_hip_wmma_gemm_v11",
                WMMA_GEMM_HIP,
                &[
                    "wmma_gemm_f16_f32",
                    "wmma_gemm_bf16_f32",
                    "wmma_gemm_fp8_f32",
                    "wmma_gemm_f16_u16_f32",
                    "wmma_gemm_bf16_u16_f32",
                    "wmma_gemm_fp8_u8_f32",
                    "wmma_gemm_i8_i32",
                    "pack_f32_to_f16_u16",
                    "pack_f32_to_bf16_u16",
                    "pack_f32_to_fp8_u8",
                    "pack_panel_f32_to_f16_u16",
                    "pack_panel_f32_to_bf16_u16",
                    "pack_panel_f32_to_fp8_u8",
                    "lu_init_piv_f32",
                    "lu_factor_panel_f32",
                    "lu_apply_swaps_f32",
                    "lu_trsm_u12_f32",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();

        Ok(WmmaPipelines {
            gemm_f16: it.next().expect("wmma_gemm_f16_f32"),
            gemm_bf16: it.next().expect("wmma_gemm_bf16_f32"),
            gemm_fp8: it.next().expect("wmma_gemm_fp8_f32"),
            gemm_f16_u16: it.next().expect("wmma_gemm_f16_u16_f32"),
            gemm_bf16_u16: it.next().expect("wmma_gemm_bf16_u16_f32"),
            gemm_fp8_u8: it.next().expect("wmma_gemm_fp8_u8_f32"),
            gemm_i8_i32: it.next().expect("wmma_gemm_i8_i32"),
            pack_f16: it.next().expect("pack_f32_to_f16_u16"),
            pack_bf16: it.next().expect("pack_f32_to_bf16_u16"),
            pack_fp8: it.next().expect("pack_f32_to_fp8_u8"),
            pack_panel_f16: it.next().expect("pack_panel_f32_to_f16_u16"),
            pack_panel_bf16: it.next().expect("pack_panel_f32_to_bf16_u16"),
            pack_panel_fp8: it.next().expect("pack_panel_f32_to_fp8_u8"),
            lu_init_piv: it.next().expect("lu_init_piv_f32"),
            lu_factor_panel: it.next().expect("lu_factor_panel_f32"),
            lu_apply_swaps: it.next().expect("lu_apply_swaps_f32"),
            lu_trsm_u12: it.next().expect("lu_trsm_u12_f32"),
        })
    });

    res.as_ref().map_err(Clone::clone)
}
