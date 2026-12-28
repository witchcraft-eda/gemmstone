//! Runtime-compiled (`hiprtc`) AMD HIP C++ kernels, parameter ABI layout, and `OnceLock`-cached
//! pipelines for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    DS_FLOAT2_HIP_HEADER, HipCompileOptions, HipContext, HipError, HipPipeline, HipPod,
};

use crate::kernels::HipGpuPrecision;

/// Maximum `64 KiB` dynamic LDS budget per `wave32` workgroup on RDNA 4 (`gfx1201`).
const TAPED_LDS_BUDGET_BYTES: usize = 65_536;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct BatchedTapedParams {
    pub(super) n: u32,
    pub(super) num_slots: u32,
    pub(super) batch_size: u32,
    pub(super) stride: u32,
    pub(super) num_fwd_ops: u32,
    pub(super) min_pivot_f32: f32,
    pub(super) mode: u32,
    pub(super) lds_slots: u32,
    pub(super) min_pivot_f64: f64,
}

const _: () = {
    assert!(std::mem::size_of::<BatchedTapedParams>() == 40);
    assert!(std::mem::align_of::<BatchedTapedParams>() == 8);
};

// SAFETY: `BatchedTapedParams` is `#[repr(C)]` of `u32`/`f32`/`f64` with explicit padding.
unsafe impl HipPod for BatchedTapedParams {}

const TAPED_COMMON_HIP: &str = include_str!("../../shaders/batched_taped_lu_common.hip");

const TAPED_FAST_HIP: &str = include_str!("../../shaders/batched_taped_lu_fast.hip");

const TAPED_DS_BODY_HIP: &str = include_str!("../../shaders/batched_taped_lu_ds.hip");

pub(super) struct TapedLuPipelines {
    pub(super) real_f32: Arc<HipPipeline>,
    pub(super) real_f64: Arc<HipPipeline>,
    pub(super) cplx_f32: Arc<HipPipeline>,
    pub(super) cplx_f64: Arc<HipPipeline>,
    pub(super) real_f32_lds: Arc<HipPipeline>,
    pub(super) cplx_f32_lds: Arc<HipPipeline>,
    pub(super) real_ds: Arc<HipPipeline>,
    pub(super) real_ds_vopd2x: Arc<HipPipeline>,
    pub(super) cplx_ds: Arc<HipPipeline>,
    pub(super) real_ds_lds: Arc<HipPipeline>,
    pub(super) cplx_ds_lds: Arc<HipPipeline>,
}

static TAPED_LU_PIPES: OnceLock<Result<TapedLuPipelines, HipError>> = OnceLock::new();

pub(super) fn taped_lu_pipelines(ctx: &HipContext) -> Result<&'static TapedLuPipelines, HipError> {
    let res = TAPED_LU_PIPES.get_or_init(|| {
        let fast_src = format!("{TAPED_COMMON_HIP}\n{TAPED_FAST_HIP}");
        let mut fast_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_fast_v6",
                &fast_src,
                &[
                    "taped_lu_real_f32",
                    "taped_lu_real_f64",
                    "taped_lu_cplx_f32",
                    "taped_lu_cplx_f64",
                    "taped_lu_real_f32_lds",
                    "taped_lu_complex_c32_lds",
                ],
                &HipCompileOptions::fast_math(),
            )?
            .into_iter();
        let ds_src = format!("{DS_FLOAT2_HIP_HEADER}\n{TAPED_COMMON_HIP}\n{TAPED_DS_BODY_HIP}");
        let ds_opts = HipCompileOptions::strict_ieee()
            .with_flag("-mllvm")
            .with_flag("-amdgpu-enable-vopd=true");
        let mut ds_it = ctx
            .compile_module_kernels(
                "gemmstone_hip_batched_taped_lu_ds_v7",
                &ds_src,
                &[
                    "taped_lu_real_ds",
                    "taped_lu_real_ds_vopd2x",
                    "taped_lu_cplx_ds",
                    "taped_lu_real_ds_lds",
                    "taped_lu_complex_dsc_lds",
                ],
                &ds_opts,
            )?
            .into_iter();
        Ok(TapedLuPipelines {
            real_f32: fast_it.next().expect("taped_lu_real_f32"),
            real_f64: fast_it.next().expect("taped_lu_real_f64"),
            cplx_f32: fast_it.next().expect("taped_lu_cplx_f32"),
            cplx_f64: fast_it.next().expect("taped_lu_cplx_f64"),
            real_f32_lds: fast_it.next().expect("taped_lu_real_f32_lds"),
            cplx_f32_lds: fast_it.next().expect("taped_lu_complex_c32_lds"),
            real_ds: ds_it.next().expect("taped_lu_real_ds"),
            real_ds_vopd2x: ds_it.next().expect("taped_lu_real_ds_vopd2x"),
            cplx_ds: ds_it.next().expect("taped_lu_cplx_ds"),
            real_ds_lds: ds_it.next().expect("taped_lu_real_ds_lds"),
            cplx_ds_lds: ds_it.next().expect("taped_lu_complex_dsc_lds"),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

#[inline]
pub(super) fn taped_elem_bytes(prec: HipGpuPrecision, is_complex: bool) -> usize {
    match (prec, is_complex) {
        (HipGpuPrecision::Fp32, false) => 4,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, false)
        | (HipGpuPrecision::Fp32, true) => 8,
        (HipGpuPrecision::DoubleSingle | HipGpuPrecision::Fp64, true) => 16,
        (HipGpuPrecision::Auto, _) => unreachable!(),
    }
}

/// Compute dynamic LDS byte size for the `wave32` cooperative left-looking taped kernel, returning
/// `Some(bytes)` when the circuit fits cleanly within RDNA 4's `64 KiB` LDS budget and `None` when
/// the full-VRAM kernel should be dispatched instead.
#[inline]
pub(super) fn taped_lds_bytes_if_eligible(
    prec: HipGpuPrecision,
    is_complex: bool,
    num_slots: usize,
    n: usize,
    mode: u32,
) -> Option<u32> {
    if !matches!(prec, HipGpuPrecision::Fp32 | HipGpuPrecision::DoubleSingle) || mode == 2 {
        return None;
    }

    let elem = taped_elem_bytes(prec, is_complex);
    let lds_elems = if mode == 1 {
        num_slots
    } else {
        num_slots.saturating_add(n)
    };
    let bytes = lds_elems.saturating_mul(32).saturating_mul(elem);

    (bytes > 0 && bytes <= TAPED_LDS_BUDGET_BYTES).then_some(bytes as u32)
}
