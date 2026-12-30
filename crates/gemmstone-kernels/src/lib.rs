#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod int8;
pub mod lowprec;
pub mod ozaki;
pub mod panel;
pub mod potrf;
pub mod trsm;

mod gemm;
mod native;
mod pack_numeric;
mod portable;
mod syrk;
#[cfg(any(target_arch = "x86_64", test))]
mod x86;

pub use gemm::{
    GemmBackendPolicy, GemmDispatchOptions, GemmShape, MixedInput, gemm, gemm_conj,
    gemm_conj_with_options, gemm_field_scratch_req, gemm_field_scratch_req_with_shape,
    gemm_field_slice, gemm_field_slice_with_shape, gemm_mixed, gemm_mixed_scratch_req,
    gemm_scratch_req, gemm_with_options,
};
pub use gemmstone_core::{Accum, Side, layout::Conj};
pub use gemmstone_core::{KernelReal as RealGemmScalar, KernelScalar as GemmScalar};
pub use int8::{
    avx512_vnni_available, gemm_i8_to_i32, neon_dotprod_available, sme2_i8_smopa_available,
};
pub use lowprec::{
    LowPrecFormat, avx512_bf16_available, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, f64_to_bf16_bits, f64_to_f16_bits, gemm_bf16_to_f32, gemm_f16_to_f32,
    gemm_lowprec_to_f32, sme2_bf16_fmopa_available, sme2_fp16_fmopa_available,
};
pub use ozaki::{
    MAX_OZAKI_MODULI, MIN_OZAKI_MODULI, OZAKI_MODULI, OzakiDecision, OzakiFallbackReason,
    OzakiGuard, OzakiMode, OzakiOptions, OzakiReport,
};
#[cfg(feature = "alloc")]
pub use ozaki::{OzakiWorkspace, ozaki_dgemm_with_workspace, ozaki_zgemm_with_workspace};
pub use panel::{axpy, gemv, ger, scal};
pub use syrk::{
    HerkTrans, SyrkTrans, her2k, her2k_scratch_req, her2k_with_options, herk, herk_scratch_req,
    herk_with_options, syr2k, syr2k_scratch_req, syr2k_with_options, syrk, syrk_scratch_req,
    syrk_with_options,
};
pub use trsm::{trsm, trsm_scratch_req, trsm_validated_with_options, trsm_with_options};

#[cfg(test)]
mod api_tests;
