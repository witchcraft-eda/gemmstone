//! Runtime-detected `x86_64` `AVX2 + FMA` and `AVX-512F` packed microkernels and SIMD panel
//! packers across all four kernel scalar fields (`f64`, `f32`, `Complex<f64>`, `Complex<f32>`)
//! for `portable::multiply`, with portable tile-packing and indexing invariants verified across
//! all host architectures.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_complex;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_real;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod bf16;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod detect;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod pack;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod vnni;

#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use avx2::{avx2_fma_4x4_c64, avx2_fma_4x8_c32, avx2_fma_6x8_f64, avx2_fma_8x8_f32};
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use avx512_complex::{avx512f_12x8_c64, avx512f_12x16_c32};
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use avx512_real::{avx512f_12x16_f64, avx512f_12x32_f32};
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[allow(unused_imports)]
pub(crate) use bf16::avx512bf16_12x32_f32;
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use bf16::gemm_bf16_avx512;
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use detect::{
    detect_l3_bytes, has_avx2_fma, has_avx512_bf16, has_avx512_vnni, has_avx512f, has_avx512vl,
};
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use pack::{
    pack_c32_avx512, pack_c64_avx512, pack_f32_avx2, pack_f32_avx512, pack_f64_avx2,
    pack_f64_avx512, transpose_4x4_c64_avx512, transpose_8x8_f64_avx512,
    transpose_16x16_f32_avx512,
};
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(crate) use vnni::gemm_i8_avx512_vnni;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f64` (`6` rows × `8` columns = 12 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_MR: usize = 6;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f64` (`2 × __m256d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `f32` (`8` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_MR: usize = 8;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `f32` (`1 × __m256`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_F32_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `Complex<f64>` (`4` rows × `4` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C64_MR: usize = 4;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `Complex<f64>` (`2 × __m256d` holding 4 complex `f64`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C64_NR: usize = 4;

/// Packed microtile row height for `x86_64` `AVX2 + FMA` `Complex<f32>` (`4` rows × `8` columns = 8 YMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C32_MR: usize = 4;

/// Packed microtile column width for `x86_64` `AVX2 + FMA` `Complex<f32>` (`2 × __m256` holding 8 complex `f32`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX2_C32_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX-512F` `f64` (`12` rows × `16` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `f64` (`2 × __m512d`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F64_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512F` `f32` (`12` rows × `32` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `f32` (`2 × __m512`).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_F32_NR: usize = 32;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f64>` (`12` rows × `8` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f64>` (`2 × __m512d` holding 8 complex `f64`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C64_NR: usize = 8;

/// Packed microtile row height for `x86_64` `AVX-512F` `Complex<f32>` (`12` rows × `16` columns = 24 ZMM accumulators).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512F` `Complex<f32>` (`2 × __m512` holding 16 complex `f32`s).
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) const AVX512_C32_NR: usize = 16;

/// Packed microtile row height for `x86_64` `AVX-512 BF16` (`vdpbf16ps`, `12` rows × `32` columns = 24 ZMM `f32` accumulators).
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_BF16_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512 BF16` (`2 × __m512` `f32` accumulators).
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_BF16_NR: usize = 32;

/// Packed microtile row height for `x86_64` `AVX-512 VNNI` (`vpdpbusd`, `12` rows × `32` columns = 24 ZMM `i32` accumulators).
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_VNNI_MR: usize = 12;

/// Packed microtile column width for `x86_64` `AVX-512 VNNI` (`2 × __m512i` `i32` accumulators).
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_VNNI_NR: usize = 32;

#[cfg(test)]
mod tests;
