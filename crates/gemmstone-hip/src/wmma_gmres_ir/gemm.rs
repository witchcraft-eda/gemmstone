//! Direct RDNA 4 (`gfx12`) hardware `FP16`/`BF16`/`FP8` (`E4M3FN`) WMMA matrix multiplication
//! and device-buffer packing ([`HipWmmaGemm`]).
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::{Dim3, HipBuffer, HipContext, HipError, HipFlight, HipKernelArgs};

use crate::kernels::{PooledFlight, lease_arena_device_bytes, lease_arena_pinned_bytes};

use super::HipWmmaPrecision;
use super::shaders::{WmmaGemmParams, WmmaInt8GemmParams, wmma_pipelines};

/// Direct RDNA 4 (`gfx12`) `FP16`/`BF16`/`FP8` (`E4M3FN`) MALL-swizzled LDS-double-buffered
/// register-blocked WMMA `C = alpha * A * B + beta * C` (`FP32` accumulate) helper for row-major matrices.
pub struct HipWmmaGemm;

impl HipWmmaGemm {
    /// Convert a device-resident `f32` buffer (`len` elements) into a packed 16-bit `FP16` or
    /// `BF16` (`u16`) device buffer on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`] (including if called with
    /// [`HipWmmaPrecision::Fp8E4m3`]; use [`Self::pack_f32_to_fp8_buffer`] instead), or
    /// [`HipError::ExecutionFailed`].
    pub fn pack_f32_buffer(
        flight: &HipFlight,
        src_f32: &HipBuffer,
        dst_u16: &mut HipBuffer,
        len: usize,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if len == 0 {
            return Ok(());
        }

        if src_f32.logical_bytes() < len * 4 || dst_u16.logical_bytes() < len * 2 {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::pack_f32_buffer buffer too small".into(),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.pack_f16,
            HipWmmaPrecision::Bf16 => &pipes.pack_bf16,
            HipWmmaPrecision::Fp8E4m3 => {
                return Err(HipError::InvalidArgument {
                    message: "use HipWmmaGemm::pack_f32_to_fp8_buffer for Fp8E4m3".into(),
                });
            }
        };
        let len_u32 = u32::try_from(len).map_err(|_| HipError::InvalidArgument {
            message: "pack_f32_buffer length exceeds u32".into(),
        })?;
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(src_f32)
            .push_buffer(dst_u16)
            .push_pod(&len_u32);
        let blk = pipe.recommended_1d_block_size(len);

        // SAFETY: Bounds validated above; synchronized below.
        unsafe {
            flight.launch(
                pipe,
                Dim3::grid_1d_for(len_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )?;
        }

        flight.synchronize()
    }

    /// Convert a device-resident `f32` buffer (`len` elements) into a packed 8-bit OCP `FP8`
    /// `E4M3FN` (`u8`) device buffer on `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    pub fn pack_f32_to_fp8_buffer(
        flight: &HipFlight,
        src_f32: &HipBuffer,
        dst_u8: &mut HipBuffer,
        len: usize,
    ) -> Result<(), HipError> {
        if len == 0 {
            return Ok(());
        }

        if src_f32.logical_bytes() < len * 4 || dst_u8.logical_bytes() < len {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::pack_f32_to_fp8_buffer buffer too small".into(),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let len_u32 = u32::try_from(len).map_err(|_| HipError::InvalidArgument {
            message: "pack_f32_to_fp8_buffer length exceeds u32".into(),
        })?;
        let mut args = HipKernelArgs::with_capacity(3);
        args.push_buffer(src_f32)
            .push_buffer(dst_u8)
            .push_pod(&len_u32);
        let blk = pipes.pack_fp8.recommended_1d_block_size(len);

        // SAFETY: Bounds validated above; synchronized below.
        unsafe {
            flight.launch(
                &pipes.pack_fp8,
                Dim3::grid_1d_for(len_u32, blk),
                Dim3::new_1d(blk),
                0,
                &args,
            )?;
        }

        flight.synchronize()
    }

    /// Enqueue row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` onto `flight`
    /// for VRAM-resident `f32` [`HipBuffer`]s with explicit leading dimensions (`lda`, `ldb`, `ldc`).
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a`, `b`, and `c` cover the `(m, n, k, lda, ldb, ldc)` row-major layouts
    /// and remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a: &HipBuffer,
        lda: usize,
        b: &HipBuffer,
        ldb: usize,
        c: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let (pipe, block_threads) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.gemm_f16, 256u32),
            HipWmmaPrecision::Bf16 => (&pipes.gemm_bf16, 256u32),
            HipWmmaPrecision::Fp8E4m3 => (&pipes.gemm_fp8, 256u32),
        };
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a)
            .push_buffer(b)
            .push_buffer(c)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);

        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                pipe,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(block_threads),
                0,
                &args,
            )
        }
    }

    /// Enqueue native packed 16-bit (`FP16`/`BF16` `u16` inputs -> `FP32` output) WMMA GEMM onto
    /// `flight` for peak RDNA 4 tensor-core throughput with zero `f32 -> f16/bf16` conversion ALU.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`] (including if called with
    /// [`HipWmmaPrecision::Fp8E4m3`]; use [`Self::enqueue_gemm_packed_u8_buffers`] instead), or
    /// [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a_u16` (`m * lda * 2` bytes), `b_u16` (`k * ldb * 2` bytes), and `c_f32`
    /// (`m * ldc * 4` bytes) remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_packed_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a_u16: &HipBuffer,
        lda: usize,
        b_u16: &HipBuffer,
        ldb: usize,
        c_f32: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let pipe = match precision {
            HipWmmaPrecision::Fp16 => &pipes.gemm_f16_u16,
            HipWmmaPrecision::Bf16 => &pipes.gemm_bf16_u16,
            HipWmmaPrecision::Fp8E4m3 => {
                return Err(HipError::InvalidArgument {
                    message: "use HipWmmaGemm::enqueue_gemm_packed_u8_buffers for Fp8E4m3".into(),
                });
            }
        };
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a_u16)
            .push_buffer(b_u16)
            .push_buffer(c_f32)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);

        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe { flight.launch(pipe, Dim3::new_2d(gx, gy), Dim3::new_1d(256), 0, &args) }
    }

    /// Enqueue native packed 8-bit OCP `FP8` `E4M3FN` (`u8` inputs -> `FP32` output) `128x128x64`
    /// 4-wave `4x4` WMMA GEMM onto `flight` for peak RDNA 4 FP8 tensor-core throughput.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a_u8` (`m * lda` bytes), `b_u8` (`k * ldb` bytes), and `c_f32`
    /// (`m * ldc * 4` bytes) remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_packed_u8_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a_u8: &HipBuffer,
        lda: usize,
        b_u8: &HipBuffer,
        ldb: usize,
        c_f32: &mut HipBuffer,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a_u8)
            .push_buffer(b_u8)
            .push_buffer(c_f32)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);

        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                &pipes.gemm_fp8_u8,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(128),
                0,
                &args,
            )
        }
    }

    /// Execute native packed 8-bit OCP `FP8` `E4M3FN` (`u8` inputs -> `FP32` output) WMMA GEMM
    /// directly on VRAM-resident [`HipBuffer`]s, returning pure kernel GPU milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_packed_u8_buffers(
        m: usize,
        n: usize,
        k: usize,
        a_u8: &HipBuffer,
        b_u8: &HipBuffer,
        c_f32: &mut HipBuffer,
        alpha: f32,
        beta: f32,
    ) -> Result<Option<f32>, HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }

        let need_a = m.checked_mul(k).ok_or_else(|| HipError::InvalidArgument {
            message: "HipWmmaGemm::gemm_packed_u8_buffers A size overflow".into(),
        })?;
        let need_b = k.checked_mul(n).ok_or_else(|| HipError::InvalidArgument {
            message: "HipWmmaGemm::gemm_packed_u8_buffers B size overflow".into(),
        })?;
        let need_c = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_packed_u8_buffers C size overflow".into(),
            })?;

        if a_u8.logical_bytes() < need_a
            || b_u8.logical_bytes() < need_b
            || c_f32.logical_bytes() < need_c
        {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_packed_u8_buffers buffer too small for (m, n, k)"
                    .into(),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let mut pf = PooledFlight::checkout(ctx)?;
        let fl = pf.flight();

        fl.record_start()?;
        // SAFETY: Buffer sizes validated above and synchronized before return.
        unsafe {
            Self::enqueue_gemm_packed_u8_buffers(
                fl, m, n, k, a_u8, k, b_u8, n, c_f32, n, alpha, beta,
            )?;
        }
        fl.record_end()?;
        fl.synchronize()?;

        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();

        Ok(ms)
    }

    /// Execute row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` directly on
    /// VRAM-resident `f32` [`HipBuffer`]s with zero PCIe transfer and zero allocation.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_buffers(
        m: usize,
        n: usize,
        k: usize,
        a: &HipBuffer,
        b: &HipBuffer,
        c: &mut HipBuffer,
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<Option<f32>, HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }

        let need_a = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers A size overflow".into(),
            })?;
        let need_b = k
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers B size overflow".into(),
            })?;
        let need_c = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers C size overflow".into(),
            })?;

        if a.logical_bytes() < need_a || b.logical_bytes() < need_b || c.logical_bytes() < need_c {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_buffers buffer too small for (m, n, k)".into(),
            });
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let mut pf = PooledFlight::checkout(ctx)?;
        let fl = pf.flight();

        fl.record_start()?;
        // SAFETY: Buffer sizes validated above and synchronized before return.
        unsafe {
            Self::enqueue_gemm_buffers(fl, m, n, k, a, k, b, n, c, n, alpha, beta, precision)?;
        }
        fl.record_end()?;
        fl.synchronize()?;

        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();

        Ok(ms)
    }

    /// Execute row-major `C[m x n] = alpha * A[m x k] * B[k x n] + beta * C[m x n]` on host
    /// slices using [`cauldrun_hip::HipArena`] zero-allocation staging and AMD RDNA 4 hardware
    /// WMMA (`FP16` or `BF16` inputs, `FP32` accumulator), returning pure kernel GPU milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] when HIP is disabled/missing, or
    /// [`HipError::InvalidArgument`] on mismatched matrix lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_row_major(
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        alpha: f32,
        beta: f32,
        precision: HipWmmaPrecision,
    ) -> Result<Option<f32>, HipError> {
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm slice dimensions mismatch (m, n, k)".into(),
            });
        }

        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let (pipe, block_threads) = match precision {
            HipWmmaPrecision::Fp16 => (&pipes.gemm_f16, 256u32),
            HipWmmaPrecision::Bf16 => (&pipes.gemm_bf16, 256u32),
            HipWmmaPrecision::Fp8E4m3 => (&pipes.gemm_fp8, 256u32),
        };

        let a_bytes = std::mem::size_of_val(a);
        let b_bytes = std::mem::size_of_val(b);
        let c_bytes = std::mem::size_of_val(c);

        let mut pin_a = lease_arena_pinned_bytes(ctx, a_bytes)?;
        let mut pin_b = lease_arena_pinned_bytes(ctx, b_bytes)?;
        let mut pin_c = lease_arena_pinned_bytes(ctx, c_bytes)?;
        let mut dev_a = lease_arena_device_bytes(ctx, a_bytes)?;
        let mut dev_b = lease_arena_device_bytes(ctx, b_bytes)?;
        let mut dev_c = lease_arena_device_bytes(ctx, c_bytes)?;
        let mut pf = PooledFlight::checkout(ctx)?;

        pin_a.as_mut_slice::<f32>(a.len()).copy_from_slice(a);
        pin_b.as_mut_slice::<f32>(b.len()).copy_from_slice(b);
        if beta != 0.0 {
            pin_c.as_mut_slice::<f32>(c.len()).copy_from_slice(c);
        }

        let params = WmmaGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: k as u32,
            ldb: n as u32,
            ldc: n as u32,
            alpha,
            beta,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(&dev_a)
            .push_buffer(&dev_b)
            .push_buffer(&dev_c)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);
        let fl = pf.flight();

        // SAFETY: All arena leases outlive `pf` and synchronize before host readback.
        unsafe {
            fl.upload_async(&pin_a, &mut dev_a, a_bytes)?;
            fl.upload_async(&pin_b, &mut dev_b, b_bytes)?;
            if beta != 0.0 {
                fl.upload_async(&pin_c, &mut dev_c, c_bytes)?;
            }
            fl.record_start()?;
            fl.launch(
                pipe,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(block_threads),
                0,
                &args,
            )?;
            fl.record_end()?;
            fl.download_async(&dev_c, &mut pin_c, c_bytes)?;
        }

        fl.synchronize()?;
        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();
        c.copy_from_slice(pin_c.as_slice::<f32>(c.len()));

        Ok(ms)
    }

    /// Enqueue native RDNA 4 (`gfx1201`) signed `INT8 × INT8 -> INT32` `128x128x64` WMMA GEMM
    /// (`wmma_i32_16x16x16_iu8`) onto `flight` for VRAM-resident `i8` inputs and `i32` output.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`], [`HipError::InvalidArgument`], or [`HipError::ExecutionFailed`].
    ///
    /// # Safety
    /// Caller guarantees `a_i8` (`m * lda` bytes), `b_i8` (`k * ldb` bytes), and `c_i32`
    /// (`m * ldc * 4` bytes) remain alive and free of data races until `flight` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_gemm_i8_buffers(
        flight: &HipFlight,
        m: usize,
        n: usize,
        k: usize,
        a_i8: &HipBuffer,
        lda: usize,
        b_i8: &HipBuffer,
        ldb: usize,
        c_i32: &mut HipBuffer,
        ldc: usize,
        accumulate: bool,
    ) -> Result<(), HipError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let pipes = wmma_pipelines(ctx)?;
        let params = WmmaInt8GemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: ldc as u32,
            accum: u32::from(accumulate),
            _pad: 0,
        };
        let mut args = HipKernelArgs::with_capacity(4);
        args.push_buffer(a_i8)
            .push_buffer(b_i8)
            .push_buffer(c_i32)
            .push_pod(&params);
        let gx = (n as u32).div_ceil(128);
        let gy = (m as u32).div_ceil(128);

        // SAFETY: Caller upholds buffer sizing and lifetimes through `flight` completion.
        unsafe {
            flight.launch(
                &pipes.gemm_i8_i32,
                Dim3::new_2d(gx, gy),
                Dim3::new_1d(128),
                0,
                &args,
            )
        }
    }

    /// Execute row-major signed `INT8 × INT8 -> INT32` GEMM on host slices using RDNA 4
    /// `wmma_i32_16x16x16_iu8`, returning pure kernel GPU milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipError::Unavailable`] when HIP is disabled/missing, or
    /// [`HipError::InvalidArgument`] on mismatched dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_i8_row_major(
        m: usize,
        n: usize,
        k: usize,
        a: &[i8],
        b: &[i8],
        c: &mut [i32],
        accumulate: bool,
    ) -> Result<Option<f32>, HipError> {
        if a.len() != m * k || b.len() != k * n || c.len() != m * n {
            return Err(HipError::InvalidArgument {
                message: "HipWmmaGemm::gemm_i8_row_major slice dimensions mismatch (m, n, k)"
                    .into(),
            });
        }

        if m == 0 || n == 0 || k == 0 {
            return Ok(Some(0.0));
        }

        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let a_bytes = std::mem::size_of_val(a);
        let b_bytes = std::mem::size_of_val(b);
        let c_bytes = std::mem::size_of_val(c);

        let mut pin_a = lease_arena_pinned_bytes(ctx, a_bytes)?;
        let mut pin_b = lease_arena_pinned_bytes(ctx, b_bytes)?;
        let mut pin_c = lease_arena_pinned_bytes(ctx, c_bytes)?;
        let mut dev_a = lease_arena_device_bytes(ctx, a_bytes)?;
        let mut dev_b = lease_arena_device_bytes(ctx, b_bytes)?;
        let mut dev_c = lease_arena_device_bytes(ctx, c_bytes)?;
        let mut pf = PooledFlight::checkout(ctx)?;

        pin_a.as_mut_slice::<i8>(a.len()).copy_from_slice(a);
        pin_b.as_mut_slice::<i8>(b.len()).copy_from_slice(b);

        if accumulate {
            pin_c.as_mut_slice::<i32>(c.len()).copy_from_slice(c);
        }

        let fl = pf.flight();

        // SAFETY: All arena leases outlive `pf` and synchronize before host readback.
        unsafe {
            fl.upload_async(&pin_a, &mut dev_a, a_bytes)?;
            fl.upload_async(&pin_b, &mut dev_b, b_bytes)?;

            if accumulate {
                fl.upload_async(&pin_c, &mut dev_c, c_bytes)?;
            }

            fl.record_start()?;
            Self::enqueue_gemm_i8_buffers(
                fl, m, n, k, &dev_a, k, &dev_b, n, &mut dev_c, n, accumulate,
            )?;
            fl.record_end()?;
            fl.download_async(&dev_c, &mut pin_c, c_bytes)?;
        }

        fl.synchronize()?;
        let ms = fl.elapsed_ms().ok().filter(|v| v.is_finite() && *v >= 0.0);
        pf.mark_clean();
        c.copy_from_slice(pin_c.as_slice::<i32>(c.len()));

        Ok(ms)
    }
}
