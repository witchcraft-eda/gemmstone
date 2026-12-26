//! Shared internal Metal pipeline caching, SoA byte-size checking, and batch argument
//! validation helpers used across `batched_dense_lu`, `batched_lu`, and `batched_sparse_lu`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

#[cfg(feature = "sparse")]
use cauldrun_metal::MetalPod;
use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalContext, MetalError, MetalPipeline, SharedMetalBuffer,
};
use gemmstone_core::SolveError;

/// Execution mode: factorize and immediately solve right-hand sides.
pub(crate) const MODE_FACTOR_AND_SOLVE: u32 = 0;
/// Execution mode: factorize only (do not read or write RHS buffers).
pub(crate) const MODE_FACTOR_ONLY: u32 = 1;
/// Execution mode: solve right-hand sides using pre-factored `L`/`U` buffers.
pub(crate) const MODE_SOLVE_ONLY: u32 = 2;

/// Maximum CPU `FP64`/`Complex<f64>` iterative refinement steps per lane.
pub(crate) const IR_MAX_ITERS: usize = 8;
/// Target backward error for early exit from CPU iterative refinement.
pub(crate) const IR_TARGET_BERR: f64 = 1e-14;
/// Target relative update norm for early exit from CPU iterative refinement.
pub(crate) const IR_TARGET_REL: f64 = 1e-13;
/// Backward error threshold above which a GPU-solved lane triggers CPU fallback.
pub(crate) const FALLBACK_BERR_TOL: f64 = 1e-12;

/// Minimum batch size at which single-call host APIs automatically engage double-buffered
/// ping-pong CPU↔GPU pipelining.
pub(crate) const AUTO_PIPELINE_MIN_BATCH: usize = 64;
/// Default chunk size used when auto-pipelining large batches.
pub(crate) const AUTO_PIPELINE_CHUNK_SIZE: usize = 32;

/// Select `MODE_FACTOR_ONLY` when `nrhs == 0`, otherwise `MODE_FACTOR_AND_SOLVE`.
#[inline]
pub(crate) const fn mode_for_nrhs(nrhs: usize) -> u32 {
    if nrhs == 0 {
        MODE_FACTOR_ONLY
    } else {
        MODE_FACTOR_AND_SOLVE
    }
}

/// Round a lane count up to the 32-lane Metal SIMD-group SoA stride (minimum 32).
#[inline]
pub(crate) const fn aligned_soa_stride(lanes: usize) -> usize {
    let clamped = if lanes == 0 { 1 } else { lanes };
    clamped.next_multiple_of(32)
}

/// Compute `(chunk_start, chunk_len)` for zero-based chunk `chunk_idx`.
#[inline]
pub(crate) fn chunk_range(
    chunk_idx: usize,
    chunk_size: usize,
    batch_size: usize,
) -> (usize, usize) {
    let start = chunk_idx * chunk_size;
    let len = (batch_size - start).min(chunk_size);
    (start, len)
}

/// Retrieve or lazily compile a cached pipeline bundle, converting any cached compilation error
/// string back into [`MetalError::CompileFailed`].
pub(crate) fn get_or_compile_pipelines<P, F>(
    cache: &'static OnceLock<Result<P, String>>,
    kernel_name: &str,
    init: F,
) -> Result<&'static P, MetalError>
where
    F: FnOnce() -> Result<P, String>,
{
    let res = cache.get_or_init(init);

    res.as_ref().map_err(|msg| MetalError::CompileFailed {
        kernel: kernel_name.into(),
        message: msg.clone(),
    })
}

/// Compile exactly `N` Metal compute pipelines from `source` with fast-math disabled.
pub(crate) fn compile_exact_pipelines<const N: usize>(
    ctx: &MetalContext,
    cache_key: &str,
    source: &str,
    entry_points: &[&str; N],
) -> Result<[Arc<MetalPipeline>; N], String> {
    let pipes = ctx
        .compile_library_kernels_with_options(cache_key, source, entry_points, false)
        .map_err(|e| e.to_string())?;

    pipes
        .try_into()
        .map_err(|_| format!("expected {N} pipelines for {cache_key}"))
}

/// Prepend `#include <metal_stdlib>` and [`DS_FLOAT2_MSL_HEADER`] to `ds_body`, then compile
/// exactly `N` double-single Metal compute pipelines with fast-math disabled.
pub(crate) fn compile_ds_pipelines<const N: usize>(
    ctx: &MetalContext,
    cache_key: &str,
    ds_body: &str,
    entry_points: &[&str; N],
) -> Result<[Arc<MetalPipeline>; N], String> {
    let ds_src = format!("#include <metal_stdlib>\n{DS_FLOAT2_MSL_HEADER}\n{ds_body}");
    compile_exact_pipelines(ctx, cache_key, &ds_src, entry_points)
}

/// Checked two-factor multiplication returning [`MetalError::InvalidArgument`] on overflow.
#[inline]
pub(crate) fn checked_mul2(a: usize, b: usize, msg: &str) -> Result<usize, MetalError> {
    a.checked_mul(b).ok_or_else(|| MetalError::InvalidArgument {
        message: msg.into(),
    })
}

/// Checked three-factor multiplication returning [`MetalError::InvalidArgument`] on overflow.
#[inline]
pub(crate) fn checked_mul3(a: usize, b: usize, c: usize, msg: &str) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: msg.into(),
        })
}

/// Checked four-factor multiplication returning [`MetalError::InvalidArgument`] on overflow.
#[inline]
pub(crate) fn checked_mul4(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    msg: &str,
) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .and_then(|ab| ab.checked_mul(c))
        .and_then(|abc| abc.checked_mul(d))
        .ok_or_else(|| MetalError::InvalidArgument {
            message: msg.into(),
        })
}

/// Compute the byte size `count * stride * elem_size` for a Structure-of-Arrays GPU buffer.
#[inline]
pub(crate) fn checked_soa_bytes(
    count: usize,
    stride: usize,
    elem_size: usize,
) -> Result<usize, MetalError> {
    checked_mul3(count, stride, elem_size, "SoA buffer byte count overflow")
}

/// Compute the byte size `batch_size * size_of::<u32>()` for a per-lane status buffer.
#[inline]
pub(crate) fn checked_status_bytes(batch_size: usize) -> Result<usize, MetalError> {
    checked_mul2(
        batch_size,
        std::mem::size_of::<u32>(),
        "status buffer size overflow",
    )
}

/// Validate `batch_size <= stride` and finite nonnegative `min_pivot` for GPU buffer dispatches.
#[inline]
pub(crate) fn validate_gpu_stride_and_pivot(
    batch_size: usize,
    stride: usize,
    min_pivot: f32,
) -> Result<(), MetalError> {
    if batch_size > stride {
        return Err(MetalError::InvalidArgument {
            message: format!("batch_size ({batch_size}) exceeds stride ({stride})"),
        });
    }

    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(MetalError::InvalidArgument {
            message: "min_pivot must be finite and nonnegative".into(),
        });
    }

    Ok(())
}

/// Ensure every dimension in `dims` fits in `u32` for MSL uniform parameter structs.
#[inline]
pub(crate) fn ensure_u32_dims(dims: &[usize], msg: &str) -> Result<(), MetalError> {
    if dims.iter().any(|&d| u32::try_from(d).is_err()) {
        return Err(MetalError::InvalidArgument {
            message: msg.into(),
        });
    }

    Ok(())
}

/// Ensure `buf.logical_bytes() >= required`, otherwise return [`MetalError::InvalidArgument`].
#[inline]
pub(crate) fn ensure_buffer_bytes(
    buf: &SharedMetalBuffer,
    required: usize,
    msg: &str,
) -> Result<(), MetalError> {
    if buf.logical_bytes() < required {
        return Err(MetalError::InvalidArgument {
            message: msg.into(),
        });
    }

    Ok(())
}

/// Validate that a host `min_pivot` option is finite and nonnegative.
#[inline]
pub(crate) fn validate_min_pivot_f64(min_pivot: f64) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }

    Ok(())
}

/// Validate that a pipelined `chunk_size` option is at least `1`.
#[inline]
pub(crate) fn validate_chunk_size(chunk_size: usize) -> Result<(), SolveError> {
    if chunk_size == 0 {
        return Err(SolveError::InvalidOption {
            name: "chunk_size",
            requirement: ">= 1",
        });
    }

    Ok(())
}

/// Require `actual == expected`, returning [`SolveError::DimensionMismatch`] otherwise.
#[inline]
pub(crate) fn check_exact_len(actual: usize, expected: usize) -> Result<(), SolveError> {
    if actual != expected {
        return Err(SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (actual, 1),
        });
    }

    Ok(())
}

/// Require `actual >= expected`, returning [`SolveError::DimensionMismatch`] otherwise.
#[cfg(feature = "sparse")]
#[inline]
pub(crate) fn check_min_len(actual: usize, expected: usize) -> Result<(), SolveError> {
    if actual < expected {
        return Err(SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (actual, 1),
        });
    }

    Ok(())
}

/// Checked `batch_size * nrhs * n` element count for host RHS buffers.
#[inline]
pub(crate) fn checked_batch_rhs_len(
    batch_size: usize,
    nrhs: usize,
    n: usize,
) -> Result<usize, SolveError> {
    batch_size
        .checked_mul(nrhs)
        .and_then(|v| v.checked_mul(n))
        .ok_or(SolveError::OutOfRange)
}

/// Upload `slice` to a [`SharedMetalBuffer`], substituting a single default element when `slice`
/// is empty so Metal always receives a non-zero-byte buffer binding.
#[cfg(feature = "sparse")]
pub(crate) fn upload_nonempty<T: MetalPod + Default>(
    ctx: &MetalContext,
    slice: &[T],
) -> Result<SharedMetalBuffer, MetalError> {
    if slice.is_empty() {
        ctx.upload_shared(&[T::default()])
    } else {
        ctx.upload_shared(slice)
    }
}
