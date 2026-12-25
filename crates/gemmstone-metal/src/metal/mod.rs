//! Metal compute on Apple platforms.
//!
//! The Objective-C and Metal framework bindings live in `metal::ffi`.
//! Shared buffers use 16 KiB pages that the CPU and GPU can access directly.
//!
//! [`MetalContext::global`] returns `None` on non-Apple targets, under Miri,
//! when no device is available, or when `GEMMSTONE_DISABLE_METAL=1` is set.
//! The caller can then choose a CPU implementation.
#![deny(unsafe_op_in_unsafe_fn)]

mod arena;
mod buffer;
mod context;
mod dispatch;
mod ffi;

pub use arena::{MetalArenaStats, SharedBufferLease, SharedMetalArena};
pub use buffer::{MetalBufferBinding, MetalBytesBinding, MetalPod, SharedMetalBuffer};
pub use context::{MetalContext, MetalPipeline};
pub use dispatch::{MetalDispatchSpec, MtlSize};

/// Apple Silicon VM page alignment (`16 KiB`) enforced for all `MTLResourceStorageModeShared` allocations.
pub const METAL_PAGE_ALIGN: usize = 16_384;

/// Errors returned by the pure-Rust Metal compute layer.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MetalError {
    /// Metal is unavailable on this target/host or disabled via `GEMMSTONE_DISABLE_METAL=1`.
    #[error("Metal GPU unavailable or disabled")]
    Unavailable,

    /// `newBufferWithLength:options:` returned null or an unaligned pointer.
    #[error("Metal shared buffer allocation failed ({bytes} bytes)")]
    AllocationFailed {
        /// Requested capacity after page rounding, in bytes.
        bytes: usize,
    },

    /// MSL shader compilation or pipeline state creation failed.
    #[error("Metal MSL compile/pipeline failed for `{kernel}`: {message}")]
    CompileFailed {
        /// Name of the kernel or library being compiled.
        kernel: String,
        /// Diagnostic from the Metal compiler.
        message: String,
    },

    /// Kernel function name was not found inside the compiled Metal library.
    #[error("Metal kernel function `{kernel}` not found in library")]
    FunctionNotFound {
        /// Requested entry point.
        kernel: String,
    },

    /// Command buffer creation or execution failed on the GPU.
    #[error("Metal execution failed: {message}")]
    ExecutionFailed {
        /// Diagnostic from command submission or completion.
        message: String,
    },

    /// Invalid dispatch dimensions or buffer/slice bounds.
    #[error("invalid Metal argument: {message}")]
    InvalidArgument {
        /// Explanation of the invalid argument or size.
        message: String,
    },
}

pub use gemmstone_core::accelerator::metal_disabled_by_env;

/// Round `bytes` up to a non-zero multiple of [`METAL_PAGE_ALIGN`] (`16 KiB`).
///
/// # Panics
/// Panics if the rounded value exceeds `usize::MAX`. Use
/// [`checked_align_metal_bytes`] for sizes derived from user input.
#[inline]
pub const fn align_metal_bytes(bytes: usize) -> usize {
    checked_align_metal_bytes(bytes).expect("Metal page alignment overflow")
}

/// Return the nonzero page-rounded size, or `None` if it overflows `usize`.
pub const fn checked_align_metal_bytes(bytes: usize) -> Option<usize> {
    let min = if bytes == 0 { 1 } else { bytes };
    min.checked_next_multiple_of(METAL_PAGE_ALIGN)
}

fn allocation_size(bytes: usize) -> Result<usize, MetalError> {
    checked_align_metal_bytes(bytes)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or_else(|| MetalError::InvalidArgument {
            message: "page-aligned Metal allocation exceeds addressable size".into(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_metal_bytes_rounds_to_16kib_pages() {
        assert_eq!(align_metal_bytes(0), METAL_PAGE_ALIGN);
        assert_eq!(align_metal_bytes(1), METAL_PAGE_ALIGN);
        assert_eq!(align_metal_bytes(16_384), 16_384);
        assert_eq!(align_metal_bytes(16_385), 32_768);
        assert_eq!(align_metal_bytes(65_536), 65_536);
        let last = usize::MAX & !(METAL_PAGE_ALIGN - 1);
        assert_eq!(checked_align_metal_bytes(last), Some(last));
        assert_eq!(checked_align_metal_bytes(last + 1), None);
        assert_eq!(checked_align_metal_bytes(usize::MAX), None);
        assert!(matches!(
            allocation_size(usize::MAX),
            Err(MetalError::InvalidArgument { .. })
        ));
        assert!(allocation_size(isize::MAX as usize).is_err());
    }

    #[test]
    fn metal_probe_smoke_zero_copy_roundtrip_and_disable_fallback() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        assert!(!ctx.device_name().is_empty());
        assert!(ctx.recommended_max_working_set_size() > 0);
        ctx.dispatch_empty_noop()
            .expect("empty Metal command buffer should complete");

        let n: usize = 1024;
        let mut a = ctx.alloc_shared::<f32>(n).expect("alloc a");
        let mut b = ctx.alloc_shared::<f32>(n).expect("alloc b");
        let out = ctx.alloc_shared::<f32>(n).expect("alloc out");

        assert_eq!(a.byte_len() % METAL_PAGE_ALIGN, 0);
        assert_eq!((a.as_ptr() as usize) % gemmstone_core::LANE_ALIGN, 0);

        for (i, slot) in a.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 1.5 - 3.0;
        }
        for (i, slot) in b.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *slot = (i as f32) * 0.25 + 2.0;
        }

        let msl = r#"
#include <metal_stdlib>
kernel void metal_smoke_fma(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        out[gid] = metal::fma(a[gid], 2.5f, b[gid]);
    }
}
"#;
        let pipe = ctx
            .get_or_compile_pipeline("metal_smoke_fma", msl, "metal_smoke_fma")
            .expect("compile smoke MSL kernel");
        let count_u32 = n as u32;
        // SAFETY: Three distinct n-element buffers, with no CPU aliases during execution.
        unsafe {
            ctx.dispatch_1d(
                &pipe,
                &[
                    MetalBufferBinding::new(0, &a),
                    MetalBufferBinding::new(1, &b),
                    MetalBufferBinding::new(2, &out),
                ],
                &[MetalBytesBinding::from_pod(3, &count_u32)],
                n,
                0,
            )
        }
        .expect("dispatch smoke kernel");

        let got = out.as_slice::<f32>(n);
        let a_s = a.as_slice::<f32>(n);
        let b_s = b.as_slice::<f32>(n);
        for i in 0..n {
            let expected = a_s[i].mul_add(2.5f32, b_s[i]);
            assert!(
                (got[i] - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "mismatch at {i}: got {} expected {expected}",
                got[i]
            );
        }
    }

    #[test]
    fn disable_metal_env_subprocess_returns_unavailable() {
        // Check the main switch and its aliases in isolated processes.
        if metal_disabled_by_env() {
            assert!(MetalContext::global().is_none());
            assert!(!MetalContext::is_available());
            assert!(SharedMetalArena::global().is_none());
            // Calling `MetalContext::global()` must register the UMA probe even when it
            // returns `None` so `unified_memory_available()` accurately reports `false`.
            assert!(!gemmstone_core::accelerator::unified_memory_available());
            return;
        }
        let exe = std::env::current_exe().expect("test binary path");
        for env_key in [
            "GEMMSTONE_DISABLE_METAL",
            "LINALG_DISABLE_METAL",
            "EDA_DISABLE_METAL",
        ] {
            let status = std::process::Command::new(&exe)
                .env(env_key, "1")
                .args([
                    "--exact",
                    "metal::tests::disable_metal_env_subprocess_returns_unavailable",
                ])
                .status()
                .expect("spawn child test with disable env");
            assert!(status.success(), "{env_key}=1 subprocess check failed");
        }
    }

    #[test]
    fn shared_arena_lease_bytes_enforces_exact_logical_bytes_cold_and_warm() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        let arena = SharedMetalArena::new(ctx);

        {
            let mut lease = arena.lease_bytes(64).expect("cold lease 64B");
            assert_eq!(lease.logical_bytes(), 64);
            assert_eq!(lease.byte_len(), METAL_PAGE_ALIGN);
            assert_eq!(lease.as_mut_slice::<f32>(16).len(), 16);
            assert_eq!(lease.as_slice::<f32>(16).len(), 16);
            let oob = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lease.as_slice::<f32>(17);
            }));
            assert!(oob.is_err(), "as_slice beyond logical_bytes must panic");
        }

        {
            let mut lease = arena.lease_bytes(32).expect("warm lease 32B");
            assert_eq!(lease.logical_bytes(), 32);
            assert_eq!(lease.byte_len(), METAL_PAGE_ALIGN);
            assert_eq!(lease.as_mut_slice::<f32>(8).len(), 8);
            let oob_mut = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lease.as_mut_slice::<f32>(9);
            }));
            assert!(
                oob_mut.is_err(),
                "as_mut_slice beyond warm-reused logical_bytes must panic"
            );
        }
        assert_eq!(arena.stats().total_allocations, 1);
        assert_eq!(arena.stats().total_reuses, 1);
    }
}
