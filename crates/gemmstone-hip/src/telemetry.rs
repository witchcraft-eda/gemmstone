//! Shared `cauldrun 0.4.0` AMD HIP graph replay ([`HipComputeGraph`]) and hardware GPU roofline
//! telemetry ([`ComputeDispatchReceipt`], [`RooflineRecorder`]) helpers.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

pub use cauldrun_core::ComputeDispatchReceipt;
pub use cauldrun_hip::HipComputeGraph;
pub use cauldrun_scheduler::RooflineRecorder;

/// Construct a backend-neutral [`ComputeDispatchReceipt`] from a hardware HIP event duration in
/// milliseconds (`hipEventElapsedTime`) and host wall elapsed duration in microseconds.
#[must_use]
#[inline]
pub fn receipt_from_hip_ms(gpu_ms: f32, wall_elapsed_us: u64) -> ComputeDispatchReceipt {
    let (gpu_end_s, gpu_hardware_ns) = if gpu_ms.is_finite() && gpu_ms > 0.0 {
        let end_s = f64::from(gpu_ms) * 1e-3;
        let ns = (f64::from(gpu_ms) * 1e6)
            .round()
            .clamp(1.0, u64::MAX as f64) as u64;
        (end_s, Some(ns))
    } else {
        (0.0, None)
    };

    ComputeDispatchReceipt {
        gpu_start_s: 0.0,
        gpu_end_s,
        gpu_hardware_ns,
        wall_elapsed_us,
    }
}

/// Record a [`cauldrun_scheduler::HardwareUnit::Gpu`] roofline sample from `receipt` when
/// `recorder` is `Some` (zero heap allocations) and return `receipt.hardware_gpu_elapsed_ns().unwrap_or(0)`.
#[cfg(feature = "sparse")]
#[inline]
pub(crate) fn record_gpu_receipt(
    recorder: Option<&RooflineRecorder>,
    kernel_name: &'static str,
    flops: u64,
    bytes: u64,
    receipt: &ComputeDispatchReceipt,
) -> u64 {
    if let Some(rec) = recorder {
        rec.record_gpu_receipt(kernel_name, flops, bytes, receipt, 0);
    }

    receipt.hardware_gpu_elapsed_ns().unwrap_or(0)
}
