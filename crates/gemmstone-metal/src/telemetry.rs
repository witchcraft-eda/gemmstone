//! Shared `cauldrun 0.4.0` Metal queue-routing (`MetalQueueKind` / `JobPriority`) and
//! hardware GPU roofline telemetry ([`ComputeDispatchReceipt`], [`RooflineRecorder`]) helpers.
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

pub use cauldrun_core::{ComputeDispatchReceipt, JobPriority};
pub use cauldrun_metal::MetalQueueKind;
pub use cauldrun_scheduler::RooflineRecorder;

#[cfg(feature = "sparse")]
use cauldrun_metal::MetalFlight;
use cauldrun_metal::{MetalContext, MetalDispatchReceipt, MetalDispatchSpec, MetalError};

/// Convert a [`MetalDispatchReceipt`] into a backend-neutral [`ComputeDispatchReceipt`] and, when
/// `recorder` is `Some`, record a [`cauldrun_scheduler::HardwareUnit::Gpu`] roofline sample with
/// **zero heap allocations**.
#[inline]
pub(crate) fn record_gpu_receipt(
    recorder: Option<&RooflineRecorder>,
    kernel_name: &'static str,
    flops: u64,
    bytes: u64,
    receipt: MetalDispatchReceipt,
) -> ComputeDispatchReceipt {
    let core_receipt = ComputeDispatchReceipt::from(receipt);

    if let Some(rec) = recorder {
        rec.record_gpu_receipt(kernel_name, flops, bytes, &core_receipt, 0);
    }

    core_receipt
}

/// Resolve the effective [`MetalQueueKind`] for an optional explicit [`JobPriority`], falling back
/// to the ambient [`cauldrun_core::accelerator::device_scheduler`] priority when `None`.
#[inline]
pub(crate) fn resolve_queue_kind(priority: Option<JobPriority>) -> MetalQueueKind {
    let effective =
        priority.unwrap_or_else(|| cauldrun_core::accelerator::device_scheduler().priority());
    MetalQueueKind::from_priority(effective)
}

/// Execute `specs` synchronously on the dedicated Metal queue selected by `priority` (or ambient
/// scheduler priority when `None`) and return the hardware + wall timing receipt.
///
/// # Safety
/// Caller must uphold the [`MetalContext::execute_batch_timed`] /
/// [`MetalContext::execute_batch_with_priority_timed`] dispatch safety contract for all `specs`.
#[inline]
pub(crate) unsafe fn execute_specs_with_priority(
    ctx: &MetalContext,
    specs: &[MetalDispatchSpec<'_>],
    priority: Option<JobPriority>,
) -> Result<MetalDispatchReceipt, MetalError> {
    match priority {
        // SAFETY: Forwarded directly to `MetalContext` under caller's dispatch safety contract.
        Some(prio) => unsafe { ctx.execute_batch_with_priority_timed(specs, prio) },
        // SAFETY: Forwarded directly to `MetalContext` under caller's dispatch safety contract.
        None => unsafe { ctx.execute_batch_timed(specs) },
    }
}

/// Enqueue `specs` asynchronously on the dedicated Metal queue selected by `priority` (or ambient
/// scheduler priority when `None`).
///
/// # Safety
/// Caller must uphold the [`MetalContext::dispatch_batch_async`] /
/// [`MetalContext::dispatch_batch_async_on_queue`] safety contract for all `specs`.
#[cfg(feature = "sparse")]
#[inline]
pub(crate) unsafe fn dispatch_specs_async_with_priority<'a>(
    ctx: &'a MetalContext,
    specs: &[MetalDispatchSpec<'a>],
    priority: Option<JobPriority>,
) -> Result<MetalFlight<'a>, MetalError> {
    match priority {
        // SAFETY: Forwarded directly to `MetalContext` under caller's dispatch safety contract.
        Some(prio) => unsafe {
            ctx.dispatch_batch_async_on_queue(specs, MetalQueueKind::from_priority(prio))
        },
        // SAFETY: Forwarded directly to `MetalContext` under caller's dispatch safety contract.
        None => unsafe { ctx.dispatch_batch_async(specs) },
    }
}
