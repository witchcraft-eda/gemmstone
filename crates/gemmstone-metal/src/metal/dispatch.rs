//! Metal compute command-batch dispatch, [`MtlSize`], [`MetalDispatchSpec`], and
//! [`gemmstone_core::accelerator::DeviceScheduler`] interactive-lease GPU time-slicing.
#![deny(unsafe_op_in_unsafe_fn)]

use super::{MetalBufferBinding, MetalBytesBinding, MetalContext, MetalError, MetalPipeline};

/// 3D grid or threadgroup size matching Metal's `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtlSize {
    /// Extent along the x axis.
    pub width: usize,
    /// Extent along the y axis.
    pub height: usize,
    /// Extent along the z axis.
    pub depth: usize,
}

impl MtlSize {
    /// Build a one-dimensional size with unit height and depth.
    #[inline]
    pub const fn new_1d(width: usize) -> Self {
        Self {
            width,
            height: 1,
            depth: 1,
        }
    }

    /// Build a two-dimensional size with unit depth.
    #[inline]
    pub const fn new_2d(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            depth: 1,
        }
    }
}

/// One compute pass recorded into a Metal command batch. Raw dispatch requires
/// the caller to verify the shader contract and exclusive access to outputs.
///
/// ```compile_fail
/// use gemmstone_metal::{MetalContext, MetalDispatchSpec};
/// fn unchecked(ctx: &MetalContext, passes: &[MetalDispatchSpec<'_>]) {
///     ctx.execute_batch(passes).unwrap();
/// }
/// ```
pub struct MetalDispatchSpec<'a> {
    /// Compiled kernel executed by this pass.
    pub pipeline: &'a MetalPipeline,
    /// Shared buffer arguments referenced by this pass.
    pub buffers: &'a [MetalBufferBinding<'a>],
    /// Inline constant arguments copied into the command encoder.
    pub bytes: &'a [MetalBytesBinding<'a>],
    /// Optional threadgroup shared memory allocations `(index, length_bytes)`.
    pub threadgroup_mem: &'a [(usize, usize)],
    /// If `true`, `grid` is threadgroup count (`dispatchThreadgroups`); if `false`, exact thread count (`dispatchThreads`).
    pub dispatch_by_threadgroups: bool,
    /// Grid dimensions in the units selected by `dispatch_by_threadgroups`.
    pub grid: MtlSize,
    /// Number of threads along each axis of a single group.
    pub threadgroup: MtlSize,
}

#[cfg(all(target_vendor = "apple", not(miri)))]
impl MetalContext {
    /// Submit an empty command buffer and wait for completion (measures raw dispatch floor).
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        self.raw_device().dispatch_empty_noop()
    }

    /// Encode and synchronously execute a sequence of compute passes, automatically honoring
    /// [`gemmstone_core::accelerator::device_scheduler()`]'s interactive lease
    /// GPU time-slicing policy.
    ///
    /// - When unleased or running at `JobPriority::Interactive`, ALL passes execute in ONE
    ///   serial `MTLComputeCommandEncoder` + ONE `MTLCommandBuffer` (amortizing the ~`25–45 µs`
    ///   submission floor with zero extra overhead).
    /// - When running at `JobPriority::Batch` while an interactive client holds an active
    ///   interactive lease, passes are adaptively partitioned into `<= 2.0 ms`
    ///   GPU command-buffer slices with cooperative inter-slice pacing so interactive frames
    ///   never starve.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch(&self, passes: &[MetalDispatchSpec<'_>]) -> Result<(), MetalError> {
        let prio = gemmstone_core::accelerator::device_scheduler().priority();
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe { self.execute_batch_with_priority(passes, prio) }
    }

    /// Execute `passes` under explicit [`gemmstone_core::accelerator::JobPriority`] using the global arbiter.
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_priority(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: gemmstone_core::accelerator::JobPriority,
    ) -> Result<(), MetalError> {
        // SAFETY: The caller upholds the dispatch contract for every pass.
        unsafe {
            self.execute_batch_with_arbiter(
                passes,
                priority,
                gemmstone_core::accelerator::device_scheduler(),
            )
        }
    }

    /// Execute `passes` under explicit [`gemmstone_core::accelerator::JobPriority`] and [`gemmstone_core::accelerator::DeviceScheduler`].
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_arbiter(
        &self,
        passes: &[MetalDispatchSpec<'_>],
        priority: gemmstone_core::accelerator::JobPriority,
        arbiter: &dyn gemmstone_core::accelerator::DeviceScheduler,
    ) -> Result<(), MetalError> {
        if passes.is_empty() {
            return self.dispatch_empty_noop();
        }
        for pass in passes {
            if pass.grid.width == 0
                || pass.grid.height == 0
                || pass.grid.depth == 0
                || pass.threadgroup.width == 0
                || pass.threadgroup.height == 0
                || pass.threadgroup.depth == 0
            {
                return Err(MetalError::InvalidArgument {
                    message: "zero Metal dispatch dimension".into(),
                });
            }
        }

        if arbiter.slice_budget(priority).is_none() {
            // SAFETY: Caller verified shader ABI, non-zero dimensions, and exclusive output buffers.
            unsafe { self.raw_device().encode_and_wait_passes(passes)? };
            arbiter.record_unchunked();
            return Ok(());
        }

        // Active `InteractiveLease` + `JobPriority::Batch`: partition passes adaptively into
        // `<= 2.0 ms` GPU command buffers with brief cooperative inter-slice pacing.
        let mut idx = 0usize;
        let mut est_pass_us = 0u64;
        while idx < passes.len() {
            let remaining = passes.len() - idx;
            let Some(budget) = arbiter.slice_budget(priority) else {
                // Lease expired or released mid-batch -> immediately coalesce remaining passes.
                // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
                unsafe { self.raw_device().encode_and_wait_passes(&passes[idx..])? };
                arbiter.record_unchunked();
                break;
            };
            let target_us = ((budget.as_micros() as u64) * 3 / 4).max(250);
            let chunk_len = target_us
                .checked_div(est_pass_us)
                .map_or(1, |passes| (passes as usize).clamp(1, remaining));
            let t0 = std::time::Instant::now();
            // SAFETY: Caller verified shader ABI and exclusive output buffers across `passes`.
            unsafe {
                self.raw_device()
                    .encode_and_wait_passes(&passes[idx..idx + chunk_len])?
            };
            let elapsed = t0.elapsed();
            let elapsed_us = elapsed.as_micros().min(u64::MAX as u128) as u64;
            arbiter.record_slice(elapsed_us);
            let per_pass = (elapsed_us / chunk_len as u64).max(1);
            est_pass_us = if est_pass_us == 0 {
                per_pass
            } else {
                (est_pass_us + per_pass) / 2
            };
            idx += chunk_len;
            if idx < passes.len() {
                arbiter.pace(priority, elapsed);
            }
        }
        Ok(())
    }

    /// Convenience 1D single-pass dispatch (`dispatchThreads:threadsPerThreadgroup:`).
    ///
    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn dispatch_1d(
        &self,
        pipeline: &MetalPipeline,
        buffers: &[MetalBufferBinding<'_>],
        bytes: &[MetalBytesBinding<'_>],
        grid_threads: usize,
        threadgroup_threads: usize,
    ) -> Result<(), MetalError> {
        let tg = if threadgroup_threads == 0 {
            pipeline.recommended_1d_threadgroup(grid_threads)
        } else {
            threadgroup_threads.min(pipeline.max_threads_per_threadgroup())
        };
        // SAFETY: The caller guarantees valid bindings and exclusive outputs.
        unsafe {
            self.execute_batch(&[MetalDispatchSpec {
                pipeline,
                buffers,
                bytes,
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(grid_threads),
                threadgroup: MtlSize::new_1d(tg.max(1)),
            }])
        }
    }
}

#[cfg(not(all(target_vendor = "apple", not(miri))))]
impl MetalContext {
    /// Empty dispatch is unavailable on this target.
    pub fn dispatch_empty_noop(&self) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_priority(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: gemmstone_core::accelerator::JobPriority,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn execute_batch_with_arbiter(
        &self,
        _passes: &[MetalDispatchSpec<'_>],
        _priority: gemmstone_core::accelerator::JobPriority,
        _arbiter: &dyn gemmstone_core::accelerator::DeviceScheduler,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }

    /// # Safety
    /// Match the shader ABI, buffer bounds, alignment, grid and threadgroup sizes.
    /// Ensure race-free in-bounds kernel accesses and exclusive access to each
    /// written buffer (no live CPU slices or concurrent users) until return.
    pub unsafe fn dispatch_1d(
        &self,
        _pipeline: &MetalPipeline,
        _buffers: &[MetalBufferBinding<'_>],
        _bytes: &[MetalBytesBinding<'_>],
        _grid_threads: usize,
        _threadgroup_threads: usize,
    ) -> Result<(), MetalError> {
        Err(MetalError::Unavailable)
    }
}
