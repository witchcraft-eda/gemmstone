//! Pre-validated Metal AMG level buffers, reusable slots, and async V-cycle batches.
#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

/// Validated, exclusively owned Unified-Memory GPU buffers for one AMG fine-to-coarse grid level.
///
/// Immutable operator and aggregate index buffers (`row_ptr`, `col_idx`, `values`, `inv_diag`,
/// `agg_of`, `agg_ptr`, `agg_members`) are bounds-checked once at upload and kept private so safe
/// callers in `#![forbid(unsafe_code)]` sparse crates can run batched single-`MTLCommandBuffer`
/// downward and upward V-cycles soundly without `unsafe`.
pub struct ValidatedMetalAmgLevel {
    pub(super) n_fine: usize,
    pub(super) n_coarse: usize,
    pub(super) row_ptr: SharedMetalBuffer,
    pub(super) col_idx: SharedMetalBuffer,
    pub(super) values: SharedMetalBuffer,
    pub(super) inv_diag: SharedMetalBuffer,
    pub(super) agg_of: SharedMetalBuffer,
    pub(super) agg_ptr: SharedMetalBuffer,
    pub(super) agg_members: SharedMetalBuffer,
    pub(super) rhs_buf: SharedMetalBuffer,
    pub(super) x_buf: SharedMetalBuffer,
    pub(super) x_tmp_buf: SharedMetalBuffer,
    pub(super) res_buf: SharedMetalBuffer,
}

impl ValidatedMetalAmgLevel {
    /// Validate all CSR and aggregate indices and upload into `16 KiB`-page-aligned Unified Memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if the CSR pattern, level dimensions, `inv_diag`,
    /// or aggregate index arrays are invalid or out of bounds, or [`MetalError`] if shared buffer
    /// allocation fails.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        ctx: &MetalContext,
        n_fine: usize,
        n_coarse: usize,
        row_ptr_host: &[u32],
        col_idx_host: &[u32],
        values_host: &[f32],
        inv_diag_host: &[f32],
        agg_of_host: &[u32],
        agg_ptr_host: &[u32],
        agg_members_host: &[u32],
    ) -> Result<Self, MetalError> {
        validate_csr_u32(n_fine, row_ptr_host, col_idx_host, values_host.len())?;
        if n_fine == 0
            || n_coarse == 0
            || n_coarse > n_fine
            || inv_diag_host.len() != n_fine
            || agg_of_host.len() != n_fine
            || agg_of_host.iter().any(|&c| c as usize >= n_coarse)
            || agg_ptr_host.len() != n_coarse + 1
            || agg_ptr_host[0] != 0
            || agg_ptr_host[n_coarse] as usize != n_fine
            || !agg_ptr_host.is_sorted()
            || agg_members_host.len() != n_fine
            || agg_members_host.iter().any(|&f| f as usize >= n_fine)
        {
            return Err(invalid_buffer());
        }

        let mut row_ptr = ctx.alloc_shared::<u32>(row_ptr_host.len())?;
        row_ptr
            .as_mut_slice::<u32>(row_ptr_host.len())
            .copy_from_slice(row_ptr_host);
        let mut col_idx = ctx.alloc_shared::<u32>(col_idx_host.len().max(1))?;
        if !col_idx_host.is_empty() {
            col_idx
                .as_mut_slice::<u32>(col_idx_host.len())
                .copy_from_slice(col_idx_host);
        }
        let mut values = ctx.alloc_shared::<f32>(values_host.len().max(1))?;
        if !values_host.is_empty() {
            values
                .as_mut_slice::<f32>(values_host.len())
                .copy_from_slice(values_host);
        }
        let mut inv_diag = ctx.alloc_shared::<f32>(n_fine)?;
        inv_diag
            .as_mut_slice::<f32>(n_fine)
            .copy_from_slice(inv_diag_host);
        let mut agg_of = ctx.alloc_shared::<u32>(n_fine)?;
        agg_of
            .as_mut_slice::<u32>(n_fine)
            .copy_from_slice(agg_of_host);
        let mut agg_ptr = ctx.alloc_shared::<u32>(agg_ptr_host.len())?;
        agg_ptr
            .as_mut_slice::<u32>(agg_ptr_host.len())
            .copy_from_slice(agg_ptr_host);
        let mut agg_members = ctx.alloc_shared::<u32>(n_fine)?;
        agg_members
            .as_mut_slice::<u32>(n_fine)
            .copy_from_slice(agg_members_host);

        let rhs_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let x_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let x_tmp_buf = ctx.alloc_shared::<f32>(n_fine)?;
        let res_buf = ctx.alloc_shared::<f32>(n_fine)?;

        Ok(Self {
            n_fine,
            n_coarse,
            row_ptr,
            col_idx,
            values,
            inv_diag,
            agg_of,
            agg_ptr,
            agg_members,
            rhs_buf,
            x_buf,
            x_tmp_buf,
            res_buf,
        })
    }

    /// Number of unknowns at this level.
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.n_fine
    }

    /// Number of aggregates passed to the next coarser level.
    #[inline]
    pub fn n_coarse(&self) -> usize {
        self.n_coarse
    }

    /// Write `src` (`n_fine` elements) into this level's Unified-Memory RHS buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `src.len() != self.n_fine()`.
    pub fn write_rhs(&mut self, src: &[f32]) -> Result<(), MetalError> {
        if src.len() != self.n_fine {
            return Err(invalid_buffer());
        }
        self.rhs_buf
            .as_mut_slice::<f32>(self.n_fine)
            .copy_from_slice(src);
        Ok(())
    }

    /// Copy this level's Unified-Memory solution buffer (`n_fine` elements) into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `dst.len() != self.n_fine()`.
    pub fn read_x(&self, dst: &mut [f32]) -> Result<(), MetalError> {
        if dst.len() != self.n_fine {
            return Err(invalid_buffer());
        }
        dst.copy_from_slice(self.x_buf.as_slice::<f32>(self.n_fine));
        Ok(())
    }

    #[cfg(feature = "sparse")]
    #[inline]
    pub(crate) fn rhs_buf_mut(&mut self) -> &mut SharedMetalBuffer {
        &mut self.rhs_buf
    }

    #[cfg(feature = "sparse")]
    #[inline]
    pub(crate) fn x_buf(&self) -> &SharedMetalBuffer {
        &self.x_buf
    }
}

pub(super) struct MetalAmgLevelScratch {
    pub(super) n_fine: usize,
    pub(super) rhs_buf: SharedMetalBuffer,
    pub(super) x_buf: SharedMetalBuffer,
    pub(super) x_tmp_buf: SharedMetalBuffer,
    pub(super) res_buf: SharedMetalBuffer,
}

/// Disjoint Unified-Memory V-cycle scratch slot enabling double-buffered ping-pong
/// [`MetalFlight`] execution across two concurrent AMG V-cycles sharing one immutable hierarchy.
pub struct MetalAmgSlot {
    pub(super) level_scratch: Vec<MetalAmgLevelScratch>,
    pub(super) coarse_rhs_buf: SharedMetalBuffer,
    pub(super) coarse_x_buf: SharedMetalBuffer,
    pub(super) coarse_n: usize,
}

impl MetalAmgSlot {
    /// Allocate a disjoint V-cycle working-buffer slot matching `levels`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `levels` is empty, or [`MetalError`] if
    /// Unified-Memory shared buffer allocation fails.
    pub fn allocate(
        ctx: &MetalContext,
        levels: &[ValidatedMetalAmgLevel],
    ) -> Result<Self, MetalError> {
        if levels.is_empty() {
            return Err(MetalError::InvalidArgument {
                message: "AMG slot requires at least one level".into(),
            });
        }

        let mut level_scratch = Vec::with_capacity(levels.len());
        for lvl in levels {
            let n_fine = lvl.n_fine;
            level_scratch.push(MetalAmgLevelScratch {
                n_fine,
                rhs_buf: ctx.alloc_shared::<f32>(n_fine)?,
                x_buf: ctx.alloc_shared::<f32>(n_fine)?,
                x_tmp_buf: ctx.alloc_shared::<f32>(n_fine)?,
                res_buf: ctx.alloc_shared::<f32>(n_fine)?,
            });
        }

        let coarse_n = levels.last().unwrap().n_coarse;
        let coarse_rhs_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;
        let coarse_x_buf = ctx.alloc_shared::<f32>(coarse_n.max(1))?;

        Ok(Self {
            level_scratch,
            coarse_rhs_buf,
            coarse_x_buf,
            coarse_n,
        })
    }

    /// Dimension of the finest grid in this slot.
    #[inline]
    pub fn n_fine(&self) -> usize {
        self.level_scratch[0].n_fine
    }

    /// Dimension of the coarse CPU cutoff grid in this slot.
    #[inline]
    pub fn coarse_n(&self) -> usize {
        self.coarse_n
    }

    /// Write `src` (`self.n_fine()` elements) into the finest level's Unified-Memory RHS buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `src.len() != self.n_fine()`.
    pub fn write_rhs(&mut self, src: &[f32]) -> Result<(), MetalError> {
        let n = self.n_fine();
        if src.len() != n {
            return Err(invalid_buffer());
        }
        self.level_scratch[0]
            .rhs_buf
            .as_mut_slice::<f32>(n)
            .copy_from_slice(src);
        Ok(())
    }

    /// Borrow the finest level's Unified-Memory RHS buffer mutably for zero-copy host writes.
    #[inline]
    pub fn rhs_mut_slice(&mut self) -> &mut [f32] {
        let n = self.n_fine();
        self.level_scratch[0].rhs_buf.as_mut_slice::<f32>(n)
    }

    /// Copy the finest level's Unified-Memory solution buffer into `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if `dst.len() != self.n_fine()`.
    pub fn read_x(&self, dst: &mut [f32]) -> Result<(), MetalError> {
        let n = self.n_fine();
        if dst.len() != n {
            return Err(invalid_buffer());
        }
        dst.copy_from_slice(self.level_scratch[0].x_buf.as_slice::<f32>(n));
        Ok(())
    }

    /// Borrow the finest level's Unified-Memory solution buffer for zero-copy host reads.
    #[inline]
    pub fn x_slice(&self) -> &[f32] {
        let n = self.n_fine();
        self.level_scratch[0].x_buf.as_slice::<f32>(n)
    }

    /// Borrow the restricted coarse RHS vector directly from Unified Memory after downward pass.
    #[inline]
    pub fn coarse_rhs_slice(&self) -> &[f32] {
        self.coarse_rhs_buf.as_slice::<f32>(self.coarse_n)
    }

    /// Borrow the coarse solution vector mutably directly in Unified Memory before upward pass.
    #[inline]
    pub fn coarse_x_mut_slice(&mut self) -> &mut [f32] {
        self.coarse_x_buf.as_mut_slice::<f32>(self.coarse_n)
    }

    /// Borrow both coarse Unified-Memory buffers (`coarse_rhs`, `coarse_x`) disjointly without copying.
    #[inline]
    pub fn coarse_slices_mut(&mut self) -> (&[f32], &mut [f32]) {
        let nc = self.coarse_n;
        (
            self.coarse_rhs_buf.as_slice::<f32>(nc),
            self.coarse_x_buf.as_mut_slice::<f32>(nc),
        )
    }
}

/// Prepared multi-pass AMG downward or upward V-cycle ready for asynchronous [`MetalFlight`]
/// submission via [`Self::dispatch_async`].
///
/// Holds an exclusive borrow on its [`MetalAmgSlot`] and shared borrows on the validated
/// hierarchy levels until dropped, preventing CPU/GPU aliasing across overlapping flights.
pub struct MetalAmgAsyncBatch<'a> {
    pub(super) ctx: &'static MetalContext,
    pub(super) bufs: Vec<[MetalBufferBinding<'a>; 7]>,
    pub(super) buf_lens: Vec<usize>,
    pub(super) bytes: Vec<MetalBytesBinding<'a>>,
    pub(super) meta: Vec<(&'static MetalPipeline, usize)>,
    pub(super) _slot_guard: PhantomData<&'a mut MetalAmgSlot>,
}

impl MetalAmgAsyncBatch<'_> {
    /// Commit all prepared AMG passes asynchronously into one `MTLCommandBuffer`, returning a
    /// [`MetalFlight`] that exclusively borrows this batch until [`MetalFlight::wait`] or drop.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgument`] if dispatch validation fails, or
    /// [`MetalError::ExecutionFailed`] if asynchronous command buffer submission fails.
    pub fn dispatch_async(&mut self) -> Result<MetalFlight<'_>, MetalError> {
        let mut specs = Vec::with_capacity(self.meta.len());
        for idx in 0..self.meta.len() {
            let (pipe, threads) = self.meta[idx];
            let tg = pipe.recommended_1d_threadgroup(threads);
            specs.push(MetalDispatchSpec {
                pipeline: pipe,
                buffers: &self.bufs[idx][..self.buf_lens[idx]],
                bytes: &self.bytes[idx..idx + 1],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(threads),
                threadgroup: MtlSize::new_1d(tg),
                memory_barrier: idx > 0,
            });
        }

        // SAFETY: `prepare_amg_*_vcycle_async` validated all level dimensions against `slot`,
        // `ValidatedMetalAmgLevel::upload` validated all CSR/aggregate indices, all operator
        // buffers are read-only, and `&mut self` (plus `_slot_guard`) enforces exclusive access
        // to every GPU-written buffer in `slot` until the returned `MetalFlight` completes.
        unsafe { self.ctx.dispatch_batch_async(&specs) }
    }
}
