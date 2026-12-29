//! Caracal-style right-looking target-`cblk` UMA residency pool ([`MetalCblkSlotPool`]) built on
//! [`SharedMetalArena`] with immediate source-`cblk` slot recycling upon final trailing `GEMM`
//! consumption and overlapped asynchronous eviction / flight draining
//! (SC '25 `10.1145/3712285.3759792`).
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_metal::{
    MetalArenaStats, MetalError, MetalFlight, MetalPod, SharedBufferLease, SharedMetalArena,
};
use gemmstone_core::SolveError;
#[cfg(feature = "sparse")]
use gemmstone_sparse::StaticSupernodalSchedule;

/// Telemetry snapshot for [`MetalCblkSlotPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalCblkSlotStats {
    /// Total supernodes (`cblk`s) tracked by this pool.
    pub num_cblks: usize,
    /// Number of target-`cblk` acquisitions satisfied by an already-resident UMA slot.
    pub target_residency_hits: usize,
    /// Number of source-`cblk` UMA slots recycled immediately upon final trailing `GEMM`
    /// consumption.
    pub immediate_recycles: usize,
    /// Number of currently resident `cblk` slots.
    pub live_slots: usize,
    /// High-water number of simultaneously resident `cblk` slots.
    pub peak_live_slots: usize,
    /// Number of completed source-`cblk` slots awaiting asynchronous GPU flight completion before
    /// release back to [`SharedMetalArena`].
    pub pending_async_recycles: usize,
    /// Snapshot of underlying [`SharedMetalArena`] allocation and reuse counters.
    pub arena: MetalArenaStats,
}

struct PendingRecycle<'a> {
    flight: MetalFlight<'a>,
    _lease: SharedBufferLease<'a>,
}

/// Target-`cblk` UMA residency manager over [`SharedMetalArena`] that keeps active right-looking
/// target supernodes resident across multiple incoming trailing `GEMM` updates and immediately
/// recycles each source `cblk`'s `16 KiB`-page-aligned [`SharedBufferLease`] back into
/// [`SharedMetalArena`] upon its final trailing `GEMM` consumption (with optional overlapped
/// async [`MetalFlight`] eviction draining).
pub struct MetalCblkSlotPool<'a> {
    arena: &'a SharedMetalArena,
    slots: Vec<Option<SharedBufferLease<'a>>>,
    remaining_consumers: Vec<usize>,
    pending_recycles: Vec<PendingRecycle<'a>>,
    target_residency_hits: usize,
    immediate_recycles: usize,
    live_slots: usize,
    peak_live_slots: usize,
}

impl std::fmt::Debug for MetalCblkSlotPool<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalCblkSlotPool")
            .field("stats", &self.stats())
            .finish()
    }
}

impl<'a> MetalCblkSlotPool<'a> {
    /// Create a [`MetalCblkSlotPool`] over `arena` with explicit per-`cblk` outgoing trailing
    /// `GEMM` consumer counts (`remaining_consumers[cblk]`).
    pub fn new(arena: &'a SharedMetalArena, remaining_consumers: Vec<usize>) -> Self {
        let num_cblks = remaining_consumers.len();
        let slots = (0..num_cblks).map(|_| None).collect();

        Self {
            arena,
            slots,
            remaining_consumers,
            pending_recycles: Vec::new(),
            target_residency_hits: 0,
            immediate_recycles: 0,
            live_slots: 0,
            peak_live_slots: 0,
        }
    }

    /// Create a [`MetalCblkSlotPool`] pre-populated with exact outgoing consumer counts from a
    /// Caracal [`StaticSupernodalSchedule`].
    #[cfg(feature = "sparse")]
    pub fn from_schedule(arena: &'a SharedMetalArena, schedule: &StaticSupernodalSchedule) -> Self {
        let remaining_consumers = schedule
            .supernodes()
            .iter()
            .map(|sn| sn.outgoing_consumers)
            .collect();

        Self::new(arena, remaining_consumers)
    }

    /// Underlying [`SharedMetalArena`] supplying pooled UMA buffers.
    #[inline]
    pub fn arena(&self) -> &'a SharedMetalArena {
        self.arena
    }

    /// Number of supernodes tracked by this pool.
    #[inline]
    pub fn num_cblks(&self) -> usize {
        self.slots.len()
    }

    /// Remaining unconsumed trailing `GEMM` updates for source `cblk`.
    #[inline]
    pub fn remaining_consumers(&self, cblk: usize) -> Option<usize> {
        self.remaining_consumers.get(cblk).copied()
    }

    /// Return `true` if `cblk` currently holds a resident UMA buffer slot.
    #[inline]
    pub fn is_resident(&self, cblk: usize) -> bool {
        self.slots.get(cblk).is_some_and(Option::is_some)
    }

    /// Snapshot of residency hits, immediate recycles, peak live slots, and arena reuse telemetry.
    pub fn stats(&self) -> MetalCblkSlotStats {
        MetalCblkSlotStats {
            num_cblks: self.slots.len(),
            target_residency_hits: self.target_residency_hits,
            immediate_recycles: self.immediate_recycles,
            live_slots: self.live_slots,
            peak_live_slots: self.peak_live_slots,
            pending_async_recycles: self.pending_recycles.len(),
            arena: self.arena.stats(),
        }
    }

    /// Poll and recycle any pending asynchronous GPU flights that have finished, returning their
    /// [`SharedBufferLease`]s immediately into [`SharedMetalArena`] without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if a completed async GPU flight reported an execution error.
    pub fn recycle_completed_flights(&mut self) -> Result<usize, SolveError> {
        let mut recycled = 0usize;
        let mut idx = 0usize;

        while idx < self.pending_recycles.len() {
            if self.pending_recycles[idx].flight.is_complete() {
                let pending = self.pending_recycles.swap_remove(idx);
                pending.flight.wait().map_err(metal_err_to_solve)?;
                drop(pending._lease);
                self.live_slots = self.live_slots.saturating_sub(1);
                self.immediate_recycles = self.immediate_recycles.saturating_add(1);
                recycled += 1;
            } else {
                idx += 1;
            }
        }

        Ok(recycled)
    }

    /// Wait for all pending asynchronous GPU flights and recycle their UMA buffer slots back into
    /// [`SharedMetalArena`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if any pending GPU flight failed.
    pub fn drain_pending_recycles(&mut self) -> Result<usize, SolveError> {
        let mut recycled = 0usize;

        while let Some(pending) = self.pending_recycles.pop() {
            pending.flight.wait().map_err(metal_err_to_solve)?;
            drop(pending._lease);
            self.live_slots = self.live_slots.saturating_sub(1);
            self.immediate_recycles = self.immediate_recycles.saturating_add(1);
            recycled += 1;
        }

        Ok(recycled)
    }

    /// Ensure target `cblk` has a resident UMA [`SharedBufferLease`] of at least `min_bytes`.
    ///
    /// If `cblk` is already resident with sufficient capacity, records a target-`cblk` residency
    /// hit and returns `&mut SharedBufferLease` immediately (`0` leases / `0` allocations).
    /// Otherwise reclaims any completed async flights and leases a recycled page-aligned UMA
    /// buffer from [`SharedMetalArena`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `cblk >= self.num_cblks()`, or
    /// [`SolveError::Operator`] if [`SharedMetalArena::lease_bytes`] or a completed async flight
    /// fails.
    pub fn acquire_target_slot_bytes(
        &mut self,
        cblk: usize,
        min_bytes: usize,
    ) -> Result<&mut SharedBufferLease<'a>, SolveError> {
        if cblk >= self.slots.len() {
            return Err(SolveError::OutOfRange);
        }

        let _ = self.recycle_completed_flights()?;

        let already_fits = self.slots[cblk]
            .as_ref()
            .is_some_and(|lease| lease.logical_bytes() >= min_bytes);

        if already_fits {
            self.target_residency_hits = self.target_residency_hits.saturating_add(1);

            return self.slots[cblk]
                .as_mut()
                .ok_or(SolveError::InvalidFactorization);
        }

        if let Some(old_lease) = self.slots[cblk].take() {
            drop(old_lease);
            self.live_slots = self.live_slots.saturating_sub(1);
        }

        let lease = self
            .arena
            .lease_bytes(min_bytes)
            .map_err(metal_err_to_solve)?;
        self.slots[cblk] = Some(lease);
        self.live_slots += 1;

        if self.live_slots > self.peak_live_slots {
            self.peak_live_slots = self.live_slots;
        }

        self.slots[cblk]
            .as_mut()
            .ok_or(SolveError::InvalidFactorization)
    }

    /// Typed convenience wrapper around [`Self::acquire_target_slot_bytes`] reserving space for
    /// `count` elements of `T: MetalPod`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `cblk` is out of range or `count * size_of::<T>()`
    /// overflows, or [`SolveError::Operator`] on Metal allocation failure.
    pub fn acquire_target_slot<T: MetalPod>(
        &mut self,
        cblk: usize,
        count: usize,
    ) -> Result<&mut SharedBufferLease<'a>, SolveError> {
        let min_bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(SolveError::OutOfRange)?;
        self.acquire_target_slot_bytes(cblk, min_bytes)
    }

    /// Borrow an already-resident `cblk` slot immutably.
    #[inline]
    pub fn slot(&self, cblk: usize) -> Option<&SharedBufferLease<'a>> {
        self.slots.get(cblk).and_then(Option::as_ref)
    }

    /// Borrow an already-resident `cblk` slot mutably.
    #[inline]
    pub fn slot_mut(&mut self, cblk: usize) -> Option<&mut SharedBufferLease<'a>> {
        self.slots.get_mut(cblk).and_then(Option::as_mut)
    }

    /// Record one completed trailing `GEMM` consumption of source `src_cblk`.
    ///
    /// Decrements `remaining_consumers[src_cblk]`; when it reaches `0` (final trailing `GEMM`
    /// consumption), immediately drops `src_cblk`'s [`SharedBufferLease`] back into
    /// [`SharedMetalArena`] so the very next target `cblk` reuses the UMA pages with zero new
    /// `MTLBuffer` allocations.
    ///
    /// Returns `Ok(true)` if `src_cblk`'s slot was recycled on this call.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `src_cblk >= self.num_cblks()`.
    pub fn consume_source_cblk(&mut self, src_cblk: usize) -> Result<bool, SolveError> {
        if src_cblk >= self.slots.len() {
            return Err(SolveError::OutOfRange);
        }

        let rem = &mut self.remaining_consumers[src_cblk];

        if *rem > 0 {
            *rem -= 1;
        }

        if *rem == 0
            && let Some(lease) = self.slots[src_cblk].take()
        {
            drop(lease);
            self.live_slots = self.live_slots.saturating_sub(1);
            self.immediate_recycles = self.immediate_recycles.saturating_add(1);
            return Ok(true);
        }

        Ok(false)
    }

    /// Record one trailing `GEMM` consumption of `src_cblk`, detaching and returning its
    /// [`SharedBufferLease`] when `remaining_consumers` reaches `0` so the caller can overlap an
    /// asynchronous GPU flight or NVMe eviction before dropping the lease back into
    /// [`SharedMetalArena`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `src_cblk >= self.num_cblks()`.
    pub fn detach_final_source_cblk(
        &mut self,
        src_cblk: usize,
    ) -> Result<Option<SharedBufferLease<'a>>, SolveError> {
        if src_cblk >= self.slots.len() {
            return Err(SolveError::OutOfRange);
        }

        let rem = &mut self.remaining_consumers[src_cblk];

        if *rem > 0 {
            *rem -= 1;
        }

        if *rem == 0
            && let Some(lease) = self.slots[src_cblk].take()
        {
            self.live_slots = self.live_slots.saturating_sub(1);
            self.immediate_recycles = self.immediate_recycles.saturating_add(1);
            return Ok(Some(lease));
        }

        Ok(None)
    }

    /// Record one trailing `GEMM` consumption of `src_cblk` whose final GPU read or async eviction
    /// is tracked by an asynchronous [`MetalFlight`].
    ///
    /// On the final consumer (`remaining_consumers == 0`), detaches `src_cblk`'s UMA slot into the
    /// overlapped async-recycle queue so subsequent target updates overlap with GPU completion and
    /// release the lease back to [`SharedMetalArena`] as soon as `flight` completes.
    ///
    /// Returns `Ok(true)` if this call triggered final-consumption retirement (queued or immediate).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `src_cblk >= self.num_cblks()`, or
    /// [`SolveError::Operator`] if `flight` already completed with a GPU error.
    pub fn consume_source_cblk_async(
        &mut self,
        src_cblk: usize,
        flight: MetalFlight<'a>,
    ) -> Result<bool, SolveError> {
        if src_cblk >= self.slots.len() {
            return Err(SolveError::OutOfRange);
        }

        let rem = &mut self.remaining_consumers[src_cblk];

        if *rem > 0 {
            *rem -= 1;
        }

        if *rem == 0
            && let Some(lease) = self.slots[src_cblk].take()
        {
            if flight.is_complete() {
                flight.wait().map_err(metal_err_to_solve)?;
                drop(lease);
                self.live_slots = self.live_slots.saturating_sub(1);
                self.immediate_recycles = self.immediate_recycles.saturating_add(1);
            } else {
                self.pending_recycles.push(PendingRecycle {
                    flight,
                    _lease: lease,
                });
            }

            return Ok(true);
        }

        Ok(false)
    }

    /// Immediately release a source `cblk` that has zero outgoing trailing updates (such as a root
    /// supernode) once its factor panel has been extracted or persisted.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if `cblk >= self.num_cblks()`.
    pub fn release_cblk(&mut self, cblk: usize) -> Result<bool, SolveError> {
        if cblk >= self.slots.len() {
            return Err(SolveError::OutOfRange);
        }

        if let Some(lease) = self.slots[cblk].take() {
            drop(lease);
            self.live_slots = self.live_slots.saturating_sub(1);
            self.immediate_recycles = self.immediate_recycles.saturating_add(1);
            return Ok(true);
        }

        Ok(false)
    }
}

#[inline]
fn metal_err_to_solve(err: MetalError) -> SolveError {
    SolveError::operator(format!("Metal cblk slot pool error: {err}"))
}
