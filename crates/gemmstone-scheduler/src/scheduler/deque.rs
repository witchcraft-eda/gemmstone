//! Lock-free packed-epoch work-stealing [`JobSlot`] table, RAII [`SlotGuard`] draining state machine,
//! slot dispatch core, and zero-allocation [`SchedulerPartition`] [`ParallelBackend`] views.
#![deny(unsafe_op_in_unsafe_fn)]

use super::context::{
    AmbientContextGuard, CachePadded, CancelToken, Cancelled, DispatchOptions, JobPriority,
    ParallelDepthGuard, TaskContext, current_ambient_cancel, current_fission_budget,
    current_lane_cap, ensure_arena_capacity, is_in_parallel_scope, with_ambient_context,
    with_driver_arena, with_fission_budget,
};
use super::worker::{
    CurrentSchedulerGuard, SchedulerCore, current_thread_lane_for, in_scheduler_scope,
};
use super::{SyncMutPtr, WorkScheduler};
use crate::partition::{boundary, lane_storage};
use gemmstone_core::{Executor, MemBuffer, MemStack, ParallelBackend, StackReq};
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, Thread};

// Zero-allocation stack-linked TLS list of `JobSlot`s currently executing on this thread.
// Prevents cooperative yielding (`try_yield_one_pending_task`) from re-entering a slot whose
// callback may already hold a per-lane mutex (e.g. `par_try_map_with_lane_state`).
struct ActiveSlotFrame {
    slot: *const JobSlot,
    parent: *const ActiveSlotFrame,
}

thread_local! {
    static ACTIVE_SLOTS: Cell<*const ActiveSlotFrame> = const { Cell::new(std::ptr::null()) };
}

impl ActiveSlotFrame {
    #[inline]
    fn contains(slot: *const JobSlot) -> bool {
        let mut cur = ACTIVE_SLOTS.get();
        while !cur.is_null() {
            // SAFETY: `ACTIVE_SLOTS` only links immutable stack frames created by `run`, each
            // unlinked via RAII before its stack frame exits (including during unwinding).
            let frame = unsafe { &*cur };
            if std::ptr::eq(frame.slot, slot) {
                return true;
            }
            cur = frame.parent;
        }
        false
    }

    #[inline]
    fn run<R>(slot: *const JobSlot, f: impl FnOnce() -> R) -> R {
        let parent = ACTIVE_SLOTS.get();
        let frame = Self { slot, parent };
        struct Restore(*const ActiveSlotFrame);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_SLOTS.set(self.0);
            }
        }
        let _restore = Restore(parent);
        ACTIVE_SLOTS.set(&frame);
        f()
    }
}

#[inline]
pub(super) fn is_slot_active_on_current_thread(slot: &JobSlot) -> bool {
    ActiveSlotFrame::contains(slot as *const JobSlot)
}

pub(super) const SLOTS_PER_LANE: usize = 32;
/// Brief driver spin (~25 us on Apple Silicon, matching `FastPool`'s worker spin) before parking
/// so micro-barriers stay syscall-free while long/skewed tails park cleanly with 0% CPU burn.
const DRIVER_SPIN_LIMIT: u32 = 4096;
pub(super) const STATE_MASK: u64 = 0b11;
pub(super) const SLOT_FREE: u64 = 0;
pub(super) const SLOT_RESERVED: u64 = 1;
pub(super) const SLOT_ACTIVE: u64 = 2;
pub(super) const SLOT_DRAINING: u64 = 3;
const INFLIGHT_SHIFT: u32 = 2;
const INFLIGHT_ONE: u64 = 1u64 << INFLIGHT_SHIFT;
pub(super) const INFLIGHT_MASK: u64 = ((1u64 << 30) - 1) << INFLIGHT_SHIFT;
pub(super) const EPOCH_SHIFT: u32 = 32;
pub(super) const EPOCH_ONE: u64 = 1u64 << EPOCH_SHIFT;

pub(super) type JobTrampoline = unsafe fn(*const (), usize, usize, &mut TaskContext<'_>);

#[repr(align(128))]
pub(super) struct JobSlot {
    /// Packed atomic `(epoch: u32 << 32) | (in_flight: u30 << 2) | (state: u2)`.
    /// Packing state + in_flight into one 64-bit atomic makes `in_flight` increments atomic
    /// with `state == SLOT_ACTIVE`, preventing ABA and underflow across rapid slot reuse.
    pub(super) control: CachePadded<AtomicU64>,
    /// Dynamic atomic item cursor (`0..total_items`, incremented by `grain`).
    pub(super) next_item: CachePadded<AtomicUsize>,
    /// Set to `true` as soon as `next_item >= total_items` so idle workers skip `control` CAS.
    pub(super) exhausted: AtomicBool,
    /// Set to `true` when any worker panics or cancellation triggers.
    pub(super) stop: AtomicBool,
    /// Set to `true` only when a worker captures a panic in `panic_payload` (avoids locking on hot path).
    pub(super) has_panic: AtomicBool,
    /// Set to `true` if cancellation caused unstarted items to be skipped.
    pub(super) was_cancelled: AtomicBool,
    /// Set to `true` when `ThroughputPool` E-cores are permitted to steal from this slot.
    pub(super) allow_ecores: AtomicBool,
    /// Payload fields written before `state = SLOT_ACTIVE` (`Release`) and read only while
    /// holding an `in_flight` reference acquired atomically during `SLOT_ACTIVE`.
    pub(super) payload: UnsafeCell<JobPayload>,
    /// For executor callbacks, claim a logical scratch lane for the duration
    /// of each chunk. Physical worker IDs can exceed a partition's budget and
    /// several cooperating drivers can all have ID zero.
    scratch_lanes: Box<[AtomicBool]>,
    /// First panic payload captured from any worker.
    pub(super) panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
    /// Fast-path flag indicating the driver thread is registering or parked on `driver_waiter`.
    driver_waiting: AtomicBool,
    /// Driver thread parked waiting for `in_flight` to reach `0`.
    driver_waiter: Mutex<Option<Thread>>,
}

pub(super) struct JobPayload {
    pub(super) func: Option<JobTrampoline>,
    pub(super) arg: *const (),
    pub(super) total_items: usize,
    pub(super) grain: usize,
    pub(super) max_lanes: usize,
    use_scratch_lanes: bool,
    /// Reserve the final `ecore_tail_reserve` items strictly for `FastPool` cores so an
    /// Efficiency core never grabs the tail item of a batch sweep and stalls the barrier.
    pub(super) ecore_tail_reserve: usize,
    pub(super) scratch_req: StackReq,
    pub(super) priority: JobPriority,
    pub(super) cancel: CancelToken,
}

// SAFETY: `JobSlot` synchronizes writes to `payload` before `SLOT_ACTIVE` Release publish and
// waits for `in_flight == 0` under `SLOT_DRAINING` before releasing the slot.
unsafe impl Send for JobSlot {}
unsafe impl Sync for JobSlot {}

// A chunk always returns its scratch before releasing the slot, including
// on early exit, cancellation or panic.
struct InFlight<'a> {
    slot: &'a JobSlot,
    scratch_lane: Option<usize>,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if let Some(idx) = self.scratch_lane {
            self.slot.scratch_lanes[idx].store(false, Ordering::Release);
        }

        let prev = self.slot.control.fetch_sub(INFLIGHT_ONE, Ordering::AcqRel);
        if ((prev & INFLIGHT_MASK) >> INFLIGHT_SHIFT) == 1 {
            // Pairs with `park_if_in_flight`'s SeqCst store to `driver_waiting` + fence + load.
            std::sync::atomic::fence(Ordering::SeqCst);
            if self.slot.driver_waiting.load(Ordering::SeqCst) {
                self.slot.wake_driver();
            }
        }
    }
}

impl JobSlot {
    pub(super) fn new(lanes: usize) -> Self {
        let driver_waiter = Mutex::new(None);
        // Pre-initialize the OS lock once during scheduler construction so the first driver park
        // on macOS (where `std::sync::Mutex` lazily boxes its `os_unfair_lock`) is zero-allocation.
        drop(driver_waiter.lock());

        Self {
            control: CachePadded::new(AtomicU64::new(SLOT_FREE)),
            next_item: CachePadded::new(AtomicUsize::new(0)),
            exhausted: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            was_cancelled: AtomicBool::new(false),
            allow_ecores: AtomicBool::new(false),
            payload: UnsafeCell::new(JobPayload {
                func: None,
                arg: std::ptr::null(),
                total_items: 0,
                grain: 1,
                max_lanes: usize::MAX,
                use_scratch_lanes: false,
                ecore_tail_reserve: 0,
                scratch_req: StackReq::EMPTY,
                priority: JobPriority::Batch,
                cancel: CancelToken::None,
            }),
            scratch_lanes: (0..lanes).map(|_| AtomicBool::new(false)).collect(),
            panic_payload: Mutex::new(None),
            driver_waiting: AtomicBool::new(false),
            driver_waiter,
        }
    }

    #[cold]
    fn wake_driver(&self) {
        let waiter = {
            let mut guard = self
                .driver_waiter
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take()
        };

        if let Some(t) = waiter {
            t.unpark();
        }
    }

    /// Park the calling driver thread until `in_flight_count() == 0` (or spurious wake).
    fn park_if_in_flight(&self) {
        {
            let mut guard = self
                .driver_waiter
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some(thread::current());
        }

        self.driver_waiting.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);

        if self.in_flight_count() > 0 {
            thread::park();
        }

        self.driver_waiting.store(false, Ordering::Release);
        let mut guard = self
            .driver_waiter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }

    #[inline]
    pub(super) fn in_flight_count(&self) -> usize {
        ((self.control.load(Ordering::Acquire) & INFLIGHT_MASK) >> INFLIGHT_SHIFT) as usize
    }

    /// Execute one chunk (`grain` items) from this slot as a stealing worker if still active.
    /// Returns `(did_work, items_executed)`.
    #[inline]
    pub(super) fn try_run_one_chunk(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> (bool, usize) {
        self.try_run_one_chunk_inner(lane_id, is_fast_core, false, arena)
    }

    /// Execute one chunk (`grain` items) from this slot on the slot's driving thread.
    #[inline]
    pub(super) fn try_run_one_driver_chunk(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        arena: &mut MemBuffer,
    ) -> (bool, usize) {
        self.try_run_one_chunk_inner(lane_id, is_fast_core, true, arena)
    }

    fn try_run_one_chunk_inner(
        &self,
        lane_id: usize,
        is_fast_core: bool,
        is_driver: bool,
        arena: &mut MemBuffer,
    ) -> (bool, usize) {
        if is_slot_active_on_current_thread(self)
            || self.exhausted.load(Ordering::Acquire)
            || self.stop.load(Ordering::Acquire)
        {
            return (false, 0);
        }
        let mut cur = self.control.load(Ordering::Acquire);
        let prev_in_flight = loop {
            if (cur & STATE_MASK) != SLOT_ACTIVE {
                return (false, 0);
            }
            match self.control.compare_exchange_weak(
                cur,
                cur + INFLIGHT_ONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break ((cur & INFLIGHT_MASK) >> INFLIGHT_SHIFT) as usize,
                Err(actual) => cur = actual,
            }
        };

        let mut in_flight = InFlight {
            slot: self,
            scratch_lane: None,
        };

        if !is_driver && !is_fast_core && !self.allow_ecores.load(Ordering::Acquire) {
            return (false, 0);
        }

        // SAFETY: We hold an `in_flight` count acquired while `state == SLOT_ACTIVE`, guaranteeing
        // `payload` is immutable and alive until we decrement `in_flight`.
        let payload = unsafe { &*self.payload.get() };
        if prev_in_flight >= payload.max_lanes {
            return (false, 0);
        }
        let total = payload.total_items;
        let grain = payload.grain;
        let func = payload.func.expect("active job slot has function");
        let arg = payload.arg;
        let scratch_req = payload.scratch_req;
        let priority = payload.priority;
        let cancel = &payload.cancel;

        if self.stop.load(Ordering::Acquire) {
            return (false, 0);
        }
        if cancel.is_cancelled() {
            self.was_cancelled.store(true, Ordering::Release);
            self.stop.store(true, Ordering::Release);
            return (false, 0);
        }

        // The scheduler may replace workers between successive callbacks.
        // Claim before advancing the cursor, so a failed claim loses no work.
        if payload.use_scratch_lanes {
            let Some(idx) = self.scratch_lanes[..payload.max_lanes]
                .iter()
                .position(|busy| {
                    !busy.load(Ordering::Relaxed) && !busy.swap(true, Ordering::Acquire)
                })
            else {
                return (false, 0);
            };
            in_flight.scratch_lane = Some(idx);
        }
        let start = if is_fast_core || is_driver {
            self.next_item.fetch_add(grain, Ordering::Relaxed)
        } else {
            let cutoff = total.saturating_sub(payload.ecore_tail_reserve);
            let mut cur_next = self.next_item.load(Ordering::Relaxed);
            loop {
                if cur_next >= cutoff {
                    return (false, 0);
                }
                match self.next_item.compare_exchange_weak(
                    cur_next,
                    cur_next + grain,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break cur_next,
                    Err(actual) => cur_next = actual,
                }
            }
        };
        if start >= total {
            self.exhausted.store(true, Ordering::Release);
            return (false, 0);
        }
        let end = (start + grain).min(total);
        if end >= total {
            self.exhausted.store(true, Ordering::Release);
        }

        ensure_arena_capacity(arena, scratch_req);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            ActiveSlotFrame::run(self as *const JobSlot, || {
                let _depth = ParallelDepthGuard::enter();
                let _ambient = AmbientContextGuard::install(priority, cancel.clone());
                let mut ctx = TaskContext {
                    stack: MemStack::new(arena),
                    // Only internal executor trampolines see logical lane IDs.
                    lane_id: in_flight.scratch_lane.unwrap_or(lane_id),
                    is_fast_core,
                    cancel,
                };
                // SAFETY: caller guarantees `func(arg, start, end, ctx)` is Sync and alive until
                // `in_flight == 0`.
                unsafe { func(arg, start, end, &mut ctx) };
            });
        }));

        if let Err(err) = outcome {
            self.stop.store(true, Ordering::Release);
            let mut guard = self
                .panic_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.is_none() {
                *guard = Some(err);
                self.has_panic.store(true, Ordering::Release);
            }
        }

        (true, end - start)
    }
}

/// RAII guard ensuring workers are fully drained and the [`JobSlot`] is returned even on unwind.
pub(super) struct SlotGuard<'a> {
    pub(super) core: &'a SchedulerCore,
    pub(super) slot: &'a JobSlot,
    pub(super) slot_idx: usize,
    pub(super) priority: JobPriority,
    pub(super) use_ecores: bool,
    pub(super) released: bool,
}

impl SlotGuard<'_> {
    fn release_and_collect(&mut self) -> (bool, Option<Box<dyn Any + Send>>) {
        if self.released {
            return (false, None);
        }
        self.released = true;
        let bit = 1u64 << self.slot_idx;
        match self.priority {
            JobPriority::Interactive => {
                self.core.interactive_mask.fetch_and(!bit, Ordering::AcqRel);
            }
            JobPriority::Batch => {
                self.core.batch_mask.fetch_and(!bit, Ordering::AcqRel);
                if self.use_ecores {
                    self.core.ecore_batch_mask.fetch_and(!bit, Ordering::AcqRel);
                }
            }
        }
        self.slot.exhausted.store(true, Ordering::Release);
        let mut cur = self.slot.control.load(Ordering::Acquire);
        loop {
            let draining = (cur & !STATE_MASK) | SLOT_DRAINING;
            match self.slot.control.compare_exchange_weak(
                cur,
                draining,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let mut spins = 0u32;
        while self.slot.in_flight_count() > 0 {
            if spins < DRIVER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                self.slot.park_if_in_flight();
                spins = 0;
            }
        }
        // All workers have drained (`in_flight == 0` under `SLOT_DRAINING`), so reading status
        // and clearing panic/payload state is race-free.
        let was_cancelled = self.slot.was_cancelled.load(Ordering::Acquire);
        let panic_err = if self.slot.has_panic.swap(false, Ordering::AcqRel) {
            self.slot
                .panic_payload
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
        } else {
            None
        };
        // SAFETY: `in_flight == 0` and state is `SLOT_DRAINING`, so no worker can enter.
        unsafe {
            let p = &mut *self.slot.payload.get();
            p.func = None;
            p.arg = std::ptr::null();
            p.cancel = CancelToken::None;
        }
        let cur = self.slot.control.load(Ordering::Relaxed);
        self.slot
            .control
            .store((cur & !STATE_MASK) | SLOT_FREE, Ordering::Release);
        (was_cancelled, panic_err)
    }
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let _ = self.release_and_collect();
    }
}

fn run_inline_serial_core<F>(
    core: &SchedulerCore,
    n: usize,
    opts: &DispatchOptions,
    use_caller_stack: bool,
    f: &F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    let mut cancelled = false;
    let min_bytes =
        if (use_caller_stack || is_in_parallel_scope()) && opts.scratch_req.size_bytes() == 0 {
            0
        } else {
            core.policy.worker_arena_bytes
        };
    let _ambient = AmbientContextGuard::install(opts.priority, opts.cancel.clone());
    with_driver_arena(min_bytes, opts.scratch_req, |arena| {
        for i in 0..n {
            if opts.cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let mut ctx = TaskContext {
                stack: MemStack::new(arena),
                lane_id: 0,
                is_fast_core: true,
                cancel: &opts.cancel,
            };
            f(i, &mut ctx);
            core.stats.fast_tasks.fetch_add(1, Ordering::Relaxed);
        }
    });
    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        Err(Cancelled)
    } else {
        Ok(())
    }
}

pub(super) fn par_for_each_core<F>(
    core: &Arc<SchedulerCore>,
    scheduler_opt: Option<&WorkScheduler>,
    n: usize,
    mut opts: DispatchOptions,
    allow_budgeted_nesting: bool,
    f: F,
) -> Result<(), Cancelled>
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    if n == 0 {
        return Ok(());
    }
    if matches!(opts.cancel, CancelToken::None) {
        let ambient = current_ambient_cancel();
        if !matches!(ambient, CancelToken::None) {
            opts.cancel = ambient;
        }
    }
    if opts.cancel.is_cancelled() {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }

    match opts.priority {
        JobPriority::Interactive => {
            core.stats.interactive_jobs.fetch_add(1, Ordering::Relaxed);
        }
        JobPriority::Batch => {
            core.stats.batch_jobs.fetch_add(1, Ordering::Relaxed);
        }
    }

    let fast_lanes = core.fast_lanes();
    let eff_bg = core.eff_bg();
    let arbiter = core.arbiter();
    let arbiter_leased_batch =
        opts.priority == JobPriority::Batch && arbiter.is_interactive_lease_active();
    let reserved_super = if arbiter_leased_batch {
        arbiter.reserved_super_lanes_for(&core.policy)
    } else {
        0
    };
    let fast_limit_for_job = if arbiter_leased_batch {
        arbiter.batch_fast_lane_cap_for(&core.policy)
    } else {
        fast_lanes
    };

    let mut max_lanes = opts.max_lanes.unwrap_or(usize::MAX);
    if arbiter_leased_batch
        && let Some(cap) =
            arbiter.effective_lane_cap_for(&core.policy, opts.priority, opts.fast_cores_only)
    {
        max_lanes = max_lanes.min(cap);
        arbiter.record_batch_lane_cap();
    }
    if let Some(cap) = current_lane_cap() {
        max_lanes = max_lanes.min(cap);
    }
    if is_in_parallel_scope() && !allow_budgeted_nesting {
        max_lanes = 1;
    }
    let grain = opts.grain.max(1);
    let num_chunks = n.div_ceil(grain);

    if max_lanes <= 1 || num_chunks <= 1 || core.fast_wakers.is_empty() {
        return run_inline_serial_core(core, n, &opts, allow_budgeted_nesting, &f);
    }

    let Some(slot_idx) = core.acquire_slot(opts.priority) else {
        return run_inline_serial_core(core, n, &opts, allow_budgeted_nesting, &f);
    };

    let mut use_ecores = opts.priority == JobPriority::Batch
        && !opts.fast_cores_only
        && eff_bg > 0
        && max_lanes > fast_limit_for_job
        && num_chunks > fast_lanes
        && core.policy.should_use_ecores(n, opts.est_task_us);
    if use_ecores {
        if let Some(scheduler) = scheduler_opt {
            scheduler.ensure_ecores_started();
        } else if core.ecore_wakers.iter().any(|w| w.thread.get().is_none()) {
            use_ecores = false;
        }
    }

    let slots = match opts.priority {
        JobPriority::Interactive => &core.interactive_slots[..],
        JobPriority::Batch => &core.batch_slots[..],
    };
    let slot = &slots[slot_idx];

    unsafe fn trampoline<F: Fn(usize, &mut TaskContext<'_>) + Sync>(
        arg: *const (),
        start: usize,
        end: usize,
        ctx: &mut TaskContext<'_>,
    ) {
        // SAFETY: `arg` points to caller's `&F` which stays live until `in_flight == 0`.
        let f = unsafe { &*arg.cast::<F>() };
        for i in start..end {
            if ctx.is_cancelled() {
                break;
            }
            f(i, ctx);
        }
    }

    slot.next_item.store(0, Ordering::Relaxed);
    slot.exhausted.store(false, Ordering::Relaxed);
    slot.stop.store(false, Ordering::Relaxed);
    if slot.has_panic.swap(false, Ordering::AcqRel) {
        let mut guard = slot
            .panic_payload
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }
    slot.was_cancelled.store(false, Ordering::Relaxed);
    slot.allow_ecores.store(use_ecores, Ordering::Relaxed);
    // SAFETY: slot state is `SLOT_RESERVED` with `in_flight == 0`, so we have exclusive access.
    unsafe {
        *slot.payload.get() = JobPayload {
            func: Some(trampoline::<F>),
            arg: (&f as *const F).cast(),
            total_items: n,
            grain,
            max_lanes,
            use_scratch_lanes: allow_budgeted_nesting,
            ecore_tail_reserve: if use_ecores {
                fast_lanes.saturating_mul(grain)
            } else {
                0
            },
            scratch_req: opts.scratch_req,
            priority: opts.priority,
            cancel: opts.cancel.clone(),
        };
    }

    let bit = 1u64 << slot_idx;
    let cur_ctrl = slot.control.load(Ordering::Relaxed);
    let next_epoch = cur_ctrl.wrapping_add(EPOCH_ONE) & !((1u64 << EPOCH_SHIFT) - 1);
    slot.control
        .store(next_epoch | SLOT_ACTIVE, Ordering::Release);
    match opts.priority {
        JobPriority::Interactive => {
            core.interactive_mask.fetch_or(bit, Ordering::SeqCst);
        }
        JobPriority::Batch => {
            core.batch_mask.fetch_or(bit, Ordering::SeqCst);
            if use_ecores {
                core.ecore_batch_mask.fetch_or(bit, Ordering::SeqCst);
            }
        }
    }

    let mut guard = SlotGuard {
        core,
        slot,
        slot_idx,
        priority: opts.priority,
        use_ecores,
        released: false,
    };

    let fast_needed = num_chunks
        .saturating_sub(1)
        .min(max_lanes.saturating_sub(1))
        .min(fast_limit_for_job.saturating_sub(1));
    if arbiter_leased_batch && reserved_super > 0 {
        core.wake_fast_workers_from(reserved_super, fast_needed);
    } else {
        core.wake_fast_workers(fast_needed);
    }
    if use_ecores {
        let eff_needed = num_chunks
            .saturating_sub(fast_limit_for_job)
            .min(max_lanes.saturating_sub(fast_limit_for_job));
        core.wake_ecore_workers(eff_needed);
    }

    let (driver_lane_id, driver_is_fast) = current_thread_lane_for(core);
    let _scheduler_scope = CurrentSchedulerGuard::enter_driver(Arc::clone(core));
    let min_driver_bytes = if allow_budgeted_nesting && opts.scratch_req.size_bytes() == 0 {
        0
    } else {
        core.policy.worker_arena_bytes
    };
    with_driver_arena(min_driver_bytes, opts.scratch_req, |arena| {
        let mut driver_items = 0u64;
        let mut drive_spins = 0u32;

        loop {
            if opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    drive_spins = 0;
                    continue;
                }
            }

            let (worked, items) =
                slot.try_run_one_driver_chunk(driver_lane_id, driver_is_fast, arena);
            if worked {
                driver_items += items as u64;
                drive_spins = 0;
                continue;
            }

            if slot.next_item.load(Ordering::Acquire) >= n || slot.stop.load(Ordering::Acquire) {
                break;
            }

            if opts.cancel.is_cancelled() {
                slot.was_cancelled.store(true, Ordering::Release);
                slot.stop.store(true, Ordering::Release);
                break;
            }

            if drive_spins < 256 {
                std::hint::spin_loop();
                drive_spins += 1;
            } else {
                thread::yield_now();
            }
        }

        let mut spins = 0u32;
        while slot.in_flight_count() > 0 {
            if !allow_budgeted_nesting
                && driver_is_fast
                && opts.priority == JobPriority::Batch
                && core.interactive_mask.load(Ordering::Acquire) != 0
            {
                let helped = core.try_run_interactive_task(driver_lane_id, arena);
                if helped > 0 {
                    driver_items += helped as u64;
                    spins = 0;
                    continue;
                }
            }

            if spins < DRIVER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                slot.park_if_in_flight();
                spins = 0;
            }
        }

        if driver_items > 0 {
            if driver_is_fast {
                core.stats
                    .fast_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            } else {
                core.stats
                    .ecore_tasks
                    .fetch_add(driver_items, Ordering::Relaxed);
            }
        }
    });

    let (slot_cancelled, panic_err) = guard.release_and_collect();
    drop(guard);
    let cancelled = slot_cancelled || opts.cancel.is_cancelled();

    if let Some(payload) = panic_err {
        resume_unwind(payload);
    }
    if cancelled {
        core.stats.cancelled_jobs.fetch_add(1, Ordering::Relaxed);
        return Err(Cancelled);
    }
    Ok(())
}

fn par_for_each_fission_core<F>(core: &Arc<SchedulerCore>, n: usize, opts: DispatchOptions, f: F)
where
    F: Fn(usize, &mut TaskContext<'_>) + Sync,
{
    let priority = opts.priority;
    with_ambient_context(priority, CancelToken::None, || {
        par_for_each_core(core, None, n, opts.with_cancel(CancelToken::None), true, f)
    })
    .expect("non-cancellable Executor fission dispatch cannot be cancelled");
}

/// Zero-allocation lane-capped scheduler partition implementing [`ParallelBackend`].
pub struct SchedulerPartition {
    core: Arc<SchedulerCore>,
    table_base: *const SchedulerPartition,
    lanes: usize,
    fast_only: bool,
}

// SAFETY: `core` is `Arc<SchedulerCore>` (`Send + Sync`), and `table_base` points into
// the immutable `Box<[SchedulerPartition]>` owned by the `WorkScheduler` from which any
// `&'a SchedulerPartition` is borrowed.
unsafe impl Send for SchedulerPartition {}
unsafe impl Sync for SchedulerPartition {}

impl std::fmt::Debug for SchedulerPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerPartition")
            .field("lanes", &self.lanes)
            .field("fast_only", &self.fast_only)
            .finish()
    }
}

/// Heap-owned table of [`SchedulerPartition`] entries whose self-referential `table_base`
/// pointers remain provenance-valid across moves of the owning [`WorkScheduler`].
pub(super) struct SchedulerPartitionTable {
    ptr: NonNull<[SchedulerPartition]>,
}

// SAFETY: `SchedulerPartitionTable` exclusively owns an immutable `[SchedulerPartition]` slice,
// and `SchedulerPartition` is `Send + Sync`.
unsafe impl Send for SchedulerPartitionTable {}
unsafe impl Sync for SchedulerPartitionTable {}

impl Deref for SchedulerPartitionTable {
    type Target = [SchedulerPartition];

    #[inline]
    fn deref(&self) -> &[SchedulerPartition] {
        // SAFETY: `self.ptr` points to a live heap slice until `Drop`.
        unsafe { self.ptr.as_ref() }
    }
}

impl Drop for SchedulerPartitionTable {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was produced by `Box::into_raw` and is exclusively owned by `self`.
        unsafe {
            drop(Box::from_raw(self.ptr.as_ptr()));
        }
    }
}

impl SchedulerPartition {
    /// Total execution lanes in this partition (calling thread + background workers).
    #[inline]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    pub(super) fn build_table(
        core: &Arc<SchedulerCore>,
        bg_lanes: usize,
        fast_only: bool,
    ) -> SchedulerPartitionTable {
        // Keep a serial partition too. Lane limits must preserve backend capabilities.
        let raw: *mut [Self] = Box::into_raw(
            (0..=bg_lanes)
                .map(|idx| Self {
                    core: Arc::clone(core),
                    table_base: std::ptr::null(),
                    lanes: idx + 1,
                    fast_only,
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let len = raw.len();
        let base: *mut Self = raw.cast::<Self>();
        for i in 0..len {
            // SAFETY: `i < len`, we exclusively own `raw`, and raw-pointer initialization avoids
            // creating `&mut [Self]` that would invalidate `table_base` under Stacked/Tree Borrows.
            unsafe {
                let entry = base.add(i);
                std::ptr::addr_of_mut!((*entry).table_base).write(base.cast_const());
            }
        }
        // SAFETY: `Box::into_raw` never returns null.
        SchedulerPartitionTable {
            ptr: unsafe { NonNull::new_unchecked(raw) },
        }
    }

    #[inline]
    fn sub_lanes(&self, sub_lanes: usize) -> Option<&Self> {
        if sub_lanes == 0 || sub_lanes > self.lanes || self.table_base.is_null() {
            None
        } else {
            // SAFETY: `table_base` points to index 0 (`lanes == 1`) of the live
            // `Box<[SchedulerPartition]>` containing `self` at index `self.lanes - 1`.
            Some(unsafe { &*self.table_base.add(sub_lanes - 1) })
        }
    }
}

impl ParallelBackend for SchedulerPartition {
    #[inline]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        in_scheduler_scope(&self.core)
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        super::is_ambient_cancelled()
    }

    #[inline]
    fn matrix_governor(&self) -> Option<&dyn gemmstone_core::MatrixUnitGovernor> {
        Some(self.core.governor())
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }
        let lo = boundary(part_index, self.lanes, total_parts);
        let hi = boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo);
        self.sub_lanes(share.max(1))
            .map(|p| p as &dyn ParallelBackend)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if n == 1 {
            let exec = self
                .sub_lanes(effective_lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            f(0, exec, stack);
            return;
        }
        if effective_lanes <= 1 {
            for i in 0..n {
                f(i, Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            }
            return;
        }
        let (buf, stride) = lane_storage(stack, effective_lanes);
        let base = SyncMutPtr::new(buf.as_mut_ptr());
        let opts = if self.fast_only {
            DispatchOptions::from_ambient_fast()
        } else {
            DispatchOptions::from_ambient_batch(self.core.policy.ecore_min_task_us.max(500))
        };
        // No worker-arena request. The caller has already supplied storage.
        let opts = opts.with_max_lanes(effective_lanes).with_grain(1);
        par_for_each_fission_core(&self.core, n, opts, |i, ctx| {
            let (lo, hi) = if n < effective_lanes {
                (
                    boundary(i, effective_lanes, n),
                    boundary(i + 1, effective_lanes, n),
                )
            } else {
                (ctx.lane_id, ctx.lane_id + 1)
            };
            let lanes = hi - lo;
            let exec = self
                .sub_lanes(lanes)
                .map_or(Executor::Seq, |p| Executor::Backend(p));
            // SAFETY: for fewer tasks than lanes each index is claimed once
            // and owns a disjoint range. Otherwise JobSlot holds an exclusive
            // logical lane until this callback returns, even on panic. Inline
            // fallback only uses lane 0. Both ranges lie within buf and the
            // dispatch drains every callback before ending its borrow.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(base.as_ptr().add(lo * stride), lanes * stride)
            };
            with_fission_budget(lanes, || f(i, exec, MemStack::new(slice)));
        });
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let effective_lanes = if is_in_parallel_scope() {
            self.lanes.min(current_fission_budget())
        } else {
            self.lanes
        };
        if effective_lanes <= 1 {
            left(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            right(Executor::Backend(self.sub_lanes(1).unwrap()), stack);
            return;
        }

        let left_lanes = effective_lanes / 2;
        let right_lanes = effective_lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));

        let (buf, stride) = lane_storage(stack, effective_lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        let opts = DispatchOptions::from_ambient_fast()
            .with_cancel(CancelToken::None)
            .with_max_lanes(2)
            .with_grain(1);

        struct SyncCell<T>(UnsafeCell<Option<T>>);
        impl<T> SyncCell<T> {
            #[inline]
            fn get(&self) -> *mut Option<T> {
                self.0.get()
            }
        }
        // SAFETY: slot 0 is exclusively accessed by task index 0, slot 1 by task index 1,
        // and `par_for_each_fission_core` joins all lanes before returning.
        unsafe impl<T: Send> Sync for SyncCell<T> {}

        let left_cell = SyncCell(UnsafeCell::new(Some((left, left_buf))));
        let right_cell = SyncCell(UnsafeCell::new(Some((right, right_buf))));
        par_for_each_fission_core(&self.core, 2, opts, |idx, _ctx| {
            if idx == 0 {
                // SAFETY: unique task index 0 owns `left_cell`.
                let (func, lbuf) = unsafe { (*left_cell.get()).take().expect("join left") };
                with_fission_budget(left_lanes, || {
                    func(left_exec, MemStack::new(lbuf));
                });
            } else {
                // SAFETY: unique task index 1 owns `right_cell`.
                let (func, rbuf) = unsafe { (*right_cell.get()).take().expect("join right") };
                with_fission_budget(right_lanes, || {
                    func(right_exec, MemStack::new(rbuf));
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::SLOTS_PER_LANE;
    use crate::scheduler::tests::test_policy;
    use crate::scheduler::{
        CancelToken, Cancelled, DispatchOptions, JobPriority, WorkScheduler,
        current_ambient_priority, is_ambient_cancelled, with_ambient_context,
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn rapid_slot_reuse_5000_micro_barriers_zero_aba_or_hang() {
        let scheduler = WorkScheduler::with_policy(test_policy(6, 0));
        let mut buf = vec![0usize; 16];
        for iter in 0..5_000usize {
            scheduler
                .par_chunks_mut(
                    &mut buf,
                    2,
                    DispatchOptions::interactive(),
                    |base, slice, _| {
                        for (k, v) in slice.iter_mut().enumerate() {
                            *v = iter + base + k;
                        }
                    },
                )
                .unwrap();
            assert_eq!(buf[0], iter);
            assert_eq!(buf[15], iter + 15);
        }
    }

    #[test]
    fn workers_inherit_slot_ambient_priority() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let worker_runs = AtomicUsize::new(0);
        scheduler
            .par_for_each_with_options(
                32,
                DispatchOptions::interactive().with_grain(1),
                |_, ctx| {
                    assert_eq!(
                        current_ambient_priority(),
                        Some(JobPriority::Interactive),
                        "lane {} must observe Interactive ambient priority",
                        ctx.lane_id
                    );
                    if ctx.lane_id > 0 {
                        worker_runs.fetch_add(1, Ordering::Relaxed);
                    }
                    thread::sleep(Duration::from_micros(100));
                },
            )
            .unwrap();
        assert!(
            worker_runs.load(Ordering::Relaxed) > 0,
            "expected at least one background worker to participate"
        );

        let batch_worker_runs = AtomicUsize::new(0);
        scheduler
            .par_for_each_with_options(
                32,
                DispatchOptions::batch(100).fast_only().with_grain(1),
                |_, ctx| {
                    assert_eq!(
                        current_ambient_priority(),
                        Some(JobPriority::Batch),
                        "lane {} must observe Batch ambient priority",
                        ctx.lane_id
                    );
                    if ctx.lane_id > 0 {
                        batch_worker_runs.fetch_add(1, Ordering::Relaxed);
                    }
                    thread::sleep(Duration::from_micros(100));
                },
            )
            .unwrap();
        assert!(batch_worker_runs.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn cancelled_batch_driver_helping_interactive_job_does_not_leak_cancel() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(3, 0)));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let batch_token = CancelToken::flag(Arc::clone(&cancel_flag));

        let batch_in_flight = Arc::new(AtomicBool::new(false));
        let ui_started = Arc::new(AtomicBool::new(false));
        let ui_saw_cancel = Arc::new(AtomicBool::new(false));
        let ui_wrong_prio = Arc::new(AtomicBool::new(false));

        let s_ui = Arc::clone(&scheduler);
        let bif = Arc::clone(&batch_in_flight);
        let cf = Arc::clone(&cancel_flag);
        let us = Arc::clone(&ui_started);
        let usc = Arc::clone(&ui_saw_cancel);
        let uwp = Arc::clone(&ui_wrong_prio);

        let ui_thread = thread::spawn(move || {
            while !bif.load(Ordering::Acquire) {
                thread::yield_now();
            }
            cf.store(true, Ordering::Release);
            us.store(true, Ordering::Release);
            for _ in 0..8 {
                s_ui.par_for_each_with_options(
                    16,
                    DispatchOptions::interactive().with_grain(1),
                    |_, ctx| {
                        if is_ambient_cancelled() || ctx.is_cancelled() {
                            usc.store(true, Ordering::SeqCst);
                        }
                        if current_ambient_priority() != Some(JobPriority::Interactive) {
                            uwp.store(true, Ordering::SeqCst);
                        }
                        thread::sleep(Duration::from_micros(50));
                    },
                )
                .unwrap();
            }
        });

        let res = with_ambient_context(JobPriority::Batch, batch_token.clone(), || {
            scheduler.par_for_each_with_options(
                16,
                DispatchOptions::batch(100)
                    .fast_only()
                    .with_cancel(batch_token)
                    .with_grain(1),
                |_, ctx| {
                    if ctx.lane_id > 0 {
                        batch_in_flight.store(true, Ordering::Release);
                        // Hold this worker briefly so the cancelled driver stays in its drain
                        // loop and helps the concurrent Interactive job.
                        thread::sleep(Duration::from_millis(5));
                    } else {
                        while !ui_started.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    }
                },
            )
        });
        assert_eq!(res, Err(Cancelled));
        ui_thread.join().unwrap();

        assert!(
            !ui_saw_cancel.load(Ordering::SeqCst),
            "cancelled Batch driver must never leak ambient cancellation into Interactive jobs"
        );
        assert!(
            !ui_wrong_prio.load(Ordering::SeqCst),
            "Interactive job must always observe Interactive ambient priority"
        );
    }

    #[test]
    fn repeated_panics_across_slot_reuse_never_drop_panic_payload() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        // Exceed `SLOTS_PER_LANE` to guarantee slots are repeatedly reused after panics.
        for round in 0..(SLOTS_PER_LANE + 4) {
            let res = catch_unwind(AssertUnwindSafe(|| {
                scheduler.par_for_each_indexed(16, JobPriority::Interactive, |i, _| {
                    if i == round % 16 {
                        panic!("round {round} panic");
                    }
                });
            }));
            assert!(res.is_err(), "panic in round {round} must not be swallowed");
        }
        // Verify slots remain healthy afterwards.
        let sum: usize = scheduler
            .par_map_indexed(32, JobPriority::Interactive, |i, _| i + 1)
            .into_iter()
            .sum();
        assert_eq!(sum, (1..=32).sum::<usize>());
    }

    #[test]
    fn driver_parks_and_wakes_cleanly_on_skewed_tail() {
        let scheduler = WorkScheduler::with_policy(test_policy(4, 0));
        let completed = AtomicUsize::new(0);

        for _ in 0..3 {
            completed.store(0, Ordering::Relaxed);
            scheduler.par_for_each_indexed(8, JobPriority::Batch, |i, ctx| {
                if ctx.lane_id > 0 && i == 1 {
                    thread::sleep(Duration::from_millis(15));
                }
                completed.fetch_add(1, Ordering::Relaxed);
            });

            assert_eq!(completed.load(Ordering::Acquire), 8);
        }

        // Confirm no slot retains a stale `driver_waiting` flag or thread handle.
        for slot in &scheduler.core.batch_slots[..] {
            assert!(!slot.driver_waiting.load(Ordering::Acquire));
            assert!(slot.driver_waiter.lock().unwrap().is_none());
        }
    }

    #[test]
    fn batch_driver_helps_interactive_mid_batch_before_exhausting_batch() {
        let scheduler = Arc::new(WorkScheduler::with_policy(test_policy(2, 0)));
        let driver_tid = thread::current().id();
        let driver_in_first_chunk = Arc::new(AtomicBool::new(false));
        let ui_ready = Arc::new(AtomicBool::new(false));
        let driver_helped_ui_early = Arc::new(AtomicBool::new(false));
        let batch_items_done = Arc::new(AtomicUsize::new(0));

        let s_ui = Arc::clone(&scheduler);
        let dfc = Arc::clone(&driver_in_first_chunk);
        let ur = Arc::clone(&ui_ready);
        let dhu = Arc::clone(&driver_helped_ui_early);
        let bid = Arc::clone(&batch_items_done);

        let ui_thread = thread::spawn(move || {
            while !dfc.load(Ordering::Acquire) {
                thread::yield_now();
            }

            let ui_started = AtomicBool::new(false);
            s_ui.par_for_each_with_options(
                16,
                DispatchOptions::interactive().with_grain(1),
                |_, _| {
                    if !ui_started.swap(true, Ordering::AcqRel) {
                        ur.store(true, Ordering::Release);
                    }
                    if thread::current().id() == driver_tid && bid.load(Ordering::Acquire) < 16 {
                        dhu.store(true, Ordering::SeqCst);
                    }
                    thread::sleep(Duration::from_millis(1));
                },
            )
            .unwrap();
        });

        scheduler
            .par_for_each_with_options(
                16,
                DispatchOptions::batch(100).fast_only().with_grain(1),
                |_, ctx| {
                    if ctx.lane_id == 0 && !driver_in_first_chunk.swap(true, Ordering::AcqRel) {
                        while !ui_ready.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    } else if ctx.lane_id > 0 {
                        thread::sleep(Duration::from_millis(2));
                    }
                    batch_items_done.fetch_add(1, Ordering::AcqRel);
                },
            )
            .unwrap();

        ui_thread.join().unwrap();

        assert_eq!(batch_items_done.load(Ordering::Acquire), 16);
        assert!(
            driver_helped_ui_early.load(Ordering::SeqCst),
            "Batch driver should help Interactive work between batch chunks"
        );
    }

    #[test]
    fn ecore_tail_reserve_scales_with_grain() {
        let mut policy = test_policy(2, 2);
        policy.ecore_min_batch_items = 4;
        policy.ecore_min_task_us = 100;
        let scheduler = WorkScheduler::with_policy(policy);

        // `num_chunks == 2 <= fast_lanes` must not even spawn E-cores.
        scheduler
            .par_for_each_with_options(16, DispatchOptions::batch(500).with_grain(8), |_, _| {})
            .unwrap();
        assert!(!scheduler.ecores_spawned());

        // With `n = 48, grain = 8, fast_lanes = 2`, the final `2 * 8 = 16` items (`32..48`)
        // must remain strictly reserved for fast cores.
        let ecore_touched_tail = AtomicBool::new(false);
        scheduler
            .par_for_each_with_options(48, DispatchOptions::batch(500).with_grain(8), |i, ctx| {
                if !ctx.is_fast_core && i >= 32 {
                    ecore_touched_tail.store(true, Ordering::SeqCst);
                }
                if ctx.is_fast_core {
                    thread::sleep(Duration::from_micros(200));
                }
            })
            .unwrap();

        assert!(scheduler.ecores_spawned());
        assert!(
            !ecore_touched_tail.load(Ordering::SeqCst),
            "E-cores must never steal chunks inside `fast_lanes * grain` tail reserve"
        );
    }
}
