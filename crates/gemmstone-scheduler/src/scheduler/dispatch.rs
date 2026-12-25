//! Fluent Rayon/Cilk-inspired [`Dispatch`] builder over [`WorkScheduler`].
//!
//! Composes priority, cancellation, grain size, serial cutoffs, per-lane reusable state,
//! fallible mutable slice traversal, deterministic ordered reductions, and heterogeneous
//! fork-join (`join` / `try_join`) on top of the single persistent [`WorkScheduler`] pool
//! without `ParallelIterator` trait overhead or non-deterministic floating-point splits.
#![deny(unsafe_op_in_unsafe_fn)]

use super::context::{
    CancelToken, Cancelled, DispatchOptions, TaskContext, current_ambient_cancel,
    is_in_parallel_scope, with_ambient_context, with_driver_arena,
};
use super::{SyncMutPtr, WorkScheduler};
use gemmstone_core::{MemStack, StackReq};
use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

mod sealed {
    pub trait Sealed {}
}

/// Marker indicating no automatic cancellation-to-error conversion is attached to a [`Dispatch`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NoCancel;

/// Wrapper holding a closure that maps cooperative cancellation into a caller error type `E`.
#[derive(Clone, Copy, Debug)]
pub struct MapCancel<F>(pub(super) F);

impl sealed::Sealed for NoCancel {}
impl<F> sealed::Sealed for MapCancel<F> {}

/// Sealed cancellation-mapping policy used by [`Dispatch`] and [`LaneDispatch`] fallible methods.
pub trait CancelPolicy<E>: sealed::Sealed + Sync {
    /// True when this policy converts observed [`CancelToken`] signals into `Err(E)`.
    const MAPS_CANCEL: bool;

    /// Construct the mapped cancellation error, or `None` for [`NoCancel`].
    fn make_cancel_err(&self) -> Option<E>;
}

impl<E> CancelPolicy<E> for NoCancel {
    const MAPS_CANCEL: bool = false;

    #[inline]
    fn make_cancel_err(&self) -> Option<E> {
        None
    }
}

impl<E, F> CancelPolicy<E> for MapCancel<F>
where
    F: Fn() -> E + Sync,
{
    const MAPS_CANCEL: bool = true;

    #[inline]
    fn make_cancel_err(&self) -> Option<E> {
        Some((self.0)())
    }
}

/// Fluent parallel job builder borrowing a [`WorkScheduler`].
///
/// Construct via [`WorkScheduler::dispatch`], [`WorkScheduler::interactive`],
/// [`WorkScheduler::batch`], [`WorkScheduler::ambient_fast`], or
/// [`WorkScheduler::ambient_batch`].
#[derive(Clone, Debug)]
pub struct Dispatch<'s, C = NoCancel> {
    scheduler: &'s WorkScheduler,
    opts: DispatchOptions,
    min_len: usize,
    force_serial: bool,
    cancel_policy: C,
}

/// Fluent parallel job builder carrying a lazy per-lane state initializer (`Init`).
///
/// Created by [`Dispatch::with_lane_state`]. Automatically bypasses per-lane `Mutex`
/// allocation and job-slot synchronization whenever execution runs serially.
#[derive(Clone, Debug)]
pub struct LaneDispatch<'s, Init, C = NoCancel> {
    dispatch: Dispatch<'s, C>,
    init_lane: Init,
}

impl<'s> Dispatch<'s, NoCancel> {
    #[inline]
    pub(super) fn new(scheduler: &'s WorkScheduler, opts: DispatchOptions) -> Self {
        Self {
            scheduler,
            opts,
            min_len: 2,
            force_serial: false,
            cancel_policy: NoCancel,
        }
    }
}

impl<'s, C> Dispatch<'s, C> {
    /// Set how many work items each steal claims at once (`>= 1`).
    #[must_use]
    #[inline]
    pub fn grain(mut self, grain: usize) -> Self {
        self.opts.grain = grain.max(1);
        self
    }

    /// Cap concurrent execution lanes, including the calling driver thread (`>= 1`).
    #[must_use]
    #[inline]
    pub fn max_lanes(mut self, max_lanes: usize) -> Self {
        self.opts.max_lanes = Some(max_lanes.max(1));
        self
    }

    /// Restrict execution to `FastPool` cores (`Super + Performance`), never waking E-cores.
    #[must_use]
    #[inline]
    pub fn fast_only(mut self) -> Self {
        self.opts.fast_cores_only = true;
        self
    }

    /// Force inline serial execution when `force_serial` is `true` (e.g., `serial_if(!parallel)`).
    #[must_use]
    #[inline]
    pub fn serial_if(mut self, force_serial: bool) -> Self {
        self.force_serial |= force_serial;
        self
    }

    /// Run inline serially whenever the input length is strictly below `min_len`.
    #[must_use]
    #[inline]
    pub fn min_len(mut self, min_len: usize) -> Self {
        self.min_len = min_len;
        self
    }

    /// Attach an explicit cooperative [`CancelToken`] (overriding any ambient token).
    #[must_use]
    #[inline]
    pub fn cancel(mut self, cancel: CancelToken) -> Self {
        self.opts.cancel = cancel;
        self
    }

    /// Ensure at least `req` scratch space on each worker's [`TaskContext::stack`].
    #[must_use]
    #[inline]
    pub fn scratch(mut self, req: StackReq) -> Self {
        self.opts.scratch_req = req;
        self
    }

    /// Map cooperative cancellation observed before or during a fallible `try_*` dispatch into
    /// a caller error produced by `make_err`.
    #[must_use]
    #[inline]
    pub fn on_cancel<F>(self, make_err: F) -> Dispatch<'s, MapCancel<F>> {
        Dispatch {
            scheduler: self.scheduler,
            opts: self.opts,
            min_len: self.min_len,
            force_serial: self.force_serial,
            cancel_policy: MapCancel(make_err),
        }
    }

    /// Attach a lazy reusable per-lane state initializer for fallible parallel loops.
    #[must_use]
    #[inline]
    pub fn with_lane_state<Init>(self, init_lane: Init) -> LaneDispatch<'s, Init, C> {
        LaneDispatch {
            dispatch: self,
            init_lane,
        }
    }

    #[inline]
    fn resolve_opts(&self, item_count: usize) -> DispatchOptions {
        let mut opts = self.opts.clone();
        if self.force_serial || item_count < self.min_len {
            opts.max_lanes = Some(1);
        }
        opts
    }

    #[inline]
    fn effective_cancel(&self) -> CancelToken {
        if matches!(self.opts.cancel, CancelToken::None) {
            current_ambient_cancel()
        } else {
            self.opts.cancel.clone()
        }
    }

    /// Run `f(index, &mut ctx)` across `0..n`, stopping early on first error or cancellation
    /// and returning the canonical lowest-index `Err(E)`.
    ///
    /// Performs zero heap allocations on the success (`Ok(())`) path in steady state.
    pub fn try_for_each_index<E, F>(self, n: usize, f: F) -> Result<(), E>
    where
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        if n == 0 {
            return Ok(());
        }

        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(n);
        if self.scheduler.should_run_lanes_serially(n, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        f(i, &mut ctx)?;

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                    }

                    Ok(())
                })
            });
        }

        let aborted = AtomicBool::new(false);
        let has_err = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
        let priority = opts.priority;
        let inner_opts = DispatchOptions {
            cancel: CancelToken::None,
            ..opts
        };

        let _ = with_ambient_context(priority, CancelToken::None, || {
            self.scheduler
                .par_for_each_with_options(n, inner_opts, |i, ctx| {
                    if aborted.load(Ordering::Acquire) {
                        return;
                    }

                    if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                        aborted.store(true, Ordering::Release);
                        let mut guard = first_err
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if guard.as_ref().is_none_or(|(prev, _)| i < *prev) {
                            *guard = Some((
                                i,
                                self.cancel_policy
                                    .make_cancel_err()
                                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"),
                            ));
                            has_err.store(true, Ordering::Release);
                        }
                        return;
                    }

                    let mut sub_ctx = TaskContext {
                        stack: ctx.stack,
                        lane_id: ctx.lane_id,
                        is_fast_core: ctx.is_fast_core,
                        cancel: &effective_cancel,
                    };

                    let res = if matches!(effective_cancel, CancelToken::None) {
                        f(i, &mut sub_ctx)
                    } else {
                        with_ambient_context(priority, effective_cancel.clone(), || {
                            f(i, &mut sub_ctx)
                        })
                    };

                    if let Err(err) = res {
                        aborted.store(true, Ordering::Release);
                        let mut guard = first_err
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if guard.as_ref().is_none_or(|(prev, _)| i < *prev) {
                            *guard = Some((i, err));
                            has_err.store(true, Ordering::Release);
                        }
                    }
                })
        });

        if has_err.load(Ordering::Acquire) {
            let err = first_err
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .map(|(_, e)| e);

            if let Some(e) = err {
                if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                    self.scheduler
                        .core
                        .stats
                        .cancelled_jobs
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Err(e);
            }
        }

        Ok(())
    }

    /// Run fallible `f(item, &mut ctx)` across every element of `slice`, returning the canonical
    /// lowest-index `Err(E)` if any element fails or cancels.
    pub fn try_for_each<T, E, F>(self, slice: &[T], f: F) -> Result<(), E>
    where
        T: Sync,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&T, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        self.try_for_each_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Run fallible `f(item, &mut ctx)` across disjoint mutable elements of `slice`, returning
    /// the canonical lowest-index `Err(E)` on failure or cancellation.
    pub fn try_for_each_mut<T, E, F>(self, slice: &mut [T], f: F) -> Result<(), E>
    where
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&mut T, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.try_for_each_index(len, |i, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `try_for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, ctx)
        })
    }

    /// Run fallible `f(chunk_idx, chunk, &mut ctx)` across disjoint mutable chunks of `slice`
    /// (`chunk_idx` matches `slice.chunks_mut(chunk_len).enumerate()`), returning the canonical
    /// lowest-chunk-index `Err(E)` on failure or cancellation.
    pub fn try_for_each_chunks_mut<T, E, F>(
        self,
        slice: &mut [T],
        chunk_len: usize,
        f: F,
    ) -> Result<(), E>
    where
        T: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut [T], &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let step = chunk_len.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());

        self.try_for_each_index(num_chunks, |chunk_idx, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);

            // SAFETY: each `chunk_idx` in `0..num_chunks` maps to a strictly disjoint sub-slice
            // `[start..end)` of `slice`, and all workers join before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(chunk_idx, chunk, ctx)
        })
    }

    /// Fallible deterministic indexed parallel map returning outputs in canonical `0..n` order,
    /// or the canonical lowest-index `Err(E)` on failure or cancellation.
    pub fn try_map_index<R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(usize, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }

        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(n);
        if self.scheduler.should_run_lanes_serially(n, &opts) {
            let mut out = Vec::with_capacity(n);
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        let val = f(i, &mut ctx)?;

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                        out.push(val);
                    }

                    Ok(out)
                })
            });
        }

        let cancel_policy = &self.cancel_policy;
        self.scheduler.par_try_map_indexed(n, opts, |i, ctx| {
            if C::MAPS_CANCEL && ctx.is_cancelled() {
                return Err(cancel_policy
                    .make_cancel_err()
                    .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
            }

            f(i, ctx)
        })
    }

    /// Fallible deterministic parallel map over `slice`, returning outputs in canonical order.
    pub fn try_map<T, R, E, F>(self, slice: &[T], f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        F: Fn(&T, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        self.try_map_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Run two heterogeneous fallible closures potentially in parallel on [`WorkScheduler`].
    ///
    /// If both branches fail, returns `left`'s error deterministically. If `on_cancel` is
    /// attached and cancellation is active before a branch begins, returns the mapped cancel error.
    pub fn try_join<A, B, E, FA, FB>(self, left: FA, right: FB) -> Result<(A, B), E>
    where
        A: Send,
        B: Send,
        E: Send,
        C: CancelPolicy<E>,
        FA: FnOnce() -> Result<A, E> + Send,
        FB: FnOnce() -> Result<B, E> + Send,
    {
        let effective_cancel = self.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.resolve_opts(2);
        if self.scheduler.should_run_lanes_serially(2, &opts) {
            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                let a = left()?;

                if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                    self.scheduler
                        .core
                        .stats
                        .cancelled_jobs
                        .fetch_add(1, Ordering::Relaxed);
                    return Err(self
                        .cancel_policy
                        .make_cancel_err()
                        .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                }

                let b = right()?;
                Ok((a, b))
            });
        }

        struct TryJoinState<A, B, E, FA, FB> {
            left: UnsafeCell<Option<FA>>,
            right: UnsafeCell<Option<FB>>,
            out_a: UnsafeCell<Option<Result<A, E>>>,
            out_b: UnsafeCell<Option<Result<B, E>>>,
            aborted: AtomicBool,
        }

        // SAFETY: index 0 exclusively touches `left`/`out_a`, index 1 exclusively touches
        // `right`/`out_b`, and `par_for_each_with_options` joins all workers before reading outputs.
        unsafe impl<A: Send, B: Send, E: Send, FA: Send, FB: Send> Sync
            for TryJoinState<A, B, E, FA, FB>
        {
        }

        let state = TryJoinState {
            left: UnsafeCell::new(Some(left)),
            right: UnsafeCell::new(Some(right)),
            out_a: UnsafeCell::new(None),
            out_b: UnsafeCell::new(None),
            aborted: AtomicBool::new(false),
        };
        let state_ref = &state;
        let priority = opts.priority;
        let slot_opts = DispatchOptions {
            cancel: CancelToken::None,
            grain: 1,
            max_lanes: Some(2),
            ..opts
        };

        let _ = with_ambient_context(priority, CancelToken::None, || {
            self.scheduler
                .par_for_each_with_options(2, slot_opts, |idx, _| {
                    let s = state_ref;
                    if s.aborted.load(Ordering::Acquire) {
                        return;
                    }

                    if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                        s.aborted.store(true, Ordering::Release);
                        let err = self
                            .cancel_policy
                            .make_cancel_err()
                            .expect("MAPS_CANCEL implies make_cancel_err returns Some");

                        // SAFETY: disjoint per-index output slot.
                        unsafe {
                            if idx == 0 {
                                *s.out_a.get() = Some(Err(err));
                            } else {
                                *s.out_b.get() = Some(Err(err));
                            }
                        }
                        return;
                    }

                    let run_branch = || {
                        if idx == 0 {
                            // SAFETY: index 0 exclusively owns `left` and `out_a`.
                            let f = unsafe { (*s.left.get()).take().expect("left closure") };
                            let res = f();
                            if res.is_err() {
                                s.aborted.store(true, Ordering::Release);
                            }
                            unsafe { *s.out_a.get() = Some(res) };
                        } else {
                            // SAFETY: index 1 exclusively owns `right` and `out_b`.
                            let f = unsafe { (*s.right.get()).take().expect("right closure") };
                            let res = f();
                            if res.is_err() {
                                s.aborted.store(true, Ordering::Release);
                            }
                            unsafe { *s.out_b.get() = Some(res) };
                        }
                    };

                    if matches!(effective_cancel, CancelToken::None) {
                        run_branch();
                    } else {
                        with_ambient_context(priority, effective_cancel.clone(), run_branch);
                    }
                })
        });

        let res_a = state.out_a.into_inner();
        let res_b = state.out_b.into_inner();

        match (res_a, res_b) {
            (Some(Err(e)), _) => Err(e),
            (Some(Ok(_)), Some(Err(e))) | (None, Some(Err(e))) => Err(e),
            (Some(Ok(a)), Some(Ok(b))) => Ok((a, b)),
            _ => unreachable!("try_join always records either both Ok values or at least one Err"),
        }
    }
}

impl<'s> Dispatch<'s, NoCancel> {
    /// Execute `f(index, &mut ctx)` across `0..n`.
    pub fn for_each_index<F>(self, n: usize, f: F) -> Result<(), Cancelled>
    where
        F: Fn(usize, &mut TaskContext<'_>) + Sync,
    {
        let opts = self.resolve_opts(n);
        self.scheduler.par_for_each_with_options(n, opts, f)
    }

    /// Execute `f(item, &mut ctx)` across every element of `slice`.
    pub fn for_each<T, F>(self, slice: &[T], f: F) -> Result<(), Cancelled>
    where
        T: Sync,
        F: Fn(&T, &mut TaskContext<'_>) + Sync,
    {
        self.for_each_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Execute `f(item, &mut ctx)` across disjoint mutable elements of `slice`.
    pub fn for_each_mut<T, F>(self, slice: &mut [T], f: F) -> Result<(), Cancelled>
    where
        T: Send,
        F: Fn(&mut T, &mut TaskContext<'_>) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.for_each_index(len, |i, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, ctx);
        })
    }

    /// Execute `f(chunk_idx, chunk, &mut ctx)` across disjoint mutable chunks of `slice`
    /// (`chunk_idx` matches `slice.chunks_mut(chunk_len).enumerate()`).
    pub fn for_each_chunks_mut<T, F>(
        self,
        slice: &mut [T],
        chunk_len: usize,
        f: F,
    ) -> Result<(), Cancelled>
    where
        T: Send,
        F: Fn(usize, &mut [T], &mut TaskContext<'_>) + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let step = chunk_len.max(1);
        let num_chunks = len.div_ceil(step);
        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());

        self.for_each_index(num_chunks, |chunk_idx, ctx| {
            let start = chunk_idx * step;
            let end = (start + step).min(len);

            // SAFETY: each `chunk_idx` in `0..num_chunks` maps to a strictly disjoint sub-slice
            // `[start..end)` of `slice`, and all workers join before returning.
            let chunk = unsafe {
                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(start), end - start)
            };
            f(chunk_idx, chunk, ctx);
        })
    }

    /// Deterministically evaluate `f(index, &mut ctx) -> R` for `0..n` in canonical order.
    pub fn map_index<R, F>(self, n: usize, f: F) -> Result<Vec<R>, Cancelled>
    where
        R: Send,
        F: Fn(usize, &mut TaskContext<'_>) -> R + Sync,
    {
        let opts = self.resolve_opts(n);
        self.scheduler.par_map_indexed_cancellable(n, opts, f)
    }

    /// Deterministically evaluate `f(item, &mut ctx) -> R` across `slice` in canonical order.
    pub fn map<T, R, F>(self, slice: &[T], f: F) -> Result<Vec<R>, Cancelled>
    where
        T: Sync,
        R: Send,
        F: Fn(&T, &mut TaskContext<'_>) -> R + Sync,
    {
        self.map_index(slice.len(), |i, ctx| f(&slice[i], ctx))
    }

    /// Bit-identical ordered parallel reduction across `0..n` using fixed `chunk_len` partitions.
    ///
    /// Every chunk `c` (`0..n.div_ceil(chunk_len)`) starts from `identity()`, folds its indices
    /// strictly in ascending order via `fold`, and chunk accumulators are combined left-to-right
    /// via `combine`. Because chunk boundaries depend only on `(n, chunk_len)` — never on active
    /// thread count or steal order — IEEE-754 results are bit-for-bit identical across `1..N` lanes.
    pub fn reduce_ordered_index<T, Id, Fold, Comb>(
        self,
        n: usize,
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, usize, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        let effective_cancel = self.effective_cancel();
        if effective_cancel.is_cancelled() {
            self.scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(Cancelled);
        }

        if n == 0 {
            return Ok(identity());
        }

        let step = chunk_len.max(1);
        let num_chunks = n.div_ceil(step);
        let opts = self.resolve_opts(n);

        if num_chunks <= 1 || self.scheduler.should_run_lanes_serially(num_chunks, &opts) {
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.scheduler.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    let mut total: Option<T> = None;

                    for chunk_idx in 0..num_chunks {
                        if effective_cancel.is_cancelled() {
                            self.scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(Cancelled);
                        }

                        let start = chunk_idx * step;
                        let end = (start + step).min(n);
                        let mut acc = identity();

                        for i in start..end {
                            if effective_cancel.is_cancelled() {
                                self.scheduler
                                    .core
                                    .stats
                                    .cancelled_jobs
                                    .fetch_add(1, Ordering::Relaxed);
                                return Err(Cancelled);
                            }

                            let mut ctx = TaskContext {
                                stack: MemStack::new(arena),
                                lane_id: 0,
                                is_fast_core: true,
                                cancel: &effective_cancel,
                            };
                            acc = fold(acc, i, &mut ctx);
                        }

                        self.scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);

                        total = Some(match total {
                            None => acc,
                            Some(prev) => combine(prev, acc),
                        });
                    }

                    Ok(total.unwrap_or_else(&identity))
                })
            });
        }

        let partials = self.scheduler.par_map_indexed_cancellable(
            num_chunks,
            opts.with_grain(1),
            |chunk_idx, ctx| {
                let start = chunk_idx * step;
                let end = (start + step).min(n);
                let mut acc = identity();

                for i in start..end {
                    if ctx.is_cancelled() {
                        break;
                    }
                    acc = fold(acc, i, ctx);
                }

                acc
            },
        )?;

        let mut iter = partials.into_iter();
        let first = iter.next().unwrap_or_else(&identity);
        Ok(iter.fold(first, combine))
    }

    /// Bit-identical ordered parallel reduction across `slice` using fixed `chunk_len` partitions.
    pub fn reduce_ordered<Item, T, Id, Fold, Comb>(
        self,
        slice: &[Item],
        chunk_len: usize,
        identity: Id,
        fold: Fold,
        combine: Comb,
    ) -> Result<T, Cancelled>
    where
        Item: Sync,
        T: Send,
        Id: Fn() -> T + Sync,
        Fold: Fn(T, &Item, &mut TaskContext<'_>) -> T + Sync,
        Comb: Fn(T, T) -> T,
    {
        self.reduce_ordered_index(
            slice.len(),
            chunk_len,
            identity,
            |acc, i, ctx| fold(acc, &slice[i], ctx),
            combine,
        )
    }

    /// Run two heterogeneous closures potentially in parallel on [`WorkScheduler`], returning `(A, B)`.
    ///
    /// Inherits configured priority and ambient/explicit cancellation inside both branches without
    /// skipping either branch on cancellation, and executes inline when nested or single-lane.
    pub fn join<A, B, FA, FB>(self, left: FA, right: FB) -> (A, B)
    where
        A: Send,
        B: Send,
        FA: FnOnce() -> A + Send,
        FB: FnOnce() -> B + Send,
    {
        let effective_cancel = self.effective_cancel();
        let opts = self.resolve_opts(2);
        if self.scheduler.should_run_lanes_serially(2, &opts) {
            return with_ambient_context(opts.priority, effective_cancel, || (left(), right()));
        }

        struct JoinState<A, B, FA, FB> {
            left: UnsafeCell<Option<FA>>,
            right: UnsafeCell<Option<FB>>,
            out_a: UnsafeCell<Option<A>>,
            out_b: UnsafeCell<Option<B>>,
        }

        // SAFETY: index 0 exclusively touches `left`/`out_a`, index 1 exclusively touches
        // `right`/`out_b`, and `par_for_each_with_options` joins all workers before reading outputs.
        unsafe impl<A: Send, B: Send, FA: Send, FB: Send> Sync for JoinState<A, B, FA, FB> {}

        let state = JoinState {
            left: UnsafeCell::new(Some(left)),
            right: UnsafeCell::new(Some(right)),
            out_a: UnsafeCell::new(None),
            out_b: UnsafeCell::new(None),
        };
        let state_ref = &state;
        let priority = opts.priority;
        let slot_opts = DispatchOptions {
            cancel: CancelToken::None,
            grain: 1,
            max_lanes: Some(2),
            ..opts
        };

        with_ambient_context(priority, CancelToken::None, || {
            self.scheduler
                .par_for_each_with_options(2, slot_opts, |idx, _| {
                    let s = state_ref;
                    let run_branch = || {
                        if idx == 0 {
                            // SAFETY: index 0 exclusively owns `left` and `out_a`.
                            let f = unsafe { (*s.left.get()).take().expect("left closure") };
                            let a = f();
                            unsafe { *s.out_a.get() = Some(a) };
                        } else {
                            // SAFETY: index 1 exclusively owns `right` and `out_b`.
                            let f = unsafe { (*s.right.get()).take().expect("right closure") };
                            let b = f();
                            unsafe { *s.out_b.get() = Some(b) };
                        }
                    };

                    if matches!(effective_cancel, CancelToken::None) {
                        run_branch();
                    } else {
                        with_ambient_context(priority, effective_cancel.clone(), run_branch);
                    }
                })
        })
        .expect("non-cancellable join dispatch cannot cancel");

        (
            state.out_a.into_inner().expect("left join output"),
            state.out_b.into_inner().expect("right join output"),
        )
    }
}

impl<'s, Init, C> LaneDispatch<'s, Init, C> {
    /// Map cooperative cancellation observed before or during execution into a caller error.
    #[must_use]
    #[inline]
    pub fn on_cancel<F>(self, make_err: F) -> LaneDispatch<'s, Init, MapCancel<F>> {
        LaneDispatch {
            dispatch: self.dispatch.on_cancel(make_err),
            init_lane: self.init_lane,
        }
    }

    /// Fallible deterministic indexed parallel map with reusable per-lane state `S`.
    ///
    /// Automatically bypasses per-lane `Mutex` allocation and job-slot synchronization when
    /// running serially (including `min_len`, `serial_if`, `max_lanes(1)`, or nested scopes).
    pub fn try_map_index<S, R, E, F>(self, n: usize, f: F) -> Result<Vec<R>, E>
    where
        S: Send,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        if n == 0 {
            return Ok(Vec::new());
        }
        let opts = self.dispatch.resolve_opts(n);
        if C::MAPS_CANCEL {
            let cancel_policy = &self.dispatch.cancel_policy;
            self.dispatch.scheduler.par_try_map_lanes_or_serial(
                n,
                opts,
                self.init_lane,
                || {
                    cancel_policy
                        .make_cancel_err()
                        .expect("MAPS_CANCEL implies make_cancel_err returns Some")
                },
                f,
            )
        } else {
            self.dispatch
                .scheduler
                .par_try_map_with_lane_state(n, opts, self.init_lane, f)
        }
    }

    /// Fallible deterministic parallel map over `slice` with reusable per-lane state `S`.
    pub fn try_map<T, S, R, E, F>(self, slice: &[T], f: F) -> Result<Vec<R>, E>
    where
        T: Sync,
        S: Send,
        R: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(&T, &mut S, &mut TaskContext<'_>) -> Result<R, E> + Sync,
    {
        self.try_map_index(slice.len(), |i, state, ctx| f(&slice[i], state, ctx))
    }

    /// Fallible indexed parallel loop with reusable per-lane state `S`.
    pub fn try_for_each_index<S, E, F>(self, n: usize, f: F) -> Result<(), E>
    where
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(usize, &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        if n == 0 {
            return Ok(());
        }

        let effective_cancel = self.dispatch.effective_cancel();
        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
            self.dispatch
                .scheduler
                .core
                .stats
                .cancelled_jobs
                .fetch_add(1, Ordering::Relaxed);
            return Err(self
                .dispatch
                .cancel_policy
                .make_cancel_err()
                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
        }

        let opts = self.dispatch.resolve_opts(n);
        if self.dispatch.scheduler.should_run_lanes_serially(n, &opts) {
            let mut state = (self.init_lane)()?;
            let min_bytes = if is_in_parallel_scope() && opts.scratch_req.size_bytes() == 0 {
                0
            } else {
                self.dispatch.scheduler.core.policy.worker_arena_bytes
            };

            return with_ambient_context(opts.priority, effective_cancel.clone(), || {
                with_driver_arena(min_bytes, opts.scratch_req, |arena| {
                    for i in 0..n {
                        if C::MAPS_CANCEL && effective_cancel.is_cancelled() {
                            self.dispatch
                                .scheduler
                                .core
                                .stats
                                .cancelled_jobs
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(self
                                .dispatch
                                .cancel_policy
                                .make_cancel_err()
                                .expect("MAPS_CANCEL implies make_cancel_err returns Some"));
                        }

                        let mut ctx = TaskContext {
                            stack: MemStack::new(arena),
                            lane_id: 0,
                            is_fast_core: true,
                            cancel: &effective_cancel,
                        };
                        f(i, &mut state, &mut ctx)?;

                        self.dispatch
                            .scheduler
                            .core
                            .stats
                            .fast_tasks
                            .fetch_add(1, Ordering::Relaxed);
                    }

                    Ok(())
                })
            });
        }

        let lane_slots = self.dispatch.scheduler.total_lanes().max(1);
        let states: Vec<Mutex<Option<S>>> = (0..lane_slots).map(|_| Mutex::new(None)).collect();
        let init_lane = &self.init_lane;

        self.dispatch.try_for_each_index(n, |i, ctx| {
            let preferred = ctx.lane_id.min(states.len() - 1);

            let mut guard = match states[preferred].try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let mut acquired = None;
                    for offset in 1..states.len() {
                        let idx = (preferred + offset) % states.len();
                        match states[idx].try_lock() {
                            Ok(g) => {
                                acquired = Some(g);
                                break;
                            }
                            Err(std::sync::TryLockError::Poisoned(p)) => {
                                acquired = Some(p.into_inner());
                                break;
                            }
                            Err(std::sync::TryLockError::WouldBlock) => {}
                        }
                    }

                    acquired.unwrap_or_else(|| {
                        states[preferred]
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                    })
                }
            };

            if guard.is_none() {
                *guard = Some(init_lane()?);
            }

            let state = guard.as_mut().expect("lane state initialized");
            f(i, state, ctx)
        })
    }

    /// Fallible parallel loop over disjoint mutable elements of `slice` with reusable per-lane state `S`.
    pub fn try_for_each_mut<T, S, E, F>(self, slice: &mut [T], f: F) -> Result<(), E>
    where
        T: Send,
        S: Send,
        E: Send,
        C: CancelPolicy<E>,
        Init: Fn() -> Result<S, E> + Sync,
        F: Fn(&mut T, &mut S, &mut TaskContext<'_>) -> Result<(), E> + Sync,
    {
        let len = slice.len();
        if len == 0 {
            return Ok(());
        }

        let base_ptr = SyncMutPtr::new(slice.as_mut_ptr());
        self.try_for_each_index(len, |i, state, ctx| {
            // SAFETY: each index `i` in `0..len` is claimed at most once across all workers,
            // and `try_for_each_index` joins all workers before returning.
            let elem = unsafe { &mut *base_ptr.as_ptr().add(i) };
            f(elem, state, ctx)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::scheduler::tests::test_policy;
    use crate::scheduler::{
        CancelToken, Cancelled, GenerationEpoch, WorkScheduler, is_ambient_cancelled,
        with_lane_cap,
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn dispatch_slice_for_each_mut_and_chunks_mut_cover_every_element() {
        let sched = WorkScheduler::with_policy(test_policy(4, 0));

        let mut data: Vec<usize> = (0..67).collect();
        sched
            .interactive()
            .for_each_mut(&mut data, |x, _| *x = *x * 3 + 1)
            .unwrap();

        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, i * 3 + 1);
        }

        let mut chunked = vec![0usize; 25];
        sched
            .interactive()
            .for_each_chunks_mut(&mut chunked, 6, |chunk_idx, chunk, _| {
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    *slot = chunk_idx * 100 + offset;
                }
            })
            .unwrap();

        for (i, &v) in chunked.iter().enumerate() {
            assert_eq!(v, (i / 6) * 100 + (i % 6));
        }
    }

    #[test]
    fn dispatch_try_for_each_mut_returns_canonical_lowest_index_error() {
        let sched = WorkScheduler::with_policy(test_policy(4, 0));
        let mut items: Vec<usize> = (0..32).collect();

        let err = sched
            .interactive()
            .grain(1)
            .try_for_each_mut(&mut items, |x, _| {
                if *x == 17 {
                    return Err(*x);
                }
                if *x == 5 {
                    thread::sleep(Duration::from_millis(5));
                    return Err(*x);
                }
                *x += 100;
                Ok(())
            })
            .unwrap_err();

        assert_eq!(
            err, 5,
            "try_for_each_mut must return canonical lowest-index error"
        );
    }

    #[test]
    fn dispatch_min_len_serial_if_and_on_cancel_with_lane_state() {
        let sched = WorkScheduler::with_policy(test_policy(4, 0));
        let init_calls = AtomicUsize::new(0);
        let inputs: Vec<usize> = (0..8).collect();

        let out = sched
            .batch(100)
            .fast_only()
            .min_len(16)
            .with_lane_state(|| -> Result<usize, &'static str> {
                init_calls.fetch_add(1, Ordering::Relaxed);
                Ok(10)
            })
            .try_map(&inputs, |&x, bias, _| Ok(x + *bias))
            .unwrap();

        assert_eq!(init_calls.load(Ordering::Relaxed), 1);
        assert_eq!(out, (10..18).collect::<Vec<_>>());

        let epoch = GenerationEpoch::new();
        let tok = epoch.token_for(0);
        epoch.advance();

        let init_after_cancel = AtomicUsize::new(0);
        let err: Result<Vec<usize>, &'static str> = sched
            .interactive()
            .cancel(tok)
            .on_cancel(|| "cancelled")
            .with_lane_state(|| {
                init_after_cancel.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .try_map(&inputs, |&x, _, _| Ok(x));

        assert_eq!(err, Err("cancelled"));
        assert_eq!(
            init_after_cancel.load(Ordering::Relaxed),
            0,
            "pre-cancelled LaneDispatch must not invoke init_lane"
        );
    }

    #[test]
    fn dispatch_reduce_ordered_is_bit_identical_across_lane_counts() {
        let sched = WorkScheduler::with_policy(test_policy(6, 2));
        let values: Vec<f64> = (0..2_000)
            .map(|i| {
                let x = (i as f64 + 1.0) * 1.137_913;
                (x.sin() * 1e-3) + (x.cos() * 1e2) - (x * 0.017).tan().clamp(-50.0, 50.0)
            })
            .collect();

        let run_with_lanes = |lanes: usize| -> u64 {
            with_lane_cap(lanes, || {
                sched
                    .batch(500)
                    .reduce_ordered(
                        &values,
                        37,
                        || -0.0_f64,
                        |acc, &v, _| acc + v * 1.000_000_1 - v * 0.999_999_9,
                        |a, b| a + b,
                    )
                    .unwrap()
                    .to_bits()
            })
        };

        let bits_1 = run_with_lanes(1);
        let bits_2 = run_with_lanes(2);
        let bits_6 = run_with_lanes(6);
        let bits_8 = run_with_lanes(8);

        assert_eq!(bits_1, bits_2);
        assert_eq!(bits_1, bits_6);
        assert_eq!(bits_1, bits_8);

        let flag = Arc::new(AtomicBool::new(true));
        let cancelled = sched
            .interactive()
            .cancel(CancelToken::flag(flag))
            .reduce_ordered(
                &values,
                37,
                || 0.0_f64,
                |acc, &v, _| acc + v,
                |a, b| a + b,
            );
        assert_eq!(cancelled, Err(Cancelled));
    }

    #[test]
    fn dispatch_join_and_try_join_run_in_parallel_and_preserve_errors_and_panics() {
        let sched = WorkScheduler::with_policy(test_policy(4, 0));
        let flag = Arc::new(AtomicBool::new(false));
        let tok = CancelToken::flag(Arc::clone(&flag));

        let (a, b) = sched
            .interactive()
            .cancel(tok.clone())
            .join(
                || (1..=100).sum::<usize>(),
                || (!is_ambient_cancelled(), 42usize),
            );
        assert_eq!(a, 5050);
        assert_eq!(b, (true, 42));

        let both_err: Result<(usize, usize), &'static str> = sched.interactive().try_join(
            || {
                thread::sleep(Duration::from_millis(5));
                Err("left-err")
            },
            || Err("right-err"),
        );
        assert_eq!(
            both_err,
            Err("left-err"),
            "try_join must prefer left's error when both branches fail"
        );

        flag.store(true, Ordering::Release);
        let cancelled: Result<(usize, usize), &'static str> = sched
            .interactive()
            .cancel(tok)
            .on_cancel(|| "join-cancelled")
            .try_join(|| Ok(1), || Ok(2));
        assert_eq!(cancelled, Err("join-cancelled"));

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            sched
                .interactive()
                .join(|| panic!("deliberate join panic"), || 99usize)
        }));
        assert!(panicked.is_err());

        // Scheduler remains healthy after a join panic.
        assert_eq!(sched.interactive().join(|| 7, || 8), (7, 8));
    }
}
