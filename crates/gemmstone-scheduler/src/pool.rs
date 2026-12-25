//! Persistent worker pool ([`ThreadPool`]) implementing [`gemmstone_core::ParallelBackend`] with
//! precomputed `O(1)` sub-partition views ([`PoolPartition`]) and 128-byte-aligned `MemStack` slicing.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::partition::{boundary, lane_storage};
use gemmstone_core::{Executor, MemStack, ParallelBackend};
use std::any::Any;
use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

// A stack of scopes allows callbacks to nest different pools, without heap
// allocation or mistaking another caller's worker lease for a local scope.
struct PoolScope {
    workers_base: *const Worker,
    parent: *const PoolScope,
}

thread_local! {
    static ACTIVE_POOL: Cell<*const PoolScope> = const { Cell::new(std::ptr::null()) };
}

impl PoolScope {
    fn run<R>(workers_base: *const Worker, f: impl FnOnce() -> R) -> R {
        let scope = Self {
            workers_base,
            parent: ACTIVE_POOL.get(),
        };
        struct Restore(*const PoolScope);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_POOL.set(self.0);
            }
        }
        let _restore = Restore(scope.parent);
        ACTIVE_POOL.set(&scope);
        f()
    }

    fn contains(workers_base: *const Worker) -> bool {
        let mut current = ACTIVE_POOL.get();
        while !current.is_null() {
            // SAFETY: this TLS list only links immutable locals in enclosing
            // calls to run(). Restore unlinks each before it goes out of scope,
            // including during unwinding. The worker pointers identify live
            // nonempty boxed slices and are never dereferenced here.
            let scope = unsafe { &*current };
            if scope.workers_base == workers_base {
                return true;
            }
            current = scope.parent;
        }
        false
    }
}

#[inline]
const fn partition_table_len(bg: usize) -> usize {
    bg * (bg + 1) / 2
}

#[inline]
const fn partition_table_index(bg: usize, start: usize, len: usize) -> usize {
    (start * bg - (start * start.saturating_sub(1)) / 2) + (len - 1)
}

enum WorkerSlot {
    Starting,
    Idle,
    Running {
        func: unsafe fn(*mut ()),
        arg: *mut (),
    },
    Done(Result<(), Box<dyn Any + Send>>),
    Shutdown,
}

// SAFETY: `Running` carries a single-use scoped task pointer whose data is `Send`
// and remains alive until the caller completes `Worker::wait()`.
unsafe impl Send for WorkerSlot {}

struct WorkerInner {
    state: Mutex<WorkerSlot>,
    wake_worker: Condvar,
    wake_caller: Condvar,
}

struct Worker {
    inner: Arc<WorkerInner>,
    leased: AtomicBool,
    handle: Option<JoinHandle<()>>,
}

struct WorkerLease<'w> {
    worker: &'w Worker,
    waited: bool,
}

impl WorkerLease<'_> {
    fn wait(mut self) -> Result<(), Box<dyn Any + Send>> {
        self.waited = true;
        let res = self.worker.wait_unlocked_lease();
        self.worker.leased.store(false, Ordering::Release);
        res
    }
}

impl Drop for WorkerLease<'_> {
    fn drop(&mut self) {
        if !self.waited {
            let _ = self.worker.wait_unlocked_lease();
            self.worker.leased.store(false, Ordering::Release);
        }
    }
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Worker")
    }
}

impl Worker {
    fn spawn() -> Self {
        let inner = Arc::new(WorkerInner {
            state: Mutex::new(WorkerSlot::Starting),
            wake_worker: Condvar::new(),
            wake_caller: Condvar::new(),
        });
        let worker_inner = Arc::clone(&inner);
        let handle = thread::spawn(move || {
            crate::topology::set_current_thread_qos(crate::topology::ThreadQos::UserInitiated);
            let mut guard = worker_inner.state.lock().expect("worker mutex poisoned");
            if matches!(*guard, WorkerSlot::Starting) {
                *guard = WorkerSlot::Idle;
                worker_inner.wake_caller.notify_one();
            }
            loop {
                match std::mem::replace(&mut *guard, WorkerSlot::Idle) {
                    WorkerSlot::Starting | WorkerSlot::Idle => {
                        guard = worker_inner
                            .wake_worker
                            .wait(guard)
                            .expect("worker mutex poisoned");
                    }
                    WorkerSlot::Running { func, arg } => {
                        drop(guard);
                        // SAFETY: caller guarantees `func(arg)` is valid until `Done` is observed.
                        let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { func(arg) }));
                        guard = worker_inner.state.lock().expect("worker mutex poisoned");
                        *guard = WorkerSlot::Done(outcome);
                        worker_inner.wake_caller.notify_one();
                    }
                    WorkerSlot::Done(res) => {
                        *guard = WorkerSlot::Done(res);
                        guard = worker_inner
                            .wake_worker
                            .wait(guard)
                            .expect("worker mutex poisoned");
                    }
                    WorkerSlot::Shutdown => {
                        *guard = WorkerSlot::Shutdown;
                        break;
                    }
                }
            }
        });
        // Wait until the worker has completed OS/TLS initialization and entered its idle loop.
        {
            let mut guard = inner.state.lock().expect("worker mutex poisoned");
            while matches!(*guard, WorkerSlot::Starting) {
                guard = inner
                    .wake_caller
                    .wait(guard)
                    .expect("worker mutex poisoned");
            }
        }
        Self {
            inner,
            leased: AtomicBool::new(false),
            handle: Some(handle),
        }
    }

    /// Try to acquire exclusive temporary ownership of this worker and dispatch a scoped job.
    ///
    /// Returns `None` if another caller concurrently holds this worker (e.g. shared `&ThreadPool`
    /// accessed from multiple threads or nested reuse of an outer `Executor`), allowing callers
    /// to fall back safely to serial execution without aliasing `WorkerSlot` or deadlocking.
    ///
    /// # Safety
    /// - `func(arg)` must be sound to run on another thread, and `arg` must stay valid
    ///   until the returned [`WorkerLease`] completes `wait()` (or drops).
    unsafe fn try_dispatch(
        &self,
        func: unsafe fn(*mut ()),
        arg: *mut (),
    ) -> Option<WorkerLease<'_>> {
        if self
            .leased
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }
        let mut guard = self.inner.state.lock().expect("worker mutex poisoned");
        debug_assert!(matches!(*guard, WorkerSlot::Idle));
        *guard = WorkerSlot::Running { func, arg };
        self.inner.wake_worker.notify_one();
        drop(guard);
        Some(WorkerLease {
            worker: self,
            waited: false,
        })
    }

    fn wait_unlocked_lease(&self) -> Result<(), Box<dyn Any + Send>> {
        let mut guard = self.inner.state.lock().expect("worker mutex poisoned");
        loop {
            match std::mem::replace(&mut *guard, WorkerSlot::Idle) {
                WorkerSlot::Done(res) => return res,
                other => {
                    *guard = other;
                    guard = self
                        .inner
                        .wake_caller
                        .wait(guard)
                        .expect("worker mutex poisoned");
                }
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.state.lock() {
            *guard = WorkerSlot::Shutdown;
            self.inner.wake_worker.notify_one();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Persistent worker pool implementing [`ParallelBackend`].
pub struct ThreadPool {
    // Raw heap allocations avoid `Box<[T]>` `Unique` retagging that would invalidate
    // `PoolPartition`'s `table_base` / `workers_base` pointers when `ThreadPool` moves.
    // `Drop` frees `partitions` before `workers` so precomputed views drop before workers shut down.
    partitions: NonNull<[PoolPartition]>,
    workers: NonNull<[Worker]>,
}

// SAFETY: `ThreadPool` exclusively owns both heap slices; `Worker` and `PoolPartition` are `Send + Sync`.
unsafe impl Send for ThreadPool {}
unsafe impl Sync for ThreadPool {}

impl std::fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadPool")
            .field("partitions", &self.partitions_slice())
            .field("workers", &self.workers_slice())
            .finish()
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        // SAFETY: `partitions` and `workers` were created via `Box::into_raw` and are exclusively
        // owned by `self`. Drop `partitions` before `workers` so no views outlive workers.
        unsafe {
            drop(Box::from_raw(self.partitions.as_ptr()));
            drop(Box::from_raw(self.workers.as_ptr()));
        }
    }
}

impl ThreadPool {
    #[inline]
    fn partitions_slice(&self) -> &[PoolPartition] {
        // SAFETY: `self.partitions` is a valid heap slice for the lifetime of `&self`.
        unsafe { self.partitions.as_ref() }
    }

    #[inline]
    fn workers_slice(&self) -> &[Worker] {
        // SAFETY: `self.workers` is a valid heap slice for the lifetime of `&self`.
        unsafe { self.workers.as_ref() }
    }

    #[inline]
    fn workers_base_ptr(&self) -> *const Worker {
        self.workers.as_ptr().cast::<Worker>()
    }

    /// Spawn a thread pool with `lanes` total execution lanes (the calling thread plus
    /// `lanes.saturating_sub(1)` persistent background worker threads).
    ///
    /// Construction stores a view of every contiguous worker range. This
    /// costs quadratic space in the lane count and allows nested partitions
    /// to borrow their worker ranges without allocating during a solve.
    pub fn new(lanes: usize) -> Self {
        let _ = crate::sme2::Sme2Governor::global();
        let bg = lanes.saturating_sub(1);
        let workers_raw: *mut [Worker] = Box::into_raw(
            (0..bg)
                .map(|_| Worker::spawn())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let workers_base: *const Worker = workers_raw.cast::<Worker>();

        // Every contiguous worker range has a stable, borrowable view.
        // This keeps nested fission allocation-free for large pools as well.
        let mut views = Vec::with_capacity(partition_table_len(bg));
        for start in 0..bg {
            for len in 1..=(bg - start) {
                views.push(PoolPartition {
                    workers_base,
                    table_base: std::ptr::null(),
                    total_bg: bg,
                    start,
                    len,
                });
            }
        }
        let parts_raw: *mut [PoolPartition] = Box::into_raw(views.into_boxed_slice());
        let parts_len = parts_raw.len();
        let table_base: *mut PoolPartition = parts_raw.cast::<PoolPartition>();
        for i in 0..parts_len {
            // SAFETY: `i < parts_len`, we exclusively own `parts_raw`, and writing through a
            // raw pointer derived from `parts_raw` preserves `table_base`'s provenance without
            // creating an intermediate `&mut [PoolPartition]`.
            unsafe {
                let entry = table_base.add(i);
                std::ptr::addr_of_mut!((*entry).table_base).write(table_base.cast_const());
            }
        }

        // SAFETY: `Box::into_raw` never returns null.
        Self {
            partitions: unsafe { NonNull::new_unchecked(parts_raw) },
            workers: unsafe { NonNull::new_unchecked(workers_raw) },
        }
    }

    /// Spawn a thread pool sized to the machine's performance cores (P-cores on Apple Silicon,
    /// avoiding E-core stragglers; falls back to `available_parallelism` on other platforms).
    pub fn performance_default() -> Self {
        Self::new(recommended_performance_lanes())
    }

    /// Total execution lanes available (`>= 1`).
    #[inline]
    pub fn lanes(&self) -> usize {
        1 + self.workers.len()
    }

    #[inline]
    fn root_partition(&self) -> Option<&PoolPartition> {
        let bg = self.workers.len();
        (bg > 0).then(|| &self.partitions_slice()[partition_table_index(bg, 0, bg)])
    }

    /// Borrow an [`Executor`] spanning all lanes of this pool.
    #[inline]
    pub fn executor(&self) -> Executor<'_> {
        match self.root_partition() {
            None => Executor::Seq,
            Some(part) => Executor::Backend(part),
        }
    }
}

impl ParallelBackend for ThreadPool {
    #[inline]
    fn lanes(&self) -> usize {
        1 + self.workers.len()
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        PoolScope::contains(self.workers_base_ptr())
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        self.root_partition()?.fission_part(part_index, total_parts)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        match self.root_partition() {
            None => {
                for i in 0..n {
                    f(i, Executor::Seq, stack);
                }
            }
            Some(part) => part.fission_for_each(n, stack, f),
        }
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        match self.root_partition() {
            None => {
                left(Executor::Seq, stack);
                right(Executor::Seq, stack);
            }
            Some(part) => part.join_raw(stack, left, right),
        }
    }
}

/// Query the recommended performance-core lane count for the host machine.
///
/// Queries all `0..hw.nperflevels` performance tiers via [`crate::HardwareTopology`] so
/// 3-tier Apple Silicon (e.g. `Super + Performance + Efficiency`) returns `super_cores + performance_cores`
/// rather than only `perflevel0`.
pub fn recommended_performance_lanes() -> usize {
    crate::topology::HardwareTopology::detect().fast_cores
}

/// Precomputed disjoint worker-slice partition owned by a [`ThreadPool`] and implementing [`ParallelBackend`].
pub struct PoolPartition {
    workers_base: *const Worker,
    table_base: *const PoolPartition,
    total_bg: usize,
    start: usize,
    len: usize,
}

// SAFETY: `PoolPartition` references immutable `Worker` and `PoolPartition` slices owned by a
// live `ThreadPool`, and is only exposed as `&'a PoolPartition` bounded by `&'a ThreadPool`.
unsafe impl Send for PoolPartition {}
unsafe impl Sync for PoolPartition {}

impl std::fmt::Debug for PoolPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolPartition")
            .field("start", &self.start)
            .field("lanes", &self.lanes())
            .finish()
    }
}

impl PoolPartition {
    /// Total execution lanes in this partition (calling thread + dedicated workers).
    #[inline]
    pub fn lanes(&self) -> usize {
        1 + self.len
    }

    #[inline]
    fn workers(&self) -> &[Worker] {
        // SAFETY: `workers_base` points to `ThreadPool.workers` of length `total_bg`, and
        // `start + len <= total_bg` holds for every constructed `PoolPartition`.
        unsafe { std::slice::from_raw_parts(self.workers_base.add(self.start), self.len) }
    }

    #[inline]
    fn sub_range(&self, rel_start: usize, sub_len: usize) -> Option<&PoolPartition> {
        if sub_len == 0 || rel_start.saturating_add(sub_len) > self.len || self.table_base.is_null()
        {
            return None;
        }
        let idx = partition_table_index(self.total_bg, self.start + rel_start, sub_len);
        // SAFETY: `table_base` points to `ThreadPool.partitions` of length
        // `partition_table_len(total_bg)`, and `idx` is strictly within bounds.
        Some(unsafe { &*self.table_base.add(idx) })
    }
}

impl ParallelBackend for PoolPartition {
    #[inline]
    fn lanes(&self) -> usize {
        1 + self.len
    }

    #[inline]
    fn is_in_parallel_scope(&self) -> bool {
        PoolScope::contains(self.workers_base)
    }

    #[inline]
    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }
        // Lane lo drives this child. Its background workers are the
        // remaining lanes (lo + 1)..hi, beginning at worker index lo.
        let lo = boundary(part_index, self.lanes(), total_parts);
        let hi = boundary(part_index + 1, self.lanes(), total_parts);
        self.sub_range(lo, (hi - lo).saturating_sub(1))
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
        if n == 1 {
            f(0, Executor::Backend(self), stack);
            return;
        }
        let (buf, stride) = lane_storage(stack, self.lanes());
        let scoped = |i, exec: Executor<'_>, stack: &mut MemStack| {
            PoolScope::run(self.workers_base, || f(i, exec, stack));
        };
        if n >= self.lanes() {
            let next = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            run_for_each_dynamic(self.workers(), &next, &aborted, n, buf, stride, &scoped);
        } else {
            run_for_each_recursive(self, n, 0..n, buf, stride, &scoped);
        }
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        let left_lanes = self.lanes() / 2;
        let right_driver = &self.workers()[left_lanes - 1];
        let left_exec = self
            .sub_range(0, left_lanes - 1)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let right_exec = self
            .sub_range(left_lanes, self.len - left_lanes)
            .map_or(Executor::Seq, |p| Executor::Backend(p));
        let (buf, stride) = lane_storage(stack, self.lanes());
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);
        run_join_pair_raw(
            right_driver,
            left_exec,
            right_exec,
            left_buf,
            right_buf,
            &mut |e, s| PoolScope::run(self.workers_base, || left(e, s)),
            &mut |e, s| PoolScope::run(self.workers_base, || right(e, s)),
        );
    }
}

fn run_for_each_dynamic(
    workers: &[Worker],
    next: &AtomicUsize,
    aborted: &AtomicBool,
    n: usize,
    buf: &mut [MaybeUninit<u8>],
    unit_bytes: usize,
    f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
) {
    if workers.is_empty() {
        let sub_stack = MemStack::new(buf);
        loop {
            if aborted.load(Ordering::Acquire) {
                break;
            }
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i, Executor::Seq, sub_stack);
        }
        return;
    }

    let lanes = 1 + workers.len();
    let left_lanes = lanes / 2;
    let left_workers = &workers[..left_lanes - 1];
    let right_driver = &workers[left_lanes - 1];
    let right_workers = &workers[left_lanes..];

    let (left_buf, right_buf) = buf.split_at_mut(left_lanes * unit_bytes);

    struct DynamicRightTask<'w, 's, 'a, 'f> {
        workers: &'w [Worker],
        next: &'a AtomicUsize,
        aborted: &'a AtomicBool,
        n: usize,
        buf: &'s mut [MaybeUninit<u8>],
        unit_bytes: usize,
        f: &'f (dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    }

    unsafe fn run_right(arg: *mut ()) {
        // SAFETY: `arg` points to `UnsafeCell<Option<DynamicRightTask>>` loaned until `lease.wait()`.
        let task = unsafe {
            (*arg.cast::<Option<DynamicRightTask<'_, '_, '_, '_>>>())
                .take()
                .expect("dynamic task already taken")
        };
        run_for_each_dynamic(
            task.workers,
            task.next,
            task.aborted,
            task.n,
            task.buf,
            task.unit_bytes,
            task.f,
        );
    }

    let right_slot = UnsafeCell::new(Some(DynamicRightTask {
        workers: right_workers,
        next,
        aborted,
        n,
        buf: right_buf,
        unit_bytes,
        f,
    }));

    // SAFETY: `right_slot` remains alive on this stack frame until `lease.wait()` completes.
    let lease = unsafe { right_driver.try_dispatch(run_right, right_slot.get().cast()) };

    let Some(lease) = lease else {
        let _ = right_slot.into_inner();
        run_for_each_dynamic(&[], next, aborted, n, left_buf, unit_bytes, f);
        return;
    };

    let left_res = catch_unwind(AssertUnwindSafe(|| {
        run_for_each_dynamic(left_workers, next, aborted, n, left_buf, unit_bytes, f);
    }));
    if left_res.is_err() {
        aborted.store(true, Ordering::Release);
    }

    let right_res = lease.wait();
    if right_res.is_err() {
        aborted.store(true, Ordering::Release);
    }

    if let Err(payload) = left_res {
        resume_unwind(payload);
    }
    if let Err(payload) = right_res {
        resume_unwind(payload);
    }
}

fn run_for_each_recursive(
    root: &PoolPartition,
    parts: usize,
    range: Range<usize>,
    buf: &mut [MaybeUninit<u8>],
    unit_bytes: usize,
    f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
) {
    if range.len() == 1 {
        let i = range.start;
        let exec = root
            .fission_part(i, parts)
            .map_or(Executor::Seq, Executor::Backend);
        f(i, exec, MemStack::new(buf));
        return;
    }

    let mid = range.start + range.len() / 2;
    let left_range = range.start..mid;
    let right_range = mid..range.end;
    let start_lane = boundary(range.start, root.lanes(), parts);
    let mid_lane = boundary(mid, root.lanes(), parts);
    let right_driver = &root.workers()[mid_lane - 1];
    let (left_buf, right_buf) = buf.split_at_mut((mid_lane - start_lane) * unit_bytes);

    struct RightTask<'w, 's, 'f> {
        root: &'w PoolPartition,
        parts: usize,
        range: Range<usize>,
        buf: &'s mut [MaybeUninit<u8>],
        unit_bytes: usize,
        f: &'f (dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    }

    unsafe fn run_right(arg: *mut ()) {
        // SAFETY: `arg` points to the interior of `UnsafeCell<Option<RightTask>>`
        // exclusively loaned to this worker until `right_driver.wait()` returns.
        let task = unsafe {
            (*arg.cast::<Option<RightTask<'_, '_, '_>>>())
                .take()
                .expect("task already taken")
        };
        run_for_each_recursive(
            task.root,
            task.parts,
            task.range,
            task.buf,
            task.unit_bytes,
            task.f,
        );
    }

    let right_slot = UnsafeCell::new(Some(RightTask {
        root,
        parts,
        range: right_range,
        buf: right_buf,
        unit_bytes,
        f,
    }));

    // SAFETY: `right_slot` stays pinned on this stack frame until `lease.wait()` completes
    // (and `WorkerLease::drop` also joins on unwind). If `right_driver` is already leased by
    // a concurrent caller, degrade safely to serial execution without aliasing any worker.
    let lease = unsafe { right_driver.try_dispatch(run_right, right_slot.get().cast()) };

    let Some(lease) = lease else {
        let task = right_slot
            .into_inner()
            .expect("un-dispatched right task must remain present");
        for i in left_range {
            f(i, Executor::Seq, MemStack::new(left_buf));
        }
        for i in task.range {
            f(i, Executor::Seq, MemStack::new(task.buf));
        }
        return;
    };

    let left_res = catch_unwind(AssertUnwindSafe(|| {
        run_for_each_recursive(root, parts, left_range, left_buf, unit_bytes, f);
    }));

    let right_res = lease.wait();

    if let Err(payload) = left_res {
        resume_unwind(payload);
    }
    if let Err(payload) = right_res {
        resume_unwind(payload);
    }
}

fn run_join_pair_raw<'w, 's, 'f>(
    right_driver: &'w Worker,
    left_exec: Executor<'w>,
    right_exec: Executor<'w>,
    left_buf: &'s mut [MaybeUninit<u8>],
    right_buf: &'s mut [MaybeUninit<u8>],
    left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    right: &'f mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
) {
    struct JoinInput<'w, 's, 'f> {
        exec: Executor<'w>,
        buf: &'s mut [MaybeUninit<u8>],
        right: &'f mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    }

    unsafe fn run_right(arg: *mut ()) {
        // SAFETY: `arg` points to the interior of `UnsafeCell<Option<JoinInput>>` exclusively loaned
        // to this worker until `lease.wait()` returns.
        let input = unsafe {
            (*arg.cast::<Option<JoinInput<'_, '_, '_>>>())
                .take()
                .expect("join input already taken")
        };
        let stack = MemStack::new(input.buf);
        (input.right)(input.exec, stack);
    }

    let right_cell = UnsafeCell::new(Some(JoinInput {
        exec: right_exec,
        buf: right_buf,
        right,
    }));

    // SAFETY: `right_cell` stays alive on this stack frame until `lease.wait()` completes.
    // On concurrent contention for `right_driver`, fall back safely to serial execution.
    let lease = unsafe { right_driver.try_dispatch(run_right, right_cell.get().cast()) };

    let Some(lease) = lease else {
        let input = right_cell
            .into_inner()
            .expect("un-dispatched join input must remain present");
        left(Executor::Seq, MemStack::new(left_buf));
        (input.right)(Executor::Seq, MemStack::new(input.buf));
        return;
    };

    let left_res = catch_unwind(AssertUnwindSafe(|| {
        left(left_exec, MemStack::new(left_buf))
    }));
    let right_res = lease.wait();

    if let Err(payload) = left_res {
        resume_unwind(payload);
    }
    if let Err(payload) = right_res {
        resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CancelToken, JobPriority, WorkScheduler, is_ambient_cancelled, with_ambient_context,
    };
    use gemmstone_core::{LANE_ALIGN, MemBuffer, StackReq};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn pool_fission_slices_128_byte_aligned_disjoint_substacks() {
        let pool = ThreadPool::new(4);
        let exec = Executor::from_backend(&pool);
        assert_eq!(exec.lanes(), 4);

        let parts: Vec<_> = pool.executor().fission(3).collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts.iter().map(|e| e.lanes()).sum::<usize>(), exec.lanes());

        let per_lane = StackReq::new_aligned::<f64>(64, LANE_ALIGN);
        let total_req = exec.fission_scratch_req(per_lane);
        let mut buf = MemBuffer::new(total_req);
        let stack = MemStack::new(&mut buf);

        let sum = AtomicUsize::new(0);
        exec.fission_for_each(16, stack, |i, _sub_exec, sub_stack| {
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            assert!(sub_stack.can_hold(per_lane));
            let (arr, _) = sub_stack.make_aligned_uninit::<f64>(64, LANE_ALIGN);
            assert_eq!(arr.as_ptr() as usize % LANE_ALIGN, 0);
            for slot in arr.iter_mut() {
                slot.write(i as f64);
            }
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (1..=16).sum());
    }

    #[test]
    fn nested_fission_and_join_work_without_deadlock_or_oversubscription() {
        let pool = ThreadPool::new(4);
        let exec = pool.executor();

        let leaf_req = StackReq::new_aligned::<u64>(32, LANE_ALIGN);
        let inner_req = exec.fission_scratch_req(leaf_req);
        let outer_req = exec.fission_scratch_req(inner_req);
        let mut buf = MemBuffer::new(outer_req);
        let stack = MemStack::new(&mut buf);

        let total = AtomicUsize::new(0);
        exec.fission_for_each(2, stack, |outer, sub_exec, sub_stack| {
            assert_eq!(sub_exec.lanes(), 2);
            assert_eq!(sub_stack.as_ptr() as usize % LANE_ALIGN, 0);
            sub_exec.fission_for_each(4, sub_stack, |inner, leaf_exec, leaf_stack| {
                assert_eq!(leaf_exec.lanes(), 1);
                assert_eq!(leaf_stack.as_ptr() as usize % LANE_ALIGN, 0);
                let (vals, _) = leaf_stack.make_aligned_uninit::<u64>(32, LANE_ALIGN);
                vals[0].write((outer * 10 + inner) as u64);
                total.fetch_add(outer * 10 + inner + 1, Ordering::Relaxed);
            });
        });
        let expected: usize = (0..2)
            .flat_map(|o| (0..4).map(move |i| o * 10 + i + 1))
            .sum();
        assert_eq!(total.load(Ordering::Relaxed), expected);

        let (a, b) = exec.join(
            stack,
            |e, s| {
                assert_eq!(e.lanes(), 2);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                40usize
            },
            |e, s| {
                assert_eq!(e.lanes(), 2);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                2usize
            },
        );
        assert_eq!(a + b, 42);
    }

    #[test]
    fn worker_panic_propagates_cleanly_without_dangling_stack() {
        let pool = ThreadPool::new(2);
        let exec = pool.executor();
        let mut buf = MemBuffer::new(exec.fission_scratch_req(StackReq::new::<u8>(128)));
        let stack = MemStack::new(&mut buf);

        let res = catch_unwind(AssertUnwindSafe(|| {
            exec.fission_for_each(2, stack, |i, _, _| {
                if i == 1 {
                    panic!("deliberate worker panic");
                }
            });
        }));
        assert!(res.is_err());

        let ok = AtomicUsize::new(0);
        exec.fission_for_each(4, stack, |_, _, _| {
            ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ok.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn concurrent_shared_pool_and_outer_executor_reuse_never_corrupt_or_deadlock() {
        let pool = Arc::new(ThreadPool::new(4));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let p = Arc::clone(&pool);
            handles.push(thread::spawn(move || {
                let exec = p.executor();
                let req = exec.fission_scratch_req(StackReq::new::<u64>(16));
                let mut buf = MemBuffer::new(req);
                for round in 0..25usize {
                    let sum = AtomicUsize::new(0);
                    let stack = MemStack::new(&mut buf);
                    exec.fission_for_each(8, stack, |i, _, _| {
                        sum.fetch_add(i + 1 + tid + round, Ordering::Relaxed);
                    });
                    let expected: usize = (0..8).map(|i| i + 1 + tid + round).sum();
                    assert_eq!(sum.load(Ordering::Relaxed), expected);
                }
            }));
        }
        for h in handles {
            h.join().expect("concurrent pool caller must not panic");
        }

        let exec = pool.executor();
        let inner_req = exec.fission_scratch_req(StackReq::new::<u64>(8));
        let outer_req = exec.fission_scratch_req(inner_req);
        let mut buf = MemBuffer::new(outer_req);
        let (a, b) = exec.join(
            MemStack::new(&mut buf),
            |_, s| {
                let (x, y) = exec.join(s, |_, _| 10usize, |_, _| 20usize);
                x + y
            },
            |_, s| {
                let (x, y) = exec.join(s, |_, _| 30usize, |_, _| 40usize);
                x + y
            },
        );
        assert_eq!(a + b, 100);
    }

    #[test]
    fn executor_scheduler_suppresses_ambient_cancellation_in_fission_and_join() {
        let mut policy = crate::policy::SchedulerPolicy::default_for_host().clone();
        policy.fast_lanes = 4;
        policy.efficiency_lanes = 0;
        let scheduler = WorkScheduler::with_policy(policy);
        let flag = Arc::new(AtomicBool::new(true));
        let token = CancelToken::flag(flag);

        with_ambient_context(JobPriority::Interactive, token, || {
            assert!(is_ambient_cancelled());
            let exec = scheduler.fast_executor();
            assert_eq!(exec.lanes(), 4);
            let mut buf = MemBuffer::new(
                exec.fission_scratch_req(StackReq::new_aligned::<u64>(16, LANE_ALIGN)),
            );

            let ran = AtomicUsize::new(0);
            exec.fission_for_each(16, MemStack::new(&mut buf), |i, sub, s| {
                assert_eq!(sub.lanes(), 1);
                assert_eq!(s.as_ptr() as usize % LANE_ALIGN, 0);
                let (slot, _) = s.make_aligned_uninit::<u64>(16, LANE_ALIGN);
                slot[0].write(i as u64);
                ran.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(ran.load(Ordering::Relaxed), 16);

            let (ra, rb) = exec.join(
                MemStack::new(&mut buf),
                |le, ls| {
                    assert_eq!(le.lanes(), 2);
                    assert_eq!(ls.as_ptr() as usize % LANE_ALIGN, 0);
                    le.join(ls, |_, _| 11usize, |_, _| 13usize)
                },
                |re, rs| {
                    assert_eq!(re.lanes(), 2);
                    assert_eq!(rs.as_ptr() as usize % LANE_ALIGN, 0);
                    re.join(rs, |_, _| 17usize, |_, _| 19usize)
                },
            );
            assert_eq!(ra.0 + ra.1 + rb.0 + rb.1, 60);
        });
    }

    #[test]
    fn executor_scheduler_recursive_join_splits_lanes_across_1_to_16_without_deadlock() {
        fn recursive_sum(
            exec: Executor<'_>,
            stack: &mut MemStack,
            lo: usize,
            hi: usize,
            leaf_count: &AtomicUsize,
        ) -> usize {
            assert_eq!(stack.as_ptr() as usize % LANE_ALIGN, 0);
            if exec.lanes() <= 1 || hi - lo <= 1 {
                if stack.len_bytes() >= LANE_ALIGN {
                    let (scratch, _) = stack.make_aligned_uninit::<u64>(8, LANE_ALIGN);
                    scratch[0].write(lo as u64);
                }
                leaf_count.fetch_add(1, Ordering::Relaxed);
                return (lo..hi).map(|x| x + 1).sum();
            }
            let mid = lo + (hi - lo) / 2;
            let (l, r) = exec.join(
                stack,
                |le, ls| recursive_sum(le, ls, lo, mid, leaf_count),
                |re, rs| recursive_sum(re, rs, mid, hi, leaf_count),
            );
            l + r
        }

        let per_lane = StackReq::new_aligned::<u64>(8, LANE_ALIGN);
        for lanes in 1..=16usize {
            let mut policy = crate::policy::SchedulerPolicy::default_for_host().clone();
            policy.fast_lanes = lanes;
            policy.efficiency_lanes = 0;
            let scheduler = WorkScheduler::with_policy(policy);
            let exec = scheduler.fast_executor();
            assert_eq!(exec.lanes(), lanes);

            let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
            let leaves = AtomicUsize::new(0);
            let got = recursive_sum(exec, MemStack::new(&mut buf), 0, 64, &leaves);
            let expected: usize = (1..=64).sum();
            assert_eq!(got, expected, "mismatch for lanes={lanes}");
            assert_eq!(
                leaves.load(Ordering::Relaxed),
                lanes,
                "expected binary join tree to split down to exactly {lanes} leaves"
            );
        }
    }
}
