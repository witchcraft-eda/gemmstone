//! Wave-free critical-path DAG scheduler and safe disjoint tile lock table (`#![forbid(unsafe_code)]`).

use crate::error::SolveError;
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
use core::cell::RefCell;
#[cfg(feature = "std")]
use core::sync::atomic::{AtomicU32, Ordering};
use gemmstone_core::{Executor, MemBuffer, MemStack, ShapeError, StackReq};
use gemmstone_matrix::TileMat;
#[cfg(feature = "std")]
use std::sync::{Condvar, Mutex, RwLock};

/// Stack capacity for zero-allocation disjoint region lock tables (covers up to `32 × 32` tiles,
/// e.g. `n = 4096` with `nb = 128` or `n = 2048` with `nb = 64`).
const STACK_LOCK_CAP: usize = 1024;

#[cfg(feature = "std")]
type RegionLock<'a, T> = RwLock<&'a mut [T]>;

#[cfg(not(feature = "std"))]
type RegionLock<'a, T> = RefCell<&'a mut [T]>;

#[allow(clippy::large_enum_variant)]
enum LockStorage<'a, T> {
    Inline {
        slots: [Option<RegionLock<'a, T>>; STACK_LOCK_CAP],
        len: usize,
    },
    Heap(Vec<RegionLock<'a, T>>),
}

/// Safe, zero-`unsafe` concurrent borrow table over disjoint mutable slices (Morton tiles or
/// workspace buffers). Uses stack-inline storage for up to [`STACK_LOCK_CAP`] regions so warm
/// loops perform **zero heap allocations**.
pub(crate) struct LockedRegions<'a, T> {
    storage: LockStorage<'a, T>,
}

impl<'a, T> LockedRegions<'a, T> {
    /// Partition a Morton [`TileMat<T>`] into `mt * nt` disjoint lockable regions indexed by
    /// `tr * nt + tc`.
    pub(crate) fn from_tile_mat(mat: &'a mut TileMat<T>) -> Result<Self, SolveError> {
        let ntiles = mat.num_tiles();

        if ntiles <= STACK_LOCK_CAP {
            let mut raw: [Option<&'a mut [T]>; STACK_LOCK_CAP] = core::array::from_fn(|_| None);
            mat.split_tiles_mut_into(&mut raw[..ntiles])?;

            let slots: [Option<RegionLock<'a, T>>; STACK_LOCK_CAP] = core::array::from_fn(|i| {
                if i < ntiles {
                    raw[i].take().map(new_lock)
                } else {
                    None
                }
            });

            return Ok(Self {
                storage: LockStorage::Inline { slots, len: ntiles },
            });
        }

        let mut raw: Vec<Option<&'a mut [T]>> = Vec::new();
        raw.try_reserve_exact(ntiles)
            .map_err(|_| ShapeError::AllocationFailed { elements: ntiles })?;
        raw.resize_with(ntiles, || None);
        mat.split_tiles_mut_into(&mut raw)?;

        let mut heap: Vec<RegionLock<'a, T>> = Vec::new();
        heap.try_reserve_exact(ntiles)
            .map_err(|_| ShapeError::AllocationFailed { elements: ntiles })?;

        for opt in raw {
            let slice = opt.ok_or(SolveError::InvalidFactorization)?;
            heap.push(new_lock(slice));
        }

        Ok(Self {
            storage: LockStorage::Heap(heap),
        })
    }

    /// Partition a flat slice `buf` according to monotonic `offsets` (`len == count + 1`) into
    /// `count` disjoint lockable regions.
    pub(crate) fn from_offsets(buf: &'a mut [T], offsets: &[usize]) -> Result<Self, SolveError> {
        let count = offsets.len().saturating_sub(1);

        if count == 0 {
            return Ok(Self {
                storage: LockStorage::Inline {
                    slots: core::array::from_fn(|_| None),
                    len: 0,
                },
            });
        }

        if count <= STACK_LOCK_CAP {
            let mut rest = buf;
            let mut slots: [Option<RegionLock<'a, T>>; STACK_LOCK_CAP] =
                core::array::from_fn(|_| None);

            for i in 0..count {
                let len = offsets[i + 1].saturating_sub(offsets[i]);

                if len > rest.len() {
                    return Err(SolveError::InvalidFactorization);
                }

                let (head, tail) = rest.split_at_mut(len);
                slots[i] = Some(new_lock(head));
                rest = tail;
            }

            return Ok(Self {
                storage: LockStorage::Inline { slots, len: count },
            });
        }

        let mut heap: Vec<RegionLock<'a, T>> = Vec::new();
        heap.try_reserve_exact(count)
            .map_err(|_| ShapeError::AllocationFailed { elements: count })?;
        let mut rest = buf;

        for i in 0..count {
            let len = offsets[i + 1].saturating_sub(offsets[i]);

            if len > rest.len() {
                return Err(SolveError::InvalidFactorization);
            }

            let (head, tail) = rest.split_at_mut(len);
            heap.push(new_lock(head));
            rest = tail;
        }

        Ok(Self {
            storage: LockStorage::Heap(heap),
        })
    }

    #[inline]
    fn get_lock(&self, idx: usize) -> Result<&RegionLock<'a, T>, SolveError> {
        match &self.storage {
            LockStorage::Inline { slots, len } => {
                if idx >= *len {
                    return Err(SolveError::InvalidFactorization);
                }

                slots[idx].as_ref().ok_or(SolveError::InvalidFactorization)
            }
            LockStorage::Heap(vec) => vec.get(idx).ok_or(SolveError::InvalidFactorization),
        }
    }

    /// Acquire a shared read guard on region `idx`.
    #[inline]
    pub(crate) fn with_read<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&[T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        let lock = self.get_lock(idx)?;
        read_lock(lock, f)
    }

    /// Acquire an exclusive write guard on region `idx`.
    #[inline]
    pub(crate) fn with_write<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&mut [T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        let lock = self.get_lock(idx)?;
        write_lock(lock, f)
    }

    /// Acquire a shared read guard on `r_idx` and an exclusive write guard on distinct `w_idx`.
    #[inline]
    pub(crate) fn with_read1_write1<R>(
        &self,
        r_idx: usize,
        w_idx: usize,
        f: impl FnOnce(&[T], &mut [T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        if r_idx == w_idx {
            return Err(SolveError::InvalidFactorization);
        }

        let r_lock = self.get_lock(r_idx)?;
        let w_lock = self.get_lock(w_idx)?;

        if r_idx < w_idx {
            read_lock(r_lock, |r| write_lock(w_lock, |w| f(r, w)))
        } else {
            write_lock(w_lock, |w| read_lock(r_lock, |r| f(r, w)))
        }
    }

    /// Acquire two shared read guards on `r1`, `r2` and one exclusive write guard on `w`.
    #[inline]
    pub(crate) fn with_read2_write1<R>(
        &self,
        r1: usize,
        r2: usize,
        w: usize,
        f: impl FnOnce(&[T], &[T], &mut [T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        if r1 == w || r2 == w {
            return Err(SolveError::InvalidFactorization);
        }

        let l_r1 = self.get_lock(r1)?;
        let l_r2 = self.get_lock(r2)?;
        let l_w = self.get_lock(w)?;

        // Since DAG edges guarantee `w` is never concurrently accessed by any other task, lock
        // ordering between `r1`, `r2`, and `w` cannot contend; we still order `r1` vs `r2` when
        // identical to avoid double-locking unnecessarily.
        if r1 == r2 {
            read_lock(l_r1, |a| write_lock(l_w, |c| f(a, a, c)))
        } else {
            read_lock(l_r1, |a| {
                read_lock(l_r2, |b| write_lock(l_w, |c| f(a, b, c)))
            })
        }
    }

    /// Acquire two exclusive write guards on distinct regions `w1` and `w2` in canonical index
    /// order (`min` before `max`).
    #[inline]
    pub(crate) fn with_write2<R>(
        &self,
        w1: usize,
        w2: usize,
        f: impl FnOnce(&mut [T], &mut [T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        if w1 == w2 {
            return Err(SolveError::InvalidFactorization);
        }

        let l1 = self.get_lock(w1)?;
        let l2 = self.get_lock(w2)?;

        if w1 < w2 {
            write_lock(l1, |a| write_lock(l2, |b| f(a, b)))
        } else {
            write_lock(l2, |b| write_lock(l1, |a| f(a, b)))
        }
    }

    /// Acquire one shared read guard on `r` and two exclusive write guards on distinct `w1`, `w2`.
    #[inline]
    pub(crate) fn with_read1_write2<R>(
        &self,
        r: usize,
        w1: usize,
        w2: usize,
        f: impl FnOnce(&[T], &mut [T], &mut [T]) -> Result<R, SolveError>,
    ) -> Result<R, SolveError> {
        if r == w1 || r == w2 || w1 == w2 {
            return Err(SolveError::InvalidFactorization);
        }

        let lr = self.get_lock(r)?;
        read_lock(lr, |rs| self.with_write2(w1, w2, |a, b| f(rs, a, b)))
    }
}

#[cfg(feature = "std")]
#[inline]
fn new_lock<'a, T>(slice: &'a mut [T]) -> RegionLock<'a, T> {
    RwLock::new(slice)
}

#[cfg(not(feature = "std"))]
#[inline]
fn new_lock<'a, T>(slice: &'a mut [T]) -> RegionLock<'a, T> {
    RefCell::new(slice)
}

#[cfg(feature = "std")]
#[inline]
fn read_lock<T, R>(
    lock: &RegionLock<'_, T>,
    f: impl FnOnce(&[T]) -> Result<R, SolveError>,
) -> Result<R, SolveError> {
    let guard = lock.read().map_err(|_| SolveError::InvalidFactorization)?;
    f(&guard)
}

#[cfg(not(feature = "std"))]
#[inline]
fn read_lock<T, R>(
    lock: &RegionLock<'_, T>,
    f: impl FnOnce(&[T]) -> Result<R, SolveError>,
) -> Result<R, SolveError> {
    let guard = lock
        .try_borrow()
        .map_err(|_| SolveError::InvalidFactorization)?;
    f(&guard)
}

#[cfg(feature = "std")]
#[inline]
fn write_lock<T, R>(
    lock: &RegionLock<'_, T>,
    f: impl FnOnce(&mut [T]) -> Result<R, SolveError>,
) -> Result<R, SolveError> {
    let mut guard = lock.write().map_err(|_| SolveError::InvalidFactorization)?;
    f(&mut guard)
}

#[cfg(not(feature = "std"))]
#[inline]
fn write_lock<T, R>(
    lock: &RegionLock<'_, T>,
    f: impl FnOnce(&mut [T]) -> Result<R, SolveError>,
) -> Result<R, SolveError> {
    let mut guard = lock
        .try_borrow_mut()
        .map_err(|_| SolveError::InvalidFactorization)?;
    f(&mut guard)
}

#[cfg(feature = "std")]
struct ReadyQueueState {
    heap: Vec<(u32, usize)>,
    remaining: usize,
    abort: bool,
    first_error: Option<SolveError>,
}

/// Reusable workspace for the wave-free critical-path Tile-DAG scheduler.
///
/// Retaining a [`TileDagWorkspace`] across calls eliminates all DAG-graph, ready-queue, and
/// per-worker scratch heap allocations on warm runs.
pub struct TileDagWorkspace {
    priorities: Vec<u32>,
    in_degrees: Vec<u32>,
    edges: Vec<(usize, usize)>,
    succ_ptrs: Vec<usize>,
    succ_ids: Vec<usize>,
    cursor: Vec<usize>,
    ready_heap: Vec<(u32, usize)>,
    seq_deps: Vec<u32>,
    #[cfg(feature = "std")]
    atomic_deps: Vec<AtomicU32>,
    #[cfg(feature = "std")]
    ready_queue: Mutex<ReadyQueueState>,
    #[cfg(feature = "std")]
    cv: Condvar,
    worker_scratch: Vec<MemBuffer>,
    worker_scratch_req: StackReq,
    fission_buf: MemBuffer,
    fission_req: StackReq,
}

impl core::fmt::Debug for TileDagWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TileDagWorkspace")
            .field("tasks_cap", &self.priorities.capacity())
            .field("edges_cap", &self.edges.capacity())
            .field("worker_lanes", &self.worker_scratch.len())
            .finish()
    }
}

impl Default for TileDagWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl TileDagWorkspace {
    /// Create an empty DAG scheduler workspace with zero heap allocations.
    #[inline]
    pub fn new() -> Self {
        Self {
            priorities: Vec::new(),
            in_degrees: Vec::new(),
            edges: Vec::new(),
            succ_ptrs: Vec::new(),
            succ_ids: Vec::new(),
            cursor: Vec::new(),
            ready_heap: Vec::new(),
            seq_deps: Vec::new(),
            #[cfg(feature = "std")]
            atomic_deps: Vec::new(),
            #[cfg(feature = "std")]
            ready_queue: Mutex::new(ReadyQueueState {
                heap: Vec::new(),
                remaining: 0,
                abort: false,
                first_error: None,
            }),
            #[cfg(feature = "std")]
            cv: Condvar::new(),
            worker_scratch: Vec::new(),
            worker_scratch_req: StackReq::EMPTY,
            fission_buf: MemBuffer::new(StackReq::EMPTY),
            fission_req: StackReq::EMPTY,
        }
    }

    /// Preallocate internal buffers for `max_tasks` tasks, `max_edges` directed dependencies,
    /// and `lanes` workers each requiring `per_worker_req` bytes of scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Shape`] if reserving memory fails.
    pub fn reserve(
        &mut self,
        max_tasks: usize,
        max_edges: usize,
        lanes: usize,
        per_worker_req: StackReq,
        fission_req: StackReq,
    ) -> Result<(), SolveError> {
        reserve_exact_grow(&mut self.priorities, max_tasks)?;
        reserve_exact_grow(&mut self.in_degrees, max_tasks)?;
        reserve_exact_grow(&mut self.edges, max_edges)?;
        reserve_exact_grow(&mut self.succ_ptrs, max_tasks + 1)?;
        reserve_exact_grow(&mut self.succ_ids, max_edges)?;
        reserve_exact_grow(&mut self.cursor, max_tasks)?;
        reserve_exact_grow(&mut self.ready_heap, max_tasks)?;
        reserve_exact_grow(&mut self.seq_deps, max_tasks)?;

        #[cfg(feature = "std")]
        {
            if self.atomic_deps.len() < max_tasks {
                let extra = max_tasks - self.atomic_deps.len();
                self.atomic_deps
                    .try_reserve(extra)
                    .map_err(|_| ShapeError::AllocationFailed {
                        elements: max_tasks,
                    })?;

                for _ in 0..extra {
                    self.atomic_deps.push(AtomicU32::new(0));
                }
            }

            let mut rq = match self.ready_queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            reserve_exact_grow(&mut rq.heap, max_tasks)?;
        }

        self.ensure_worker_scratch(lanes, per_worker_req, fission_req)?;
        Ok(())
    }

    /// Reset task & edge buffers while retaining all allocated capacity.
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.priorities.clear();
        self.in_degrees.clear();
        self.edges.clear();
        self.ready_heap.clear();
    }

    /// Register a task with critical-path priority `priority` (higher values run first) and return
    /// its dense task ID.
    #[inline]
    pub(crate) fn add_task(&mut self, priority: u32) -> usize {
        let id = self.priorities.len();
        self.priorities.push(priority);
        self.in_degrees.push(0);
        id
    }

    /// Add a directed dependency `from -> to` (`from` must finish before `to` starts).
    #[inline]
    pub(crate) fn add_edge(&mut self, from: usize, to: usize) {
        self.edges.push((from, to));
        self.in_degrees[to] += 1;
    }

    /// Build CSR adjacency lists in place using retained workspace capacity.
    pub(crate) fn finalize_graph(&mut self) -> Result<(), SolveError> {
        let n = self.priorities.len();
        let m = self.edges.len();

        reserve_exact_grow(&mut self.succ_ptrs, n + 1)?;
        reserve_exact_grow(&mut self.succ_ids, m)?;
        reserve_exact_grow(&mut self.cursor, n)?;
        reserve_exact_grow(&mut self.ready_heap, n)?;

        self.succ_ptrs.clear();
        self.succ_ptrs.resize(n + 1, 0);

        for &(u, _) in &self.edges {
            self.succ_ptrs[u + 1] += 1;
        }

        for i in 0..n {
            self.succ_ptrs[i + 1] += self.succ_ptrs[i];
        }

        self.cursor.clear();
        self.cursor.extend_from_slice(&self.succ_ptrs[..n]);
        self.succ_ids.clear();
        self.succ_ids.resize(m, 0);

        for &(u, v) in &self.edges {
            let slot = self.cursor[u];
            self.succ_ids[slot] = v;
            self.cursor[u] = slot + 1;
        }

        Ok(())
    }

    /// Ensure at least `lanes` per-worker `MemBuffer`s sized to `per_worker_req`, plus a fission
    /// buffer sized to `fission_req`. Performs zero allocations when already sized sufficiently.
    pub(crate) fn ensure_worker_scratch(
        &mut self,
        lanes: usize,
        per_worker_req: StackReq,
        fission_req: StackReq,
    ) -> Result<(), SolveError> {
        let need_lanes = lanes.max(1);
        let req_grew = per_worker_req.size_bytes() > self.worker_scratch_req.size_bytes()
            || per_worker_req.align_bytes() > self.worker_scratch_req.align_bytes();

        if req_grew {
            let merged = self.worker_scratch_req.or(per_worker_req);
            self.worker_scratch_req = merged;

            for buf in &mut self.worker_scratch {
                *buf = MemBuffer::try_new(merged).map_err(|_| ShapeError::AllocationFailed {
                    elements: merged.size_bytes(),
                })?;
            }
        }

        if self.worker_scratch.len() < need_lanes {
            let req = self.worker_scratch_req.or(per_worker_req);
            self.worker_scratch_req = req;
            let extra = need_lanes - self.worker_scratch.len();
            self.worker_scratch
                .try_reserve(extra)
                .map_err(|_| ShapeError::AllocationFailed {
                    elements: need_lanes,
                })?;

            for _ in 0..extra {
                self.worker_scratch
                    .push(
                        MemBuffer::try_new(req).map_err(|_| ShapeError::AllocationFailed {
                            elements: req.size_bytes(),
                        })?,
                    );
            }
        }

        if fission_req.size_bytes() > self.fission_req.size_bytes()
            || fission_req.align_bytes() > self.fission_req.align_bytes()
        {
            let merged = self.fission_req.or(fission_req);
            self.fission_buf =
                MemBuffer::try_new(merged).map_err(|_| ShapeError::AllocationFailed {
                    elements: merged.size_bytes(),
                })?;
            self.fission_req = merged;
        }

        Ok(())
    }

    /// Execute the finalized DAG using wave-free critical-path scheduling over `exec`.
    ///
    /// On multi-lane `std` executors, launches `lanes` persistent workers in a single
    /// [`Executor::join`] tree (zero per-step barriers!) competing on a priority ready queue driven
    /// by atomic dependency counters. On single-lane or `no_std` builds, runs the exact same
    /// critical-path max-heap sequentially on the calling thread.
    #[cfg(feature = "std")]
    pub(crate) fn run<F>(
        &mut self,
        exec: Executor<'_>,
        per_worker_req: StackReq,
        execute: F,
    ) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError> + Sync,
    {
        self.run_inner(exec, per_worker_req, execute)
    }

    #[cfg(not(feature = "std"))]
    pub(crate) fn run<F>(
        &mut self,
        exec: Executor<'_>,
        per_worker_req: StackReq,
        execute: F,
    ) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError>,
    {
        self.run_inner(exec, per_worker_req, execute)
    }

    #[cfg(feature = "std")]
    fn run_inner<F>(
        &mut self,
        exec: Executor<'_>,
        per_worker_req: StackReq,
        execute: F,
    ) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError> + Sync,
    {
        let num_tasks = self.priorities.len();

        if num_tasks == 0 {
            return Ok(());
        }

        exec.check_cancelled()?;
        let lanes = if exec.is_in_parallel_scope() {
            1
        } else {
            exec.lanes().max(1).min(num_tasks)
        };
        let fission_req = if lanes > 1 {
            exec.fission_scratch_req(StackReq::EMPTY)
        } else {
            StackReq::EMPTY
        };
        self.ensure_worker_scratch(lanes, per_worker_req, fission_req)?;

        self.ready_heap.clear();

        for (tid, &deg) in self.in_degrees.iter().enumerate() {
            if deg == 0 {
                heap_push(&mut self.ready_heap, (self.priorities[tid], tid));
            }
        }

        if lanes > 1 {
            return self.run_parallel_std(exec, lanes, &execute);
        }

        self.run_sequential(exec, &execute)
    }

    #[cfg(not(feature = "std"))]
    fn run_inner<F>(
        &mut self,
        exec: Executor<'_>,
        per_worker_req: StackReq,
        execute: F,
    ) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError>,
    {
        let num_tasks = self.priorities.len();

        if num_tasks == 0 {
            return Ok(());
        }

        exec.check_cancelled()?;
        self.ensure_worker_scratch(1, per_worker_req, StackReq::EMPTY)?;

        self.ready_heap.clear();

        for (tid, &deg) in self.in_degrees.iter().enumerate() {
            if deg == 0 {
                heap_push(&mut self.ready_heap, (self.priorities[tid], tid));
            }
        }

        self.run_sequential(exec, &execute)
    }

    fn run_sequential<F>(&mut self, exec: Executor<'_>, execute: &F) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError>,
    {
        let num_tasks = self.priorities.len();
        reserve_exact_grow(&mut self.seq_deps, num_tasks)?;
        self.seq_deps.clear();
        self.seq_deps.extend_from_slice(&self.in_degrees);

        let worker_buf = self
            .worker_scratch
            .get_mut(0)
            .ok_or(SolveError::InvalidFactorization)?;
        let mut completed = 0usize;

        while let Some((_, tid)) = heap_pop(&mut self.ready_heap) {
            exec.check_cancelled()?;
            let stack = MemStack::new(worker_buf.as_mut());
            execute(tid, stack)?;
            completed += 1;

            let s = self.succ_ptrs[tid];
            let e = self.succ_ptrs[tid + 1];

            for &succ in &self.succ_ids[s..e] {
                self.seq_deps[succ] -= 1;

                if self.seq_deps[succ] == 0 {
                    heap_push(&mut self.ready_heap, (self.priorities[succ], succ));
                }
            }
        }

        if completed != num_tasks {
            return Err(SolveError::InvalidFactorization);
        }

        Ok(())
    }

    #[cfg(feature = "std")]
    fn run_parallel_std<F>(
        &mut self,
        exec: Executor<'_>,
        lanes: usize,
        execute: &F,
    ) -> Result<(), SolveError>
    where
        F: Fn(usize, &mut MemStack) -> Result<(), SolveError> + Sync,
    {
        struct SharedDag<'a> {
            queue: &'a Mutex<ReadyQueueState>,
            cv: &'a Condvar,
            rem_deps: &'a [AtomicU32],
            priorities: &'a [u32],
            succ_ptrs: &'a [usize],
            succ_ids: &'a [usize],
        }

        let num_tasks = self.priorities.len();

        if self.atomic_deps.len() < num_tasks {
            let extra = num_tasks - self.atomic_deps.len();
            self.atomic_deps
                .try_reserve(extra)
                .map_err(|_| ShapeError::AllocationFailed {
                    elements: num_tasks,
                })?;

            for _ in 0..extra {
                self.atomic_deps.push(AtomicU32::new(0));
            }
        }

        for (slot, &deg) in self.atomic_deps.iter().zip(&self.in_degrees) {
            slot.store(deg, Ordering::Relaxed);
        }

        {
            let mut state = match self.ready_queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            reserve_exact_grow(&mut state.heap, num_tasks)?;
            state.heap.clear();
            state.heap.extend_from_slice(&self.ready_heap);
            state.remaining = num_tasks;
            state.abort = false;
            state.first_error = None;
        }

        let shared = SharedDag {
            queue: &self.ready_queue,
            cv: &self.cv,
            rem_deps: &self.atomic_deps[..num_tasks],
            priorities: &self.priorities,
            succ_ptrs: &self.succ_ptrs,
            succ_ids: &self.succ_ids,
        };

        let record_err = |shared: &SharedDag<'_>, err: SolveError| {
            let mut state = match shared.queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            state.abort = true;

            if state.first_error.is_none() {
                state.first_error = Some(err);
            }

            shared.cv.notify_all();
        };

        let worker_fn = |lane_exec: Executor<'_>, buf: &mut MemBuffer| {
            loop {
                let tid = {
                    let mut state = match shared.queue.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };

                    loop {
                        if state.abort || state.remaining == 0 {
                            return;
                        }

                        if let Some((_, id)) = heap_pop(&mut state.heap) {
                            break id;
                        }

                        if lane_exec.is_cancelled() {
                            state.abort = true;

                            if state.first_error.is_none() {
                                state.first_error = Some(SolveError::Cancelled);
                            }

                            shared.cv.notify_all();
                            return;
                        }

                        state = match shared.cv.wait(state) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                };

                if lane_exec.is_cancelled() {
                    record_err(&shared, SolveError::Cancelled);
                    return;
                }

                let stack = MemStack::new(buf.as_mut());

                if let Err(err) = execute(tid, stack) {
                    record_err(&shared, err);
                    return;
                }

                let s = shared.succ_ptrs[tid];
                let e = shared.succ_ptrs[tid + 1];
                let mut newly_ready = 0usize;

                let mut state = match shared.queue.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };

                for &succ in &shared.succ_ids[s..e] {
                    if shared.rem_deps[succ].fetch_sub(1, Ordering::AcqRel) == 1 {
                        heap_push(&mut state.heap, (shared.priorities[succ], succ));
                        newly_ready += 1;
                    }
                }

                state.remaining -= 1;

                if state.remaining == 0 || state.abort {
                    shared.cv.notify_all();
                } else if newly_ready == 1 {
                    shared.cv.notify_one();
                } else if newly_ready > 1 {
                    shared.cv.notify_all();
                }
            }
        };

        let fission_stack = MemStack::new(self.fission_buf.as_mut());
        spawn_workers(
            exec,
            fission_stack,
            &mut self.worker_scratch[..lanes],
            &worker_fn,
        );

        let mut state = match shared.queue.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        if let Some(err) = state.first_error.take() {
            return Err(err);
        }

        if state.remaining != 0 {
            return Err(SolveError::InvalidFactorization);
        }

        Ok(())
    }
}

/// Launch `bufs.len()` persistent DAG workers via recursive [`Executor::join`] binary fission,
/// giving each worker its own preallocated [`MemBuffer`].
#[cfg(feature = "std")]
fn spawn_workers<F>(exec: Executor<'_>, stack: &mut MemStack, bufs: &mut [MemBuffer], f: &F)
where
    F: Fn(Executor<'_>, &mut MemBuffer) + Sync,
{
    let n = bufs.len();

    if n == 0 {
        return;
    }

    if n == 1 || exec.lanes() <= 1 {
        f(exec, &mut bufs[0]);
        return;
    }

    let mid = n / 2;
    let (left, right) = bufs.split_at_mut(mid);
    exec.join(
        stack,
        |e, s| spawn_workers(e, s, left, f),
        |e, s| spawn_workers(e, s, right, f),
    );
}

#[inline]
pub(crate) fn reserve_exact_grow<T>(vec: &mut Vec<T>, target: usize) -> Result<(), SolveError> {
    if vec.capacity() < target {
        let extra = target - vec.len();
        vec.try_reserve(extra)
            .map_err(|_| ShapeError::AllocationFailed { elements: target })?;
    }

    Ok(())
}

/// Push `(priority, id)` onto a binary max-heap backed by `Vec` (zero allocations when capacity
/// suffices).
#[inline]
fn heap_push(heap: &mut Vec<(u32, usize)>, item: (u32, usize)) {
    let mut i = heap.len();
    heap.push(item);

    while i > 0 {
        let parent = (i - 1) / 2;

        if heap[i].0 > heap[parent].0 || (heap[i].0 == heap[parent].0 && heap[i].1 < heap[parent].1)
        {
            heap.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

/// Pop the highest-priority `(priority, id)` from the binary max-heap (breaking ties by smaller
/// task ID for deterministic critical-path order).
#[inline]
fn heap_pop(heap: &mut Vec<(u32, usize)>) -> Option<(u32, usize)> {
    let len = heap.len();

    if len == 0 {
        return None;
    }

    let top = heap[0];
    let last = heap.pop()?;

    if !heap.is_empty() {
        heap[0] = last;
        let new_len = heap.len();
        let mut i = 0usize;

        loop {
            let left = 2 * i + 1;
            let right = left + 1;
            let mut best = i;

            if left < new_len && higher_prio(heap[left], heap[best]) {
                best = left;
            }

            if right < new_len && higher_prio(heap[right], heap[best]) {
                best = right;
            }

            if best != i {
                heap.swap(i, best);
                i = best;
            } else {
                break;
            }
        }
    }

    Some(top)
}

#[inline]
fn higher_prio(a: (u32, usize), b: (u32, usize)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}
