//! Zero-steady-state-allocation fixed-page out-of-core store ([`OocPagedStore`]) powered by
//! [`cauldrun_scheduler::ooc::OocPager`] and [`cauldrun_scheduler::ooc::FileBlockStore`].
//!
//! Shares the same cooperative [`cauldrun_core::MemoryBudget`] and RAII temporary scratch-file
//! lifecycle as [`crate::ooc::OocFactorStore`] while guaranteeing **0 heap allocations** on
//! steady-state page pins, typed [`OocScalar`] reads/writes, CLOCK eviction, dirty writeback,
//! and overlapped asynchronous background prefetching under `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cauldrun_core::MemoryBudget as CauldrunMemoryBudget;
use cauldrun_scheduler::ooc::{
    DEFAULT_OOC_PREFETCH_QUEUE_DEPTH, FileBlockStore, OocError, OocPageGuard, OocPageId,
    OocPageMutGuard, OocPager, OocPagerConfig, OocPagerStats,
};
use gemmstone_core::SolveError;

use super::pager::{OocOptions, OocScalar, create_unique_scratch_file};

#[inline]
fn map_ooc_err(err: OocError, page_size: usize) -> SolveError {
    match err {
        OocError::InvalidConfig { .. } => SolveError::InvalidOption {
            name: "ooc_pager",
            requirement: "valid page size and memory budget holding at least one page",
        },
        OocError::PageSizeMismatch { expected, actual } => SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (actual, 1),
        },
        OocError::PageOutOfRange { .. } => SolveError::OutOfRange,
        OocError::AllPagesPinned { .. } => SolveError::InsufficientScratch {
            required_bytes: page_size,
            available_bytes: 0,
        },
        OocError::BudgetExceeded(exceeded) => SolveError::InsufficientScratch {
            required_bytes: exceeded.requested_bytes.min(usize::MAX as u64) as usize,
            available_bytes: exceeded
                .limit_bytes
                .saturating_sub(exceeded.used_bytes)
                .min(usize::MAX as u64) as usize,
        },
        other => SolveError::operator(other.to_string()),
    }
}

/// Fixed-page-size out-of-core scratch store backed by [`OocPager<FileBlockStore>`] with strict
/// [`cauldrun_core::MemoryBudget`] governance, CLOCK eviction, overlapped asynchronous background
/// prefetching, guaranteed RAII scratch-file cleanup on [`Drop`], and **zero steady-state heap
/// allocations**.
#[derive(Debug)]
pub struct OocPagedStore {
    pager: Option<OocPager<FileBlockStore>>,
    scratch_path: PathBuf,
    budget: Arc<CauldrunMemoryBudget>,
    page_size: usize,
}

impl OocPagedStore {
    /// Open a new [`OocPagedStore`] with fixed `page_size` (power of two `>= 512`) backed by a
    /// unique temporary file in `options.scratch_dir` (or `std::env::temp_dir()`) and governed by
    /// `options.shared_budget` or `options.ram_budget_bytes`.
    ///
    /// Spawns `1` background prefetch worker when `options.prefetch_depth > 0`, or `0` workers
    /// when `options.prefetch_depth == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` or `page_size` is invalid or the budget
    /// cannot hold at least one page, or [`SolveError::Operator`] if scratch-file creation or
    /// prefetch worker startup fails.
    pub fn new(page_size: usize, options: &OocOptions) -> Result<Self, SolveError> {
        let prefetch_workers = usize::from(options.prefetch_depth > 0);
        let queue_depth = if options.prefetch_depth > 0 {
            options.prefetch_depth.max(DEFAULT_OOC_PREFETCH_QUEUE_DEPTH)
        } else {
            0
        };

        Self::with_config(page_size, false, prefetch_workers, queue_depth, options)
    }

    /// Open a new [`OocPagedStore`] with explicit OS page-cache bypass control and prefetch worker
    /// configuration.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` or `page_size` is invalid or the budget
    /// cannot hold at least one page, or [`SolveError::Operator`] if scratch-file creation or
    /// prefetch worker startup fails.
    pub fn with_config(
        page_size: usize,
        bypass_os_cache: bool,
        prefetch_workers: usize,
        prefetch_queue_depth: usize,
        options: &OocOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if page_size < 512 || !page_size.is_power_of_two() {
            return Err(SolveError::InvalidOption {
                name: "page_size",
                requirement: "power of two >= 512",
            });
        }

        let budget = match &options.shared_budget {
            Some(shared) => Arc::clone(shared),
            None => Arc::new(CauldrunMemoryBudget::new(options.ram_budget_bytes)),
        };

        if budget.limit_bytes() < page_size as u64 {
            return Err(SolveError::InvalidOption {
                name: "ram_budget_bytes",
                requirement: "at least one full page_size",
            });
        }

        let dir = options
            .scratch_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let (scratch_path, file) = create_unique_scratch_file(&dir)?;

        let store = FileBlockStore::from_file(file, page_size, bypass_os_cache).map_err(|err| {
            let _ = std::fs::remove_file(&scratch_path);
            map_ooc_err(err, page_size)
        })?;

        let cfg = OocPagerConfig::new(page_size, Arc::clone(&budget))
            .with_prefetch_workers(prefetch_workers)
            .with_prefetch_queue_depth(prefetch_queue_depth);

        let pager = OocPager::new(store, cfg).map_err(|err| {
            let _ = std::fs::remove_file(&scratch_path);
            map_ooc_err(err, page_size)
        })?;

        Ok(Self {
            pager: Some(pager),
            scratch_path,
            budget,
            page_size,
        })
    }

    #[inline]
    fn pager(&self) -> &OocPager<FileBlockStore> {
        self.pager
            .as_ref()
            .expect("OocPager remains live until Drop")
    }

    /// Path to the active temporary scratch file on disk (deleted automatically on [`Drop`]).
    #[inline]
    pub fn scratch_path(&self) -> &Path {
        &self.scratch_path
    }

    /// Shared cooperative [`cauldrun_core::MemoryBudget`] governing all resident frames.
    #[inline]
    pub fn budget(&self) -> &Arc<CauldrunMemoryBudget> {
        &self.budget
    }

    /// Fixed byte size of every page frame in this store.
    #[inline]
    pub const fn page_size(&self) -> usize {
        self.page_size
    }

    /// Maximum number of pre-allocated page frames managed by the underlying [`OocPager`].
    #[inline]
    pub fn frame_capacity(&self) -> usize {
        self.pager().frame_capacity()
    }

    /// Number of packed [`OocScalar`] elements that fit cleanly inside one fixed-size page.
    #[inline]
    pub const fn scalars_per_page<T: OocScalar>(&self) -> usize {
        self.page_size / T::BYTE_SIZE
    }

    /// Pin `page_id` for immutable shared reading with **zero steady-state heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if all resident frames are pinned or external
    /// reservations exhausted the shared [`cauldrun_core::MemoryBudget`], or
    /// [`SolveError::Operator`] on backing-file I/O error.
    #[inline]
    pub fn pin_page(
        &self,
        page_id: OocPageId,
    ) -> Result<OocPageGuard<'_, FileBlockStore>, SolveError> {
        self.pager()
            .pin(page_id)
            .map_err(|err| map_ooc_err(err, self.page_size))
    }

    /// Pin `page_id` for exclusive mutable access with **zero steady-state heap allocations**.
    ///
    /// Dropping or calling [`OocPageMutGuard::commit`] marks the page dirty so updates persist
    /// before eviction or on [`Self::flush_all`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if all resident frames are pinned or external
    /// reservations exhausted the shared [`cauldrun_core::MemoryBudget`], or
    /// [`SolveError::Operator`] on backing-file I/O error.
    #[inline]
    pub fn pin_page_mut(
        &self,
        page_id: OocPageId,
    ) -> Result<OocPageMutGuard<'_, FileBlockStore>, SolveError> {
        self.pager()
            .pin_mut(page_id)
            .map_err(|err| map_ooc_err(err, self.page_size))
    }

    /// Encode `src` scalars directly into the prefix of `page_id` in little-endian format with
    /// **zero steady-state heap allocations** (zero-padding any trailing page bytes).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `src.len() > self.scalars_per_page::<T>()`,
    /// or propagates pin/writeback errors from [`Self::pin_page_mut`].
    pub fn write_scalars_page<T: OocScalar>(
        &self,
        page_id: OocPageId,
        src: &[T],
    ) -> Result<(), SolveError> {
        let max_elems = self.scalars_per_page::<T>();

        if src.len() > max_elems {
            return Err(SolveError::DimensionMismatch {
                expected: (max_elems, 1),
                actual: (src.len(), 1),
            });
        }

        let byte_len = src.len() * T::BYTE_SIZE;
        let mut guard = self.pin_page_mut(page_id)?;
        let dst = guard.as_mut_slice();

        T::encode_into(src, &mut dst[..byte_len])?;

        if byte_len < dst.len() {
            dst[byte_len..].fill(0);
        }

        guard.commit();

        Ok(())
    }

    /// Decode `dst.len()` scalars directly from the prefix of `page_id` into caller-owned `dst`
    /// with **zero steady-state heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `dst.len() > self.scalars_per_page::<T>()`,
    /// or propagates pin/read errors from [`Self::pin_page`].
    pub fn read_scalars_page<T: OocScalar>(
        &self,
        page_id: OocPageId,
        dst: &mut [T],
    ) -> Result<(), SolveError> {
        let max_elems = self.scalars_per_page::<T>();

        if dst.len() > max_elems {
            return Err(SolveError::DimensionMismatch {
                expected: (max_elems, 1),
                actual: (dst.len(), 1),
            });
        }

        let byte_len = dst.len() * T::BYTE_SIZE;
        let guard = self.pin_page(page_id)?;
        T::decode_into(&guard.as_slice()[..byte_len], dst)
    }

    /// Enqueue advisory asynchronous prefetch requests for `page_ids`, returning how many IDs
    /// were accepted into the bounded prefetch ring with **zero heap allocations**.
    #[inline]
    pub fn prefetch(&self, page_ids: &[OocPageId]) -> usize {
        self.pager().prefetch(page_ids)
    }

    /// Flush a single dirty resident page to the backing scratch file without evicting it.
    ///
    /// # Errors
    ///
    /// Propagates any disk write error as [`SolveError::Operator`].
    #[inline]
    pub fn flush_page(&self, page_id: OocPageId) -> Result<bool, SolveError> {
        self.pager()
            .flush_page(page_id)
            .map_err(|err| map_ooc_err(err, self.page_size))
    }

    /// Flush all dirty resident pages and sync the backing scratch file.
    ///
    /// # Errors
    ///
    /// Propagates any disk write or sync error as [`SolveError::Operator`].
    #[inline]
    pub fn flush_all(&self) -> Result<(), SolveError> {
        self.pager()
            .flush_all()
            .map_err(|err| map_ooc_err(err, self.page_size))
    }

    /// Capture an instantaneous [`OocPagerStats`] telemetry snapshot.
    #[inline]
    pub fn stats(&self) -> OocPagerStats {
        self.pager().stats()
    }
}

impl Drop for OocPagedStore {
    fn drop(&mut self) {
        // Drop the `OocPager` first so background prefetch workers join, dirty frames flush,
        // `MemoryBudget` reservations release, and the OS file handle closes cleanly BEFORE
        // unlinking the temporary scratch file.
        drop(self.pager.take());
        let _ = std::fs::remove_file(&self.scratch_path);
    }
}
