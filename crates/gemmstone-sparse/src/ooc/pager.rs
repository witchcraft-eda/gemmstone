//! Block-aligned NVMe scratch pager with overlapped asynchronous I/O and cooperative
//! [`cauldrun_core::MemoryBudget`] enforcement.
#![forbid(unsafe_code)]

use crate::lu::Ordering;
use cauldrun_core::MemoryBudget as CauldrunMemoryBudget;
use gemmstone_core::{Float, KernelReal, KernelScalar, SolveError};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const NONE: usize = usize::MAX;

/// Default RAM budget for out-of-core factor caching (512 MiB).
pub const DEFAULT_OOC_RAM_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

/// Default NVMe block alignment in bytes (4 KiB).
pub const DEFAULT_OOC_BLOCK_ALIGN_BYTES: usize = 4096;

/// Default lookahead depth for asynchronous block prefetching.
pub const DEFAULT_OOC_PREFETCH_DEPTH: usize = 2;

/// Maximum concurrent asynchronous dirty-block writes pipelined to the I/O worker.
const MAX_IN_FLIGHT_WRITES: usize = 4;

/// Global monotonic counter ensuring unique scratch filenames across concurrent solvers.
static SCRATCH_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Configuration options for out-of-core sparse direct solvers and [`OocFactorStore`].
#[derive(Clone, Debug)]
pub struct OocOptions {
    /// Maximum resident factor-cache and working-panel RAM budget in bytes when
    /// [`Self::shared_budget`] is `None`.
    pub ram_budget_bytes: u64,
    /// Optional shared cooperative [`cauldrun_core::MemoryBudget`] governing multiple concurrent
    /// solvers or workers under a single hard RAM ceiling.
    pub shared_budget: Option<Arc<CauldrunMemoryBudget>>,
    /// Directory where the temporary scratch file is created (`std::env::temp_dir()` when `None`).
    pub scratch_dir: Option<PathBuf>,
    /// Block alignment in bytes for disk offsets and padded block writes (power of two `>= 512`).
    pub block_align_bytes: usize,
    /// Number of upcoming factor blocks to asynchronously prefetch ahead of the active block.
    pub prefetch_depth: usize,
    /// Fill-reducing permutation ordering used during symbolic analysis.
    pub ordering: Ordering,
    /// Enable right-looking target-`cblk` residency caching with immediate source-`cblk` slot
    /// recycling and overlapped asynchronous eviction (default `true`).
    pub right_looking_target_caching: bool,
}

impl Default for OocOptions {
    fn default() -> Self {
        Self {
            ram_budget_bytes: DEFAULT_OOC_RAM_BUDGET_BYTES,
            shared_budget: None,
            scratch_dir: None,
            block_align_bytes: DEFAULT_OOC_BLOCK_ALIGN_BYTES,
            prefetch_depth: DEFAULT_OOC_PREFETCH_DEPTH,
            ordering: Ordering::MultilevelNd,
            right_looking_target_caching: true,
        }
    }
}

impl OocOptions {
    /// Set the hard RAM budget in bytes (ignored if [`Self::shared_budget`] is also supplied).
    #[inline]
    pub fn with_ram_budget_bytes(mut self, bytes: u64) -> Self {
        self.ram_budget_bytes = bytes;
        self
    }

    /// Share one cooperative [`cauldrun_core::MemoryBudget`] across multiple solvers or workers.
    #[inline]
    pub fn with_shared_budget(mut self, budget: Arc<CauldrunMemoryBudget>) -> Self {
        self.shared_budget = Some(budget);
        self
    }

    /// Override the directory where the out-of-core scratch file is stored.
    #[inline]
    pub fn with_scratch_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.scratch_dir = Some(dir.into());
        self
    }

    /// Set the disk block alignment in bytes (must be a power of two `>= 512`).
    #[inline]
    pub fn with_block_align_bytes(mut self, align: usize) -> Self {
        self.block_align_bytes = align;
        self
    }

    /// Set the asynchronous lookahead prefetch depth (`0` disables prefetching).
    #[inline]
    pub fn with_prefetch_depth(mut self, depth: usize) -> Self {
        self.prefetch_depth = depth;
        self
    }

    /// Select the fill-reducing ordering policy (`Ordering::MultilevelNd` by default).
    #[inline]
    pub fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Enable or disable right-looking target-`cblk` residency caching with immediate source-`cblk`
    /// slot recycling and overlapped async eviction (`true` by default).
    #[inline]
    pub fn with_right_looking_target_caching(mut self, enabled: bool) -> Self {
        self.right_looking_target_caching = enabled;
        self
    }

    /// Effective hard RAM ceiling in bytes (`shared_budget.limit_bytes()` if set, else
    /// `ram_budget_bytes`).
    #[inline]
    pub fn effective_budget_bytes(&self) -> u64 {
        match &self.shared_budget {
            Some(budget) => budget.limit_bytes(),
            None => self.ram_budget_bytes,
        }
    }

    /// Validate all out-of-core pager and solver options before creating scratch files.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `block_align_bytes` is not a power of two
    /// `>= 512`, or if the effective RAM budget is zero.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.block_align_bytes < 512 || !self.block_align_bytes.is_power_of_two() {
            return Err(SolveError::InvalidOption {
                name: "block_align_bytes",
                requirement: "power of two >= 512",
            });
        }

        match &self.shared_budget {
            Some(budget) if budget.limit_bytes() == 0 => {
                return Err(SolveError::InvalidOption {
                    name: "shared_budget",
                    requirement: "positive byte limit",
                });
            }
            None if self.ram_budget_bytes == 0 => {
                return Err(SolveError::InvalidOption {
                    name: "ram_budget_bytes",
                    requirement: "positive byte budget",
                });
            }
            _ => {}
        }

        Ok(())
    }
}

/// Live out-of-core memory, disk I/O, eviction, and prefetch telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OocTelemetry {
    /// Configured hard RAM budget ceiling in bytes.
    pub budget_bytes: u64,
    /// Exact high-water mark of resident bytes tracked via [`cauldrun_core::MemoryBudget`].
    pub peak_resident_bytes: u64,
    /// Total logical byte size of all factor blocks stored in the pager.
    pub total_factor_bytes: u64,
    /// Physical block-aligned byte size allocated in the scratch file on disk.
    pub disk_file_bytes: u64,
    /// Cumulative aligned bytes written to the scratch file.
    pub bytes_written_disk: u64,
    /// Cumulative logical bytes read back from the scratch file.
    pub bytes_read_disk: u64,
    /// Total number of resident block evictions performed to stay within RAM budget.
    pub evictions: usize,
    /// Total number of block reloads served from disk (including prefetch hits).
    pub reloads: usize,
    /// Total number of asynchronous block prefetches dispatched to the I/O worker.
    pub prefetches_issued: usize,
    /// Total number of block pins fulfilled by an issued asynchronous prefetch.
    pub prefetch_hits: usize,
    /// Total number of non-empty factor blocks registered in the pager.
    pub num_blocks: usize,
    /// Number of finished source-`cblk` blocks evicted asynchronously immediately upon final
    /// consumption to overlap disk writes with trailing updates.
    pub immediate_async_evictions: usize,
    /// Number of target-`cblk` trailing updates that hit an already-resident target buffer.
    pub target_residency_hits: usize,
    /// Number of source-`cblk` working slots recycled immediately upon final consumption.
    pub recycled_slots: usize,
}

/// Pure-safe little-endian byte codec for kernel scalar slices (`f32`, `f64`, `Complex32`,
/// `Complex64`) under `#![forbid(unsafe_code)]`.
pub trait OocScalar: KernelScalar {
    /// Serialized little-endian byte width of a single scalar element.
    const BYTE_SIZE: usize;

    /// Encode a single scalar element into `dst` (appending `Self::BYTE_SIZE` bytes).
    fn encode_one(self, dst: &mut Vec<u8>);

    /// Decode a single scalar element from a slice of length `>= Self::BYTE_SIZE`.
    fn decode_one(src: &[u8]) -> Self;

    /// Encode `src` directly into pre-sized byte slice `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `dst.len() != src.len() * Self::BYTE_SIZE`.
    fn encode_into(src: &[Self], dst: &mut [u8]) -> Result<(), SolveError>;

    /// Encode `src` into `dst` (clearing `dst` first and reserving exact capacity).
    fn encode_slice(src: &[Self], dst: &mut Vec<u8>);

    /// Decode `src` directly into pre-sized destination slice `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `src.len() != dst.len() * Self::BYTE_SIZE`.
    fn decode_into(src: &[u8], dst: &mut [Self]) -> Result<(), SolveError>;

    /// Decode `src` into `dst` (clearing and resizing `dst`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `src.len()` is not a multiple of
    /// `Self::BYTE_SIZE`.
    fn decode_slice(src: &[u8], dst: &mut Vec<Self>) -> Result<(), SolveError>;
}

impl<T: KernelScalar> OocScalar for T {
    const BYTE_SIZE: usize =
        (if T::Real::IS_F32 { 4 } else { 8 }) * (if T::IS_REAL { 1 } else { 2 });

    #[inline]
    fn encode_one(self, dst: &mut Vec<u8>) {
        if T::Real::IS_F32 {
            let re = self.real().to_f64() as f32;
            dst.extend_from_slice(&re.to_le_bytes());

            if !T::IS_REAL {
                let im = self.imag().to_f64() as f32;
                dst.extend_from_slice(&im.to_le_bytes());
            }
        } else {
            let re = self.real().to_f64();
            dst.extend_from_slice(&re.to_le_bytes());

            if !T::IS_REAL {
                let im = self.imag().to_f64();
                dst.extend_from_slice(&im.to_le_bytes());
            }
        }
    }

    #[inline]
    fn decode_one(src: &[u8]) -> Self {
        if T::Real::IS_F32 {
            let re = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);

            if T::IS_REAL {
                T::from_real(T::Real::from_f64(re as f64))
            } else {
                let im = f32::from_le_bytes([src[4], src[5], src[6], src[7]]);
                T::from_real_imag(T::Real::from_f64(re as f64), T::Real::from_f64(im as f64))
            }
        } else {
            let re = f64::from_le_bytes([
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ]);

            if T::IS_REAL {
                T::from_real(T::Real::from_f64(re))
            } else {
                let im = f64::from_le_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);
                T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
            }
        }
    }

    fn encode_into(src: &[Self], dst: &mut [u8]) -> Result<(), SolveError> {
        let expected = src.len().saturating_mul(Self::BYTE_SIZE);

        if dst.len() != expected {
            return Err(SolveError::InvalidFactorization);
        }

        if T::Real::IS_F32 {
            if T::IS_REAL {
                let (chunks, _) = dst.as_chunks_mut::<4>();

                for (slot, &v) in chunks.iter_mut().zip(src.iter()) {
                    let re = v.real().to_f64() as f32;
                    *slot = re.to_le_bytes();
                }
            } else {
                let (chunks, _) = dst.as_chunks_mut::<8>();

                for (slot, &v) in chunks.iter_mut().zip(src.iter()) {
                    let re = (v.real().to_f64() as f32).to_le_bytes();
                    let im = (v.imag().to_f64() as f32).to_le_bytes();
                    slot[0..4].copy_from_slice(&re);
                    slot[4..8].copy_from_slice(&im);
                }
            }
        } else if T::IS_REAL {
            let (chunks, _) = dst.as_chunks_mut::<8>();

            for (slot, &v) in chunks.iter_mut().zip(src.iter()) {
                let re = v.real().to_f64();
                *slot = re.to_le_bytes();
            }
        } else {
            let (chunks, _) = dst.as_chunks_mut::<16>();

            for (slot, &v) in chunks.iter_mut().zip(src.iter()) {
                let re = v.real().to_f64().to_le_bytes();
                let im = v.imag().to_f64().to_le_bytes();
                slot[0..8].copy_from_slice(&re);
                slot[8..16].copy_from_slice(&im);
            }
        }

        Ok(())
    }

    fn encode_slice(src: &[Self], dst: &mut Vec<u8>) {
        let byte_len = src.len().saturating_mul(Self::BYTE_SIZE);
        dst.clear();
        dst.reserve_exact(byte_len);

        if T::Real::IS_F32 {
            if T::IS_REAL {
                for &v in src {
                    let re = v.real().to_f64() as f32;
                    dst.extend_from_slice(&re.to_le_bytes());
                }
            } else {
                for &v in src {
                    let re = v.real().to_f64() as f32;
                    let im = v.imag().to_f64() as f32;
                    dst.extend_from_slice(&re.to_le_bytes());
                    dst.extend_from_slice(&im.to_le_bytes());
                }
            }
        } else if T::IS_REAL {
            for &v in src {
                let re = v.real().to_f64();
                dst.extend_from_slice(&re.to_le_bytes());
            }
        } else {
            for &v in src {
                let re = v.real().to_f64();
                let im = v.imag().to_f64();
                dst.extend_from_slice(&re.to_le_bytes());
                dst.extend_from_slice(&im.to_le_bytes());
            }
        }
    }

    fn decode_into(src: &[u8], dst: &mut [Self]) -> Result<(), SolveError> {
        let expected = dst.len().saturating_mul(Self::BYTE_SIZE);

        if src.len() != expected {
            return Err(SolveError::InvalidFactorization);
        }

        if T::Real::IS_F32 {
            if T::IS_REAL {
                let (chunks, _) = src.as_chunks::<4>();

                for (slot, &chunk) in dst.iter_mut().zip(chunks) {
                    let re = f32::from_le_bytes(chunk);
                    *slot = T::from_real(T::Real::from_f64(re as f64));
                }
            } else {
                let (chunks, _) = src.as_chunks::<8>();

                for (slot, chunk) in dst.iter_mut().zip(chunks) {
                    let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    *slot = T::from_real_imag(
                        T::Real::from_f64(re as f64),
                        T::Real::from_f64(im as f64),
                    );
                }
            }
        } else if T::IS_REAL {
            let (chunks, _) = src.as_chunks::<8>();

            for (slot, &chunk) in dst.iter_mut().zip(chunks) {
                let re = f64::from_le_bytes(chunk);
                *slot = T::from_real(T::Real::from_f64(re));
            }
        } else {
            let (chunks, _) = src.as_chunks::<16>();

            for (slot, chunk) in dst.iter_mut().zip(chunks) {
                let re = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let im = f64::from_le_bytes([
                    chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                    chunk[15],
                ]);
                *slot = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));
            }
        }

        Ok(())
    }

    fn decode_slice(src: &[u8], dst: &mut Vec<Self>) -> Result<(), SolveError> {
        if !src.len().is_multiple_of(Self::BYTE_SIZE) {
            return Err(SolveError::InvalidFactorization);
        }

        let count = src.len() / Self::BYTE_SIZE;
        dst.clear();
        dst.resize(count, T::ZERO);
        Self::decode_into(src, dst)
    }
}

/// RAII reservation guard for a temporary working buffer (such as an active Cholesky frontal
/// panel) accounted against [`OocFactorStore`]'s [`cauldrun_core::MemoryBudget`].
///
/// Automatically releases its reserved bytes when dropped, or transfers them directly into
/// [`OocFactorStore::store_block_with_guard`] with zero peak double-counting.
#[derive(Debug)]
pub struct BudgetGuard {
    budget: Arc<CauldrunMemoryBudget>,
    bytes: u64,
}

impl BudgetGuard {
    /// Number of bytes currently reserved by this guard.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[inline]
    fn disarm(mut self) -> u64 {
        let b = self.bytes;
        self.bytes = 0;
        b
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budget.release_raw(self.bytes);
            self.bytes = 0;
        }
    }
}

/// RAII pin handle keeping a resident factor block locked in RAM while active BLAS-3 or sparse
/// triangular operations read its bytes.
///
/// While pinned, the block cannot be evicted by [`OocFactorStore`]. Dropping the handle unpins
/// the block and places it at the most-recently-used tail of the eviction queue.
pub struct PinnedBlock<'a> {
    store: &'a OocFactorStore,
    id: usize,
    data: Arc<Vec<u8>>,
}

impl<'a> PinnedBlock<'a> {
    /// Identifier of the pinned block inside its [`OocFactorStore`].
    #[inline]
    pub fn id(&self) -> usize {
        self.id
    }

    /// Raw little-endian byte slice of the pinned block.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.data.as_slice()
    }
}

impl Drop for PinnedBlock<'_> {
    fn drop(&mut self) {
        self.store.unpin_block(self.id);
    }
}

#[inline]
fn align_up(len: usize, align: usize) -> Result<usize, SolveError> {
    if len == 0 {
        return Ok(0);
    }

    let mask = align - 1;
    let rem = len & mask;

    if rem == 0 {
        Ok(len)
    } else {
        len.checked_add(align - rem)
            .ok_or(SolveError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes: 0,
            })
    }
}

enum IoCommand {
    WriteBlock {
        id: usize,
        aligned_offset: u64,
        byte_len: usize,
        padded_len: usize,
        data: Vec<u8>,
    },
    ReadBlock {
        id: usize,
        aligned_offset: u64,
        byte_len: usize,
    },
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

enum BlockState {
    Empty,
    Resident {
        data: Arc<Vec<u8>>,
        pin_count: usize,
        on_disk: bool,
    },
    Writing,
    OnDisk,
    Loading {
        prefetched: bool,
    },
    Ready {
        data: Arc<Vec<u8>>,
        prefetched: bool,
    },
}

struct BlockMeta {
    state: BlockState,
    byte_len: usize,
    padded_len: usize,
    disk_offset: Option<u64>,
    lru_prev: usize,
    lru_next: usize,
    in_lru: bool,
}

impl BlockMeta {
    fn empty() -> Self {
        Self {
            state: BlockState::Empty,
            byte_len: 0,
            padded_len: 0,
            disk_offset: None,
            lru_prev: NONE,
            lru_next: NONE,
            in_lru: false,
        }
    }
}

struct PagerInner {
    blocks: Vec<BlockMeta>,
    lru_head: usize,
    lru_tail: usize,
    block_align_bytes: usize,
    next_disk_offset: u64,
    total_factor_bytes: u64,
    bytes_written_disk: u64,
    bytes_read_disk: u64,
    evictions: usize,
    reloads: usize,
    prefetches_issued: usize,
    prefetch_hits: usize,
    num_blocks: usize,
    immediate_async_evictions: usize,
    target_residency_hits: usize,
    recycled_slots: usize,
    in_flight_writes: usize,
    in_flight_reads: usize,
    io_error: Option<String>,
}

impl PagerInner {
    fn new(capacity: usize, block_align_bytes: usize) -> Self {
        let mut blocks = Vec::with_capacity(capacity);
        blocks.resize_with(capacity, BlockMeta::empty);

        Self {
            blocks,
            lru_head: NONE,
            lru_tail: NONE,
            block_align_bytes,
            next_disk_offset: 0,
            total_factor_bytes: 0,
            bytes_written_disk: 0,
            bytes_read_disk: 0,
            evictions: 0,
            reloads: 0,
            prefetches_issued: 0,
            prefetch_hits: 0,
            num_blocks: 0,
            immediate_async_evictions: 0,
            target_residency_hits: 0,
            recycled_slots: 0,
            in_flight_writes: 0,
            in_flight_reads: 0,
            io_error: None,
        }
    }

    fn ensure_slot(&mut self, id: usize) {
        if id >= self.blocks.len() {
            self.blocks.resize_with(id + 1, BlockMeta::empty);
        }
    }

    fn lru_remove(&mut self, id: usize) {
        if !self.blocks[id].in_lru {
            return;
        }

        let prev = self.blocks[id].lru_prev;
        let next = self.blocks[id].lru_next;

        if prev != NONE {
            self.blocks[prev].lru_next = next;
        } else {
            self.lru_head = next;
        }

        if next != NONE {
            self.blocks[next].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }

        self.blocks[id].lru_prev = NONE;
        self.blocks[id].lru_next = NONE;
        self.blocks[id].in_lru = false;
    }

    fn lru_push_back(&mut self, id: usize) {
        if self.blocks[id].in_lru {
            self.lru_remove(id);
        }

        let old_tail = self.lru_tail;
        self.blocks[id].lru_prev = old_tail;
        self.blocks[id].lru_next = NONE;
        self.blocks[id].in_lru = true;

        if old_tail != NONE {
            self.blocks[old_tail].lru_next = id;
        } else {
            self.lru_head = id;
        }

        self.lru_tail = id;
    }

    fn lru_push_front(&mut self, id: usize) {
        if self.blocks[id].in_lru {
            self.lru_remove(id);
        }

        let old_head = self.lru_head;
        self.blocks[id].lru_prev = NONE;
        self.blocks[id].lru_next = old_head;
        self.blocks[id].in_lru = true;

        if old_head != NONE {
            self.blocks[old_head].lru_prev = id;
        } else {
            self.lru_tail = id;
        }

        self.lru_head = id;
    }

    fn check_io_error(&self) -> Result<(), SolveError> {
        if let Some(ref msg) = self.io_error {
            return Err(SolveError::operator(msg.clone()));
        }

        Ok(())
    }

    /// Find the oldest unpinned clean (`on_disk == true`) resident block.
    fn find_lru_clean_resident(&self, exclude_id: usize) -> Option<usize> {
        let mut cur = self.lru_head;

        while cur != NONE {
            if cur != exclude_id
                && matches!(
                    self.blocks[cur].state,
                    BlockState::Resident {
                        pin_count: 0,
                        on_disk: true,
                        ..
                    }
                )
            {
                return Some(cur);
            }

            cur = self.blocks[cur].lru_next;
        }

        None
    }

    /// Find the oldest unpinned dirty (`on_disk == false`) resident block.
    fn find_lru_dirty_resident(&self, exclude_id: usize) -> Option<usize> {
        let mut cur = self.lru_head;

        while cur != NONE {
            if cur != exclude_id
                && matches!(
                    self.blocks[cur].state,
                    BlockState::Resident {
                        pin_count: 0,
                        on_disk: false,
                        ..
                    }
                )
            {
                return Some(cur);
            }

            cur = self.blocks[cur].lru_next;
        }

        None
    }

    /// Find the oldest unpinned completed prefetch block (`Ready`).
    fn find_lru_ready(&self, exclude_id: usize) -> Option<usize> {
        let mut cur = self.lru_head;

        while cur != NONE {
            if cur != exclude_id && matches!(self.blocks[cur].state, BlockState::Ready { .. }) {
                return Some(cur);
            }

            cur = self.blocks[cur].lru_next;
        }

        None
    }

    /// Evict a clean resident block (`on_disk == true`), immediately releasing its RAM budget.
    fn evict_clean_resident(&mut self, id: usize, budget: &CauldrunMemoryBudget) {
        self.lru_remove(id);
        let byte_len = self.blocks[id].byte_len as u64;
        self.blocks[id].state = BlockState::OnDisk;
        self.evictions += 1;
        budget.release_raw(byte_len);
    }

    /// Evict a completed prefetch block (`Ready`), immediately releasing its RAM budget.
    fn evict_ready(&mut self, id: usize, budget: &CauldrunMemoryBudget) {
        self.lru_remove(id);
        let byte_len = self.blocks[id].byte_len as u64;
        self.blocks[id].state = BlockState::OnDisk;
        budget.release_raw(byte_len);
    }

    /// Dispatch an asynchronous block-aligned write for a dirty unpinned resident block.
    ///
    /// The block's RAM reservation remains held in `budget` until the background I/O thread
    /// finishes `write_all` and drops the byte vector.
    fn dispatch_dirty_eviction(
        &mut self,
        id: usize,
        cmd_tx: &mpsc::Sender<IoCommand>,
    ) -> Result<(), SolveError> {
        self.lru_remove(id);

        let byte_len = self.blocks[id].byte_len;
        let padded_len = align_up(byte_len, self.block_align_bytes)?;
        let aligned_offset = match self.blocks[id].disk_offset {
            Some(off) => off,
            None => {
                let off = self.next_disk_offset;
                self.next_disk_offset = self.next_disk_offset.saturating_add(padded_len as u64);
                self.blocks[id].disk_offset = Some(off);
                self.blocks[id].padded_len = padded_len;
                off
            }
        };

        let prev_state = std::mem::replace(&mut self.blocks[id].state, BlockState::Writing);
        let data_arc = match prev_state {
            BlockState::Resident { data, .. } => data,
            other => {
                self.blocks[id].state = other;
                return Err(SolveError::InvalidFactorization);
            }
        };

        let data = Arc::try_unwrap(data_arc).unwrap_or_else(|arc| (*arc).clone());
        self.evictions += 1;
        self.in_flight_writes += 1;

        cmd_tx
            .send(IoCommand::WriteBlock {
                id,
                aligned_offset,
                byte_len,
                padded_len,
                data,
            })
            .map_err(|_| SolveError::operator("out-of-core I/O worker channel disconnected"))?;

        Ok(())
    }
}

/// Block-aligned temporary NVMe scratch pager with overlapped asynchronous I/O, LRU cache
/// management, pinned-block refcounting, cooperative [`cauldrun_core::MemoryBudget`] enforcement,
/// and guaranteed scratch-file deletion on [`Drop`].
pub struct OocFactorStore {
    scratch_path: PathBuf,
    budget: Arc<CauldrunMemoryBudget>,
    shared: Arc<(Mutex<PagerInner>, Condvar)>,
    shutting_down: Arc<AtomicBool>,
    cmd_tx: mpsc::Sender<IoCommand>,
    worker: Option<JoinHandle<()>>,
    block_align_bytes: usize,
    prefetch_depth: usize,
}

impl std::fmt::Debug for OocFactorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OocFactorStore")
            .field("scratch_path", &self.scratch_path)
            .field("block_align_bytes", &self.block_align_bytes)
            .field("prefetch_depth", &self.prefetch_depth)
            .field("telemetry", &self.telemetry())
            .finish()
    }
}

impl OocFactorStore {
    /// Create a new [`OocFactorStore`] backed by a unique temporary file in
    /// `options.scratch_dir` (defaulting to `std::env::temp_dir()`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation, or
    /// [`SolveError::Operator`] if creating the scratch file or spawning the I/O worker fails.
    pub fn new(options: &OocOptions) -> Result<Self, SolveError> {
        Self::with_capacity(0, options)
    }

    /// Create a new [`OocFactorStore`] pre-sized for `num_blocks` factor blocks.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation, or
    /// [`SolveError::Operator`] if creating the scratch file or spawning the I/O worker fails.
    pub fn with_capacity(num_blocks: usize, options: &OocOptions) -> Result<Self, SolveError> {
        options.validate()?;

        let budget = match &options.shared_budget {
            Some(shared) => Arc::clone(shared),
            None => Arc::new(CauldrunMemoryBudget::new(options.ram_budget_bytes)),
        };

        let dir = options
            .scratch_dir
            .clone()
            .unwrap_or_else(std::env::temp_dir);
        let (scratch_path, file) = create_unique_scratch_file(&dir)?;

        let shared = Arc::new((
            Mutex::new(PagerInner::new(num_blocks, options.block_align_bytes)),
            Condvar::new(),
        ));
        let shutting_down = Arc::new(AtomicBool::new(false));
        let (cmd_tx, cmd_rx) = mpsc::channel::<IoCommand>();

        let worker_shared = Arc::clone(&shared);
        let worker_budget = Arc::clone(&budget);
        let worker_shutdown = Arc::clone(&shutting_down);
        let align = options.block_align_bytes;

        let worker = thread::Builder::new()
            .name("gemmstone-ooc-io".to_string())
            .spawn(move || {
                io_worker_loop(
                    file,
                    align,
                    cmd_rx,
                    worker_shared,
                    worker_budget,
                    worker_shutdown,
                );
            })
            .map_err(|err| {
                let _ = std::fs::remove_file(&scratch_path);
                SolveError::operator(format!("failed to spawn out-of-core I/O worker: {err}"))
            })?;

        Ok(Self {
            scratch_path,
            budget,
            shared,
            shutting_down,
            cmd_tx,
            worker: Some(worker),
            block_align_bytes: options.block_align_bytes,
            prefetch_depth: options.prefetch_depth,
        })
    }

    /// Path to the active temporary scratch file on disk (deleted automatically on [`Drop`]).
    #[inline]
    pub fn scratch_path(&self) -> &Path {
        &self.scratch_path
    }

    /// Shared cooperative [`cauldrun_core::MemoryBudget`] governing this store.
    #[inline]
    pub fn budget(&self) -> &Arc<CauldrunMemoryBudget> {
        &self.budget
    }

    /// Configured NVMe disk block alignment in bytes.
    #[inline]
    pub fn block_align_bytes(&self) -> usize {
        self.block_align_bytes
    }

    /// Configured asynchronous lookahead prefetch depth.
    #[inline]
    pub fn prefetch_depth(&self) -> usize {
        self.prefetch_depth
    }

    /// Capture a consistent snapshot of memory, disk, eviction, and prefetch telemetry.
    pub fn telemetry(&self) -> OocTelemetry {
        let (lock, _) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        OocTelemetry {
            budget_bytes: self.budget.limit_bytes(),
            peak_resident_bytes: self.budget.peak_bytes(),
            total_factor_bytes: inner.total_factor_bytes,
            disk_file_bytes: inner.next_disk_offset,
            bytes_written_disk: inner.bytes_written_disk,
            bytes_read_disk: inner.bytes_read_disk,
            evictions: inner.evictions,
            reloads: inner.reloads,
            prefetches_issued: inner.prefetches_issued,
            prefetch_hits: inner.prefetch_hits,
            num_blocks: inner.num_blocks,
            immediate_async_evictions: inner.immediate_async_evictions,
            target_residency_hits: inner.target_residency_hits,
            recycled_slots: inner.recycled_slots,
        }
    }

    /// Reserve `bytes` of transient working RAM against this store's [`cauldrun_core::MemoryBudget`],
    /// evicting unpinned LRU factor blocks to aligned NVMe scratch if needed.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `bytes` exceeds the hard budget ceiling or
    /// cannot fit even after evicting all unpinned blocks, or [`SolveError::Operator`] on disk I/O
    /// failure.
    pub fn reserve_working_bytes(&self, bytes: u64) -> Result<BudgetGuard, SolveError> {
        if bytes == 0 {
            return Ok(BudgetGuard {
                budget: Arc::clone(&self.budget),
                bytes: 0,
            });
        }

        let limit = self.budget.limit_bytes();

        if bytes > limit {
            return Err(SolveError::InsufficientScratch {
                required_bytes: bytes.min(usize::MAX as u64) as usize,
                available_bytes: limit.min(usize::MAX as u64) as usize,
            });
        }

        let (lock, cvar) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let _inner = self.reserve_locked(inner, cvar, bytes, NONE)?;

        Ok(BudgetGuard {
            budget: Arc::clone(&self.budget),
            bytes,
        })
    }

    /// Append a new factor block to the end of the store and return its assigned block ID.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `data.len()` exceeds the available budget
    /// after evicting unpinned blocks, or [`SolveError::Operator`] on disk I/O failure.
    pub fn push_block(&self, data: Vec<u8>) -> Result<usize, SolveError> {
        let (lock, cvar) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let id = inner.blocks.len();
        self.store_block_locked(inner, cvar, id, data, None)?;
        Ok(id)
    }

    /// Store a completed factor block under explicit `id`, evicting LRU blocks to NVMe scratch
    /// whenever the [`cauldrun_core::MemoryBudget`] fills.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `data.len()` cannot fit within the RAM
    /// budget even after evicting all unpinned blocks, or [`SolveError::Operator`] on disk I/O
    /// failure.
    pub fn store_block(&self, id: usize, data: Vec<u8>) -> Result<(), SolveError> {
        let (lock, cvar) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        self.store_block_locked(inner, cvar, id, data, None)
    }

    /// Store a completed factor block under `id`, transferring an existing [`BudgetGuard`]'s
    /// reservation directly into the resident cache with zero peak double-counting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if any additional bytes needed beyond `guard`
    /// cannot fit within the RAM budget, or [`SolveError::Operator`] on disk I/O failure.
    pub fn store_block_with_guard(
        &self,
        id: usize,
        data: Vec<u8>,
        guard: BudgetGuard,
    ) -> Result<(), SolveError> {
        let (lock, cvar) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        self.store_block_locked(inner, cvar, id, data, Some(guard))
    }

    /// Store a finished source-`cblk` block under `id` (transferring `guard` with zero peak
    /// double-counting) and immediately begin overlapped asynchronous NVMe eviction whenever RAM
    /// headroom warrants, keeping hot target-`cblk` buffers resident.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if additional bytes beyond `guard` cannot fit
    /// within the RAM budget, or [`SolveError::Operator`] on disk I/O failure.
    pub fn store_block_and_evict_async(
        &self,
        id: usize,
        data: Vec<u8>,
        guard: BudgetGuard,
    ) -> Result<(), SolveError> {
        let is_nonempty = !data.is_empty();
        self.store_block_with_guard(id, data, guard)?;

        if is_nonempty {
            self.mark_block_final_consumed(id)?;
        }

        Ok(())
    }

    /// Append a write-once cold factor block (such as an `OocLu` `U` panel that is never read
    /// again during factorization) and immediately schedule overlapped asynchronous NVMe spill
    /// so it does not displace hot resident factor panels.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if `data.len()` exceeds available budget, or
    /// [`SolveError::Operator`] on disk I/O failure.
    pub fn push_block_cold_async(&self, data: Vec<u8>) -> Result<usize, SolveError> {
        let is_nonempty = !data.is_empty();
        let id = self.push_block(data)?;

        if is_nonempty {
            self.mark_block_final_consumed(id)?;
        }

        Ok(id)
    }

    /// Mark resident block `id` as finally consumed for the remainder of factorization:
    /// - If already clean on disk and unpinned, immediately drops its RAM buffer back to
    ///   [`cauldrun_core::MemoryBudget`].
    /// - If dirty and unpinned, immediately dispatches an overlapped background NVMe write
    ///   (or demotes `id` to the LRU eviction head if the async write queue is full).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] on disk I/O failure.
    pub fn mark_block_final_consumed(&self, id: usize) -> Result<(), SolveError> {
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        inner.check_io_error()?;

        if id >= inner.blocks.len() {
            return Ok(());
        }

        match inner.blocks[id].state {
            BlockState::Resident {
                pin_count: 0,
                on_disk: true,
                ..
            } => {
                inner.evict_clean_resident(id, &self.budget);
                inner.immediate_async_evictions += 1;
            }
            BlockState::Resident {
                pin_count: 0,
                on_disk: false,
                ..
            } => {
                if inner.in_flight_writes < MAX_IN_FLIGHT_WRITES {
                    inner.dispatch_dirty_eviction(id, &self.cmd_tx)?;
                    inner.immediate_async_evictions += 1;
                } else {
                    inner.lru_push_front(id);
                }
            }
            _ => {}
        }

        Ok(())
    }

    /// Record a target-`cblk` residency cache hit in [`OocTelemetry`].
    #[inline]
    pub fn record_target_residency_hit(&self) {
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        inner.target_residency_hits = inner.target_residency_hits.saturating_add(1);
    }

    /// Record an immediately recycled source-`cblk` working arena slot in [`OocTelemetry`].
    #[inline]
    pub fn record_recycled_slot(&self) {
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        inner.recycled_slots = inner.recycled_slots.saturating_add(1);
    }

    /// Non-blocking attempt to reserve `bytes` of transient working RAM without failing if
    /// eviction alone cannot free enough space (evicting unpinned store blocks first).
    pub(crate) fn try_reserve_working_bytes(
        &self,
        bytes: u64,
    ) -> Result<Option<BudgetGuard>, SolveError> {
        if bytes == 0 {
            return Ok(Some(BudgetGuard {
                budget: Arc::clone(&self.budget),
                bytes: 0,
            }));
        }

        if bytes > self.budget.limit_bytes() {
            return Ok(None);
        }

        let (lock, cvar) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            inner.check_io_error()?;

            if self.budget.try_reserve_raw(bytes).is_ok() {
                return Ok(Some(BudgetGuard {
                    budget: Arc::clone(&self.budget),
                    bytes,
                }));
            }

            if let Some(victim) = inner.find_lru_clean_resident(NONE) {
                inner.evict_clean_resident(victim, &self.budget);
                continue;
            }

            if inner.in_flight_writes < MAX_IN_FLIGHT_WRITES
                && let Some(dirty) = inner.find_lru_dirty_resident(NONE)
            {
                inner.dispatch_dirty_eviction(dirty, &self.cmd_tx)?;
                continue;
            }

            if let Some(ready) = inner.find_lru_ready(NONE) {
                inner.evict_ready(ready, &self.budget);
                continue;
            }

            if inner.in_flight_writes > 0 || inner.in_flight_reads > 0 {
                inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
                continue;
            }

            return Ok(None);
        }
    }

    /// Hint that block `id` will soon be pinned, asynchronously loading it from disk on the
    /// background I/O worker if it is currently evicted and RAM headroom permits.
    ///
    /// Best-effort: silently skips if `id` is already resident/in-flight or if evicting old
    /// unpinned resident blocks cannot free enough space immediately.
    pub fn prefetch_block(&self, id: usize) {
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        if inner.io_error.is_some() || id >= inner.blocks.len() {
            return;
        }

        if !matches!(inner.blocks[id].state, BlockState::OnDisk) {
            return;
        }

        let byte_len = inner.blocks[id].byte_len;
        let Some(aligned_offset) = inner.blocks[id].disk_offset else {
            return;
        };

        if byte_len == 0 {
            return;
        }

        let need = byte_len as u64;

        // Free already-persisted old resident blocks to make room for upcoming prefetches
        // without ever blocking the compute thread or evicting other unconsumed prefetches.
        while self.budget.try_reserve_raw(need).is_err() {
            if let Some(victim) = inner.find_lru_clean_resident(id) {
                inner.evict_clean_resident(victim, &self.budget);
            } else {
                // Proactively start writing one old dirty resident block so future prefetches
                // find clean/free headroom, then return without stalling compute.
                if inner.in_flight_writes < MAX_IN_FLIGHT_WRITES
                    && let Some(dirty) = inner.find_lru_dirty_resident(id)
                {
                    let _ = inner.dispatch_dirty_eviction(dirty, &self.cmd_tx);
                }

                return;
            }
        }

        inner.blocks[id].state = BlockState::Loading { prefetched: true };
        inner.in_flight_reads += 1;
        inner.prefetches_issued += 1;

        if self
            .cmd_tx
            .send(IoCommand::ReadBlock {
                id,
                aligned_offset,
                byte_len,
            })
            .is_err()
        {
            inner.blocks[id].state = BlockState::OnDisk;
            inner.in_flight_reads = inner.in_flight_reads.saturating_sub(1);
            self.budget.release_raw(need);
        }
    }

    /// Pin factor block `id` in RAM and return an RAII [`PinnedBlock`] handle.
    ///
    /// Reloads the block from aligned NVMe scratch if evicted (reusing any completed or in-flight
    /// prefetch automatically).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `id` has never been stored,
    /// [`SolveError::InsufficientScratch`] if reloading `id` exceeds the RAM budget even after
    /// evicting all unpinned blocks, or [`SolveError::Operator`] on disk I/O failure.
    pub fn pin_block(&self, id: usize) -> Result<PinnedBlock<'_>, SolveError> {
        let (lock, cvar) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            inner.check_io_error()?;

            if id >= inner.blocks.len() {
                return Err(SolveError::InvalidFactorization);
            }

            match &mut inner.blocks[id].state {
                BlockState::Empty => return Err(SolveError::InvalidFactorization),
                BlockState::Resident {
                    data, pin_count, ..
                } => {
                    *pin_count += 1;
                    let arc = Arc::clone(data);
                    inner.lru_push_back(id);

                    return Ok(PinnedBlock {
                        store: self,
                        id,
                        data: arc,
                    });
                }
                BlockState::Ready { .. } => {
                    let prev = std::mem::replace(&mut inner.blocks[id].state, BlockState::OnDisk);
                    let BlockState::Ready { data, prefetched } = prev else {
                        unreachable!();
                    };

                    if prefetched {
                        inner.prefetch_hits += 1;
                    }

                    inner.reloads += 1;
                    let arc = Arc::clone(&data);
                    inner.blocks[id].state = BlockState::Resident {
                        data,
                        pin_count: 1,
                        on_disk: true,
                    };
                    inner.lru_push_back(id);

                    return Ok(PinnedBlock {
                        store: self,
                        id,
                        data: arc,
                    });
                }
                BlockState::Writing | BlockState::Loading { .. } => {
                    inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
                BlockState::OnDisk => {
                    let byte_len = inner.blocks[id].byte_len;
                    let Some(aligned_offset) = inner.blocks[id].disk_offset else {
                        return Err(SolveError::InvalidFactorization);
                    };

                    if byte_len == 0 {
                        let arc = Arc::new(Vec::new());
                        inner.blocks[id].state = BlockState::Resident {
                            data: Arc::clone(&arc),
                            pin_count: 1,
                            on_disk: true,
                        };
                        inner.lru_push_back(id);

                        return Ok(PinnedBlock {
                            store: self,
                            id,
                            data: arc,
                        });
                    }

                    inner = self.reserve_locked(inner, cvar, byte_len as u64, id)?;

                    // Re-verify state after potential condvar waits in `reserve_locked`.
                    if !matches!(inner.blocks[id].state, BlockState::OnDisk) {
                        self.budget.release_raw(byte_len as u64);
                        continue;
                    }

                    inner.blocks[id].state = BlockState::Loading { prefetched: false };
                    inner.in_flight_reads += 1;

                    if self
                        .cmd_tx
                        .send(IoCommand::ReadBlock {
                            id,
                            aligned_offset,
                            byte_len,
                        })
                        .is_err()
                    {
                        inner.blocks[id].state = BlockState::OnDisk;
                        inner.in_flight_reads = inner.in_flight_reads.saturating_sub(1);
                        self.budget.release_raw(byte_len as u64);
                        return Err(SolveError::operator(
                            "out-of-core I/O worker channel disconnected",
                        ));
                    }

                    inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Flush all pending asynchronous I/O commands on the background worker.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] if the background I/O worker encountered a disk error or
    /// disconnected unexpectedly.
    pub fn flush(&self) -> Result<(), SolveError> {
        let (tx, rx) = mpsc::sync_channel(1);

        self.cmd_tx
            .send(IoCommand::Flush(tx))
            .map_err(|_| SolveError::operator("out-of-core I/O worker channel disconnected"))?;

        rx.recv()
            .map_err(|_| SolveError::operator("out-of-core I/O worker terminated during flush"))?;

        let (lock, _) = &*self.shared;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        inner.check_io_error()
    }

    /// Evict all currently unpinned resident and prefetched blocks to aligned NVMe scratch,
    /// freeing their RAM reservations back to [`cauldrun_core::MemoryBudget`].
    ///
    /// Useful when sharing one cooperative [`cauldrun_core::MemoryBudget`] across multiple
    /// out-of-core solvers and spilling an idle solver's cache before factoring another matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Operator`] on disk I/O failure.
    pub fn evict_unpinned(&self) -> Result<(), SolveError> {
        let (lock, cvar) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        loop {
            inner.check_io_error()?;

            if let Some(clean) = inner.find_lru_clean_resident(NONE) {
                inner.evict_clean_resident(clean, &self.budget);
                continue;
            }

            if let Some(ready) = inner.find_lru_ready(NONE) {
                inner.evict_ready(ready, &self.budget);
                continue;
            }

            if let Some(dirty) = inner.find_lru_dirty_resident(NONE) {
                if inner.in_flight_writes < MAX_IN_FLIGHT_WRITES {
                    inner.dispatch_dirty_eviction(dirty, &self.cmd_tx)?;
                } else {
                    inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
                }
                continue;
            }

            if inner.in_flight_writes > 0 || inner.in_flight_reads > 0 {
                inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
                continue;
            }

            break;
        }

        Ok(())
    }

    fn unpin_block(&self, id: usize) {
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        if id >= inner.blocks.len() {
            return;
        }

        if let BlockState::Resident { pin_count, .. } = &mut inner.blocks[id].state {
            *pin_count = pin_count.saturating_sub(1);
            inner.lru_push_back(id);
        }
    }

    fn reserve_locked<'a>(
        &self,
        mut inner: std::sync::MutexGuard<'a, PagerInner>,
        cvar: &Condvar,
        bytes: u64,
        exclude_id: usize,
    ) -> Result<std::sync::MutexGuard<'a, PagerInner>, SolveError> {
        if bytes == 0 {
            return Ok(inner);
        }

        let limit = self.budget.limit_bytes();

        if bytes > limit {
            return Err(SolveError::InsufficientScratch {
                required_bytes: bytes.min(usize::MAX as u64) as usize,
                available_bytes: limit.min(usize::MAX as u64) as usize,
            });
        }

        loop {
            inner.check_io_error()?;

            if self.budget.try_reserve_raw(bytes).is_ok() {
                return Ok(inner);
            }

            // 1. Instantly free already-persisted resident blocks (zero disk I/O).
            if let Some(victim) = inner.find_lru_clean_resident(exclude_id) {
                inner.evict_clean_resident(victim, &self.budget);
                continue;
            }

            // 2. Pipeline dirty resident evictions to the background I/O worker.
            if inner.in_flight_writes < MAX_IN_FLIGHT_WRITES
                && let Some(dirty) = inner.find_lru_dirty_resident(exclude_id)
            {
                inner.dispatch_dirty_eviction(dirty, &self.cmd_tx)?;
                continue;
            }

            // 3. Drop unconsumed prefetched blocks (already on disk) if still short.
            if let Some(ready) = inner.find_lru_ready(exclude_id) {
                inner.evict_ready(ready, &self.budget);
                continue;
            }

            // 4. Wait for in-flight writes (which release RAM on completion) or in-flight reads
            //    (which transition to `Ready` and can then be dropped).
            if inner.in_flight_writes > 0 || inner.in_flight_reads > 0 {
                inner = cvar.wait(inner).unwrap_or_else(|e| e.into_inner());
            } else {
                return Err(SolveError::InsufficientScratch {
                    required_bytes: bytes.min(usize::MAX as u64) as usize,
                    available_bytes: self.budget.available_bytes().min(usize::MAX as u64) as usize,
                });
            }
        }
    }

    fn store_block_locked<'a>(
        &self,
        mut inner: std::sync::MutexGuard<'a, PagerInner>,
        cvar: &Condvar,
        id: usize,
        data: Vec<u8>,
        guard: Option<BudgetGuard>,
    ) -> Result<(), SolveError> {
        inner.check_io_error()?;
        inner.ensure_slot(id);

        let byte_len = data.len();
        let need_bytes = byte_len as u64;

        // Reconcile optional transferred `BudgetGuard` with exact `need_bytes`.
        match guard {
            Some(g) => {
                let held = g.bytes();

                if need_bytes > held {
                    let delta = need_bytes - held;
                    inner = self.reserve_locked(inner, cvar, delta, id)?;
                    let _ = g.disarm();
                } else if need_bytes < held {
                    let excess = held - need_bytes;
                    let _ = g.disarm();
                    self.budget.release_raw(excess);
                } else {
                    let _ = g.disarm();
                }
            }
            None => {
                inner = self.reserve_locked(inner, cvar, need_bytes, id)?;
            }
        }

        // Release any previous entry stored at `id`.
        let was_empty = matches!(inner.blocks[id].state, BlockState::Empty);

        if !was_empty {
            inner.lru_remove(id);
            let old_len = inner.blocks[id].byte_len as u64;

            if matches!(
                inner.blocks[id].state,
                BlockState::Resident { .. } | BlockState::Ready { .. }
            ) {
                self.budget.release_raw(old_len);
            }

            inner.total_factor_bytes = inner.total_factor_bytes.saturating_sub(old_len);
        } else {
            inner.num_blocks += 1;
        }

        inner.blocks[id].byte_len = byte_len;
        inner.blocks[id].padded_len = 0;
        inner.blocks[id].disk_offset = None;
        inner.blocks[id].state = BlockState::Resident {
            data: Arc::new(data),
            pin_count: 0,
            on_disk: byte_len == 0,
        };
        inner.total_factor_bytes = inner.total_factor_bytes.saturating_add(need_bytes);
        inner.lru_push_back(id);

        // Proactive overlapped async eviction once RAM usage crosses 75% of budget so writes
        // complete in the background before subsequent panels stall waiting for headroom.
        let high_water = (self.budget.limit_bytes() * 3) / 4;

        if self.budget.used_bytes() > high_water && inner.in_flight_writes < 2 {
            if let Some(clean) = inner.find_lru_clean_resident(id) {
                inner.evict_clean_resident(clean, &self.budget);
            } else if let Some(dirty) = inner.find_lru_dirty_resident(id) {
                inner.dispatch_dirty_eviction(dirty, &self.cmd_tx)?;
            }
        }

        Ok(())
    }
}

impl Drop for OocFactorStore {
    fn drop(&mut self) {
        self.shutting_down.store(true, AtomicOrdering::Release);
        let _ = self.cmd_tx.send(IoCommand::Shutdown);

        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }

        // Release every remaining resident or prefetched RAM reservation from `MemoryBudget`.
        let (lock, _) = &*self.shared;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

        for blk in &mut inner.blocks {
            let state = std::mem::replace(&mut blk.state, BlockState::Empty);

            if matches!(
                state,
                BlockState::Resident { .. }
                    | BlockState::Ready { .. }
                    | BlockState::Writing
                    | BlockState::Loading { .. }
            ) {
                self.budget.release_raw(blk.byte_len as u64);
            }
        }

        drop(inner);

        let _ = std::fs::remove_file(&self.scratch_path);
    }
}

pub(crate) fn create_unique_scratch_file(dir: &Path) -> Result<(PathBuf, File), SolveError> {
    let pid = std::process::id();

    for _ in 0..1024 {
        let seq = SCRATCH_FILE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        let path = dir.join(format!("gemmstone_ooc_{pid}_{seq}.bin"));

        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(SolveError::operator(format!(
                    "failed to create out-of-core scratch file {}: {err}",
                    path.display()
                )));
            }
        }
    }

    Err(SolveError::operator(format!(
        "failed to allocate unique out-of-core scratch file in {}",
        dir.display()
    )))
}

fn io_worker_loop(
    mut file: File,
    block_align_bytes: usize,
    cmd_rx: mpsc::Receiver<IoCommand>,
    shared: Arc<(Mutex<PagerInner>, Condvar)>,
    budget: Arc<CauldrunMemoryBudget>,
    shutting_down: Arc<AtomicBool>,
) {
    let zero_pad = vec![0u8; block_align_bytes];
    let (lock, cvar) = &*shared;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            IoCommand::WriteBlock {
                id,
                aligned_offset,
                byte_len,
                padded_len,
                data,
            } => {
                if shutting_down.load(AtomicOrdering::Acquire) {
                    drop(data);
                    budget.release_raw(byte_len as u64);

                    let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
                    inner.blocks[id].state = BlockState::Empty;
                    inner.in_flight_writes = inner.in_flight_writes.saturating_sub(1);
                    cvar.notify_all();
                    continue;
                }

                let write_res = (|| -> std::io::Result<()> {
                    file.seek(SeekFrom::Start(aligned_offset))?;
                    file.write_all(&data)?;

                    let pad = padded_len.saturating_sub(byte_len);

                    if pad > 0 {
                        file.write_all(&zero_pad[..pad])?;
                    }

                    Ok(())
                })();

                // Drop the serialized buffer BEFORE releasing its budget bytes so live memory
                // never exceeds `MemoryBudget::limit_bytes()`.
                drop(data);
                budget.release_raw(byte_len as u64);

                let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

                match write_res {
                    Ok(()) => {
                        inner.blocks[id].state = BlockState::OnDisk;
                        inner.bytes_written_disk =
                            inner.bytes_written_disk.saturating_add(padded_len as u64);
                    }
                    Err(err) => {
                        inner.blocks[id].state = BlockState::OnDisk;

                        if inner.io_error.is_none() {
                            inner.io_error =
                                Some(format!("out-of-core scratch write failed: {err}"));
                        }
                    }
                }

                inner.in_flight_writes = inner.in_flight_writes.saturating_sub(1);
                cvar.notify_all();
            }
            IoCommand::ReadBlock {
                id,
                aligned_offset,
                byte_len,
            } => {
                if shutting_down.load(AtomicOrdering::Acquire) {
                    budget.release_raw(byte_len as u64);

                    let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
                    inner.blocks[id].state = BlockState::OnDisk;
                    inner.in_flight_reads = inner.in_flight_reads.saturating_sub(1);
                    cvar.notify_all();
                    continue;
                }

                let mut buf = vec![0u8; byte_len];
                let read_res = (|| -> std::io::Result<()> {
                    file.seek(SeekFrom::Start(aligned_offset))?;
                    file.read_exact(&mut buf)?;
                    Ok(())
                })();

                let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());

                let prefetched = match inner.blocks[id].state {
                    BlockState::Loading { prefetched } => prefetched,
                    _ => false,
                };

                match read_res {
                    Ok(()) => {
                        inner.bytes_read_disk =
                            inner.bytes_read_disk.saturating_add(byte_len as u64);
                        inner.blocks[id].state = BlockState::Ready {
                            data: Arc::new(buf),
                            prefetched,
                        };
                        inner.lru_push_back(id);
                    }
                    Err(err) => {
                        drop(buf);
                        budget.release_raw(byte_len as u64);
                        inner.blocks[id].state = BlockState::OnDisk;

                        if inner.io_error.is_none() {
                            inner.io_error =
                                Some(format!("out-of-core scratch read failed: {err}"));
                        }
                    }
                }

                inner.in_flight_reads = inner.in_flight_reads.saturating_sub(1);
                cvar.notify_all();
            }
            IoCommand::Flush(reply) => {
                let _ = file.flush();
                let _ = reply.send(());
            }
            IoCommand::Shutdown => break,
        }
    }
}
