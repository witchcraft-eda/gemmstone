//! Zero-copy `mmap`-backed disk cache ([`SymbolicLuDiskCache`]) for [`SymbolicLu`] analyses
//! powered by [`cauldrun_scheduler::MmapDiskCache`] under [`CACHE_NS_SYMBOLIC_LU`].
//!
//! Keys every cached symbolic analysis by the canonical SHA-256 digest of its compressed sparsity
//! pattern (`major`, dimensions, lane pointers, minor indices), [`SymbolicLuOptions`], and
//! executor supernode width combined with [`HostFingerprint`]. On cache hit, the validated
//! read-only `mmap` payload decodes directly into a [`SymbolicLu`] without re-running BTF,
//! fill-reducing orderings (`AMD` / `COLAMD` / `MultilevelNd`), or elimination-tree scheduling.
#![forbid(unsafe_code)]

use std::sync::Arc;

use cauldrun_core::Sha256;
use cauldrun_scheduler::{
    CACHE_NS_SYMBOLIC_LU, HostFingerprint, MmapCacheConfig, MmapCacheError, MmapCacheStats,
    MmapDiskCache, detect_host_fingerprint,
};
use gemmstone_core::{Executor, KernelThresholds, SolveError, StructureError};

use super::etree::{BlockSymbolic, LuEtreeParallelPlan, LuEtreeTask};
use super::{EquilibrationScales, SymbolicLu};
use crate::compressed::{CompressedPattern, Major};
use crate::index::SparseIndex;
use crate::lu::{Ordering, SymbolicLuOptions};

const SYMBOLIC_LU_CACHE_MAGIC: [u8; 8] = *b"GSYMLU01";
const SYMBOLIC_LU_CACHE_VERSION: u32 = 1;

const BLOCK_TAG_SINGLETON: u8 = 0;
const BLOCK_TAG_GENERAL: u8 = 1;

const ETREE_TASK_SEQ: u8 = 0;
const ETREE_TASK_FORK: u8 = 1;

#[inline]
fn encode_major(major: Major) -> u8 {
    match major {
        Major::Col => 0,
        Major::Row => 1,
    }
}

#[inline]
fn decode_major(tag: u8) -> Result<Major, SolveError> {
    match tag {
        0 => Ok(Major::Col),
        1 => Ok(Major::Row),
        _ => Err(SolveError::InvalidFactorization),
    }
}

#[inline]
fn encode_ordering(ordering: Ordering) -> u8 {
    match ordering {
        Ordering::Natural => 0,
        Ordering::Amd => 1,
        Ordering::Colamd => 2,
        Ordering::Rcm => 3,
        Ordering::NestedDissection => 4,
        Ordering::MultilevelNd => 5,
        Ordering::Markowitz => 6,
    }
}

#[inline]
fn decode_ordering(tag: u8) -> Result<Ordering, SolveError> {
    match tag {
        0 => Ok(Ordering::Natural),
        1 => Ok(Ordering::Amd),
        2 => Ok(Ordering::Colamd),
        3 => Ok(Ordering::Rcm),
        4 => Ok(Ordering::NestedDissection),
        5 => Ok(Ordering::MultilevelNd),
        6 => Ok(Ordering::Markowitz),
        _ => Err(SolveError::InvalidFactorization),
    }
}

struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_usize_slice(&mut self, slice: &[usize]) {
        self.write_usize(slice.len());

        for &v in slice {
            self.write_usize(v);
        }
    }

    fn write_index_slice<I: SparseIndex>(&mut self, slice: &[I]) {
        self.write_usize(slice.len());

        for &v in slice {
            self.write_usize(v.to_usize());
        }
    }

    fn write_f64_slice(&mut self, slice: &[f64]) {
        self.write_usize(slice.len());

        for &v in slice {
            self.write_u64(v.to_bits());
        }
    }
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], SolveError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(SolveError::InvalidFactorization)?;

        if end > self.bytes.len() {
            return Err(SolveError::InvalidFactorization);
        }

        let mut out = [0u8; N];
        out.copy_from_slice(&self.bytes[self.pos..end]);
        self.pos = end;

        Ok(out)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, SolveError> {
        Ok(self.read_exact::<1>()?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, SolveError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SolveError::InvalidFactorization),
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, SolveError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, SolveError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    #[inline]
    fn read_usize(&mut self) -> Result<usize, SolveError> {
        usize::try_from(self.read_u64()?).map_err(|_| SolveError::InvalidFactorization)
    }

    fn read_usize_vec(&mut self) -> Result<Vec<usize>, SolveError> {
        let len = self.read_usize()?;
        let need_bytes = len.checked_mul(8).ok_or(SolveError::InvalidFactorization)?;

        if need_bytes > self.remaining() {
            return Err(SolveError::InvalidFactorization);
        }

        let mut out = Vec::with_capacity(len);

        for _ in 0..len {
            out.push(self.read_usize()?);
        }

        Ok(out)
    }

    fn read_index_vec<I: SparseIndex>(&mut self) -> Result<Vec<I>, SolveError> {
        let len = self.read_usize()?;
        let need_bytes = len.checked_mul(8).ok_or(SolveError::InvalidFactorization)?;

        if need_bytes > self.remaining() {
            return Err(SolveError::InvalidFactorization);
        }

        let mut out = Vec::with_capacity(len);

        for _ in 0..len {
            let raw = self.read_usize()?;
            let idx = I::try_from_usize(raw).ok_or(StructureError::IndexOverflow)?;
            out.push(idx);
        }

        Ok(out)
    }

    fn read_f64_vec(&mut self) -> Result<Vec<f64>, SolveError> {
        let len = self.read_usize()?;
        let need_bytes = len.checked_mul(8).ok_or(SolveError::InvalidFactorization)?;

        if need_bytes > self.remaining() {
            return Err(SolveError::InvalidFactorization);
        }

        let mut out = Vec::with_capacity(len);

        for _ in 0..len {
            let v = f64::from_bits(self.read_u64()?);

            if !v.is_finite() {
                return Err(SolveError::InvalidFactorization);
            }

            out.push(v);
        }

        Ok(out)
    }
}

impl<I: SparseIndex> SymbolicLu<I> {
    /// Compute the deterministic 32-byte SHA-256 content digest identifying `pattern`, `options`,
    /// and the active executor's supernode panel threshold for [`SymbolicLuDiskCache`].
    pub fn cache_key_digest(
        pattern: &CompressedPattern<I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
    ) -> [u8; 32] {
        let supernode_min_cols = KernelThresholds::for_executor(exec).supernode_min_cols as u64;

        let mut hasher = Sha256::new();
        hasher.update_len_prefixed(b"gemmstone.symbolic_lu.pattern.v1");
        hasher.update(&[
            encode_major(pattern.major()),
            encode_ordering(options.ordering),
            u8::from(options.use_btf),
        ]);
        hasher.update(&(pattern.nrows() as u64).to_le_bytes());
        hasher.update(&(pattern.ncols() as u64).to_le_bytes());
        hasher.update(&(pattern.nnz() as u64).to_le_bytes());
        hasher.update(&supernode_min_cols.to_le_bytes());

        for &p in pattern.ptrs() {
            hasher.update(&(p.to_usize() as u64).to_le_bytes());
        }

        for &idx in pattern.indices() {
            hasher.update(&(idx.to_usize() as u64).to_le_bytes());
        }

        hasher.finalize()
    }

    /// Serialize this [`SymbolicLu`] into a deterministic, self-contained little-endian binary
    /// payload suitable for persistence inside [`MmapDiskCache`].
    pub fn to_cache_bytes(&self) -> Vec<u8> {
        let est_cap = 256
            + self.n.saturating_mul(48)
            + self.nnz.saturating_mul(24)
            + self.blocks.len().saturating_mul(64);
        let mut w = ByteWriter::with_capacity(est_cap);

        w.buf.extend_from_slice(&SYMBOLIC_LU_CACHE_MAGIC);
        w.write_u32(SYMBOLIC_LU_CACHE_VERSION);

        w.write_usize(self.n);
        w.write_usize(self.nnz);
        w.write_u8(encode_ordering(self.ordering));
        w.write_bool(self.use_btf);
        w.write_usize(self.structural_rank);
        w.write_usize(self.num_singletons);
        w.write_usize(self.pinned_prefix_len);
        w.write_usize(self.max_block_size);
        w.write_usize(self.max_panel_block);
        w.write_usize(self.num_supernodes);
        w.write_usize(self.max_supernode_width);
        w.write_bool(self.has_etree_parallelism);

        // Coordinates pattern.
        w.write_u8(encode_major(self.coordinates.major()));
        w.write_usize(self.coordinates.nrows());
        w.write_usize(self.coordinates.ncols());
        w.write_index_slice(self.coordinates.ptrs());
        w.write_index_slice(self.coordinates.indices());

        // Permutations & block layout.
        w.write_usize_slice(&self.unmatched_rows);
        w.write_usize_slice(&self.unmatched_cols);
        w.write_usize_slice(&self.row_perm);
        w.write_index_slice(&self.col_perm);
        w.write_index_slice(&self.inv_col_perm);
        w.write_usize_slice(&self.block_offsets);

        // Per-block symbolic structures.
        w.write_usize(self.blocks.len());

        for block in self.blocks.iter() {
            match block {
                BlockSymbolic::Singleton { offset, diag_src } => {
                    w.write_u8(BLOCK_TAG_SINGLETON);
                    w.write_usize(*offset);

                    match diag_src {
                        Some(pos) => {
                            w.write_bool(true);
                            w.write_usize(*pos);
                        }
                        None => w.write_bool(false),
                    }
                }
                BlockSymbolic::Block {
                    offset,
                    size,
                    col_ptrs,
                    local_rows,
                    src_indices,
                    supernodes,
                    etree_plan,
                    est_nnz,
                } => {
                    w.write_u8(BLOCK_TAG_GENERAL);
                    w.write_usize(*offset);
                    w.write_usize(*size);
                    w.write_usize_slice(col_ptrs);
                    w.write_index_slice(local_rows);
                    w.write_usize_slice(src_indices);

                    w.write_usize(supernodes.len());

                    for &(s0, s1) in supernodes {
                        w.write_usize(s0);
                        w.write_usize(s1);
                    }

                    w.write_usize(etree_plan.nodes.len());

                    for &task in &etree_plan.nodes {
                        match task {
                            LuEtreeTask::Seq { start, end } => {
                                w.write_u8(ETREE_TASK_SEQ);
                                w.write_usize(start);
                                w.write_usize(end);
                            }
                            LuEtreeTask::Fork {
                                left,
                                right,
                                start,
                                mid,
                                sep,
                                end,
                            } => {
                                w.write_u8(ETREE_TASK_FORK);
                                w.write_usize(left);
                                w.write_usize(right);
                                w.write_usize(start);
                                w.write_usize(mid);
                                w.write_usize(sep);
                                w.write_usize(end);
                            }
                        }
                    }

                    w.write_usize(*est_nnz);
                }
            }
        }

        // Upper off-diagonal entries.
        w.write_usize_slice(&self.off_ptrs);
        w.write_index_slice(&self.off_rows);
        w.write_usize_slice(&self.off_src_indices);

        // Optional MC64 dual equilibration scales.
        match &self.mc64_scales {
            Some((row_scale, col_scale)) => {
                w.write_bool(true);
                w.write_f64_slice(row_scale);
                w.write_f64_slice(col_scale);
            }
            None => w.write_bool(false),
        }

        w.buf
    }

    /// Deserialize and strictly validate a [`SymbolicLu`] payload previously encoded by
    /// [`Self::to_cache_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `bytes` has an invalid magic/version, is
    /// truncated, contains trailing bytes, or violates any structural invariant, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if decoded indices
    /// exceed the range of `I`.
    pub fn from_cache_bytes(bytes: &[u8]) -> Result<Self, SolveError> {
        let mut r = ByteReader::new(bytes);

        let magic = r.read_exact::<8>()?;

        if magic != SYMBOLIC_LU_CACHE_MAGIC {
            return Err(SolveError::InvalidFactorization);
        }

        let version = r.read_u32()?;

        if version != SYMBOLIC_LU_CACHE_VERSION {
            return Err(SolveError::InvalidFactorization);
        }

        let n = r.read_usize()?;
        let nnz = r.read_usize()?;
        let ordering = decode_ordering(r.read_u8()?)?;
        let use_btf = r.read_bool()?;
        let structural_rank = r.read_usize()?;
        let num_singletons = r.read_usize()?;
        let pinned_prefix_len = r.read_usize()?;
        let max_block_size = r.read_usize()?;
        let max_panel_block = r.read_usize()?;
        let num_supernodes = r.read_usize()?;
        let max_supernode_width = r.read_usize()?;
        let has_etree_parallelism = r.read_bool()?;

        if structural_rank > n || pinned_prefix_len > n {
            return Err(SolveError::InvalidFactorization);
        }

        let major = decode_major(r.read_u8()?)?;
        let coord_nrows = r.read_usize()?;
        let coord_ncols = r.read_usize()?;
        let coord_ptrs = r.read_index_vec::<I>()?;
        let coord_indices = r.read_index_vec::<I>()?;

        if coord_nrows != n || coord_ncols != n || coord_indices.len() != nnz {
            return Err(SolveError::InvalidFactorization);
        }

        let coordinates =
            CompressedPattern::new(major, coord_nrows, coord_ncols, coord_ptrs, coord_indices)?;

        let unmatched_rows = r.read_usize_vec()?;
        let unmatched_cols = r.read_usize_vec()?;
        let row_perm = r.read_usize_vec()?;
        let col_perm = r.read_index_vec::<I>()?;
        let inv_col_perm = r.read_index_vec::<I>()?;
        let block_offsets = r.read_usize_vec()?;

        if row_perm.len() != n || col_perm.len() != n || inv_col_perm.len() != n {
            return Err(SolveError::InvalidFactorization);
        }

        validate_permutation(&row_perm, n)?;
        validate_index_permutation(&col_perm, &inv_col_perm, n)?;

        if unmatched_rows.iter().any(|&idx| idx >= n) || unmatched_cols.iter().any(|&idx| idx >= n)
        {
            return Err(SolveError::InvalidFactorization);
        }

        let num_blocks = r.read_usize()?;

        if block_offsets.len() != num_blocks.saturating_add(1)
            || block_offsets[0] != 0
            || block_offsets[num_blocks] != n
        {
            return Err(SolveError::InvalidFactorization);
        }

        let mut blocks = Vec::with_capacity(num_blocks);

        for b in 0..num_blocks {
            let expected_start = block_offsets[b];
            let expected_end = block_offsets[b + 1];

            if expected_end < expected_start || expected_end > n {
                return Err(SolveError::InvalidFactorization);
            }

            let expected_size = expected_end - expected_start;
            let tag = r.read_u8()?;

            match tag {
                BLOCK_TAG_SINGLETON => {
                    let offset = r.read_usize()?;
                    let has_diag = r.read_bool()?;
                    let diag_src = if has_diag {
                        let pos = r.read_usize()?;

                        if pos >= nnz {
                            return Err(SolveError::InvalidFactorization);
                        }

                        Some(pos)
                    } else {
                        None
                    };

                    if expected_size != 1 || offset != expected_start {
                        return Err(SolveError::InvalidFactorization);
                    }

                    blocks.push(BlockSymbolic::Singleton { offset, diag_src });
                }
                BLOCK_TAG_GENERAL => {
                    let offset = r.read_usize()?;
                    let size = r.read_usize()?;
                    let col_ptrs = r.read_usize_vec()?;
                    let local_rows = r.read_index_vec::<I>()?;
                    let src_indices = r.read_usize_vec()?;

                    if offset != expected_start
                        || size != expected_size
                        || size < 2
                        || col_ptrs.len() != size + 1
                        || col_ptrs[0] != 0
                        || col_ptrs[size] != local_rows.len()
                        || local_rows.len() != src_indices.len()
                        || !col_ptrs.is_sorted()
                    {
                        return Err(SolveError::InvalidFactorization);
                    }

                    if local_rows.iter().any(|r_i| r_i.to_usize() >= size)
                        || src_indices.iter().any(|&src| src >= nnz)
                    {
                        return Err(SolveError::InvalidFactorization);
                    }

                    let sn_len = r.read_usize()?;
                    let need_sn_bytes = sn_len
                        .checked_mul(16)
                        .ok_or(SolveError::InvalidFactorization)?;

                    if need_sn_bytes > r.remaining() {
                        return Err(SolveError::InvalidFactorization);
                    }

                    let mut supernodes = Vec::with_capacity(sn_len);

                    for _ in 0..sn_len {
                        let s0 = r.read_usize()?;
                        let s1 = r.read_usize()?;

                        if s0 >= s1 || s1 > size {
                            return Err(SolveError::InvalidFactorization);
                        }

                        supernodes.push((s0, s1));
                    }

                    let node_len = r.read_usize()?;
                    let mut nodes = Vec::with_capacity(node_len);

                    for _ in 0..node_len {
                        match r.read_u8()? {
                            ETREE_TASK_SEQ => {
                                let start = r.read_usize()?;
                                let end = r.read_usize()?;

                                if start > end || end > size {
                                    return Err(SolveError::InvalidFactorization);
                                }

                                nodes.push(LuEtreeTask::Seq { start, end });
                            }
                            ETREE_TASK_FORK => {
                                let left = r.read_usize()?;
                                let right = r.read_usize()?;
                                let start = r.read_usize()?;
                                let mid = r.read_usize()?;
                                let sep = r.read_usize()?;
                                let end = r.read_usize()?;

                                if left >= node_len
                                    || right >= node_len
                                    || start > mid
                                    || mid > sep
                                    || sep > end
                                    || end > size
                                {
                                    return Err(SolveError::InvalidFactorization);
                                }

                                nodes.push(LuEtreeTask::Fork {
                                    left,
                                    right,
                                    start,
                                    mid,
                                    sep,
                                    end,
                                });
                            }
                            _ => return Err(SolveError::InvalidFactorization),
                        }
                    }

                    let est_nnz = r.read_usize()?;

                    blocks.push(BlockSymbolic::Block {
                        offset,
                        size,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        supernodes,
                        etree_plan: LuEtreeParallelPlan { nodes },
                        est_nnz,
                    });
                }
                _ => return Err(SolveError::InvalidFactorization),
            }
        }

        let off_ptrs = r.read_usize_vec()?;
        let off_rows = r.read_index_vec::<I>()?;
        let off_src_indices = r.read_usize_vec()?;

        if off_ptrs.len() != n + 1
            || off_ptrs[0] != 0
            || off_ptrs[n] != off_rows.len()
            || off_rows.len() != off_src_indices.len()
            || !off_ptrs.is_sorted()
            || off_rows.iter().any(|r_i| r_i.to_usize() >= n)
            || off_src_indices.iter().any(|&src| src >= nnz)
        {
            return Err(SolveError::InvalidFactorization);
        }

        let mc64_scales: Option<EquilibrationScales> = if r.read_bool()? {
            let row_scale = r.read_f64_vec()?;
            let col_scale = r.read_f64_vec()?;

            if row_scale.len() != n || col_scale.len() != n {
                return Err(SolveError::InvalidFactorization);
            }

            Some((row_scale.into(), col_scale.into()))
        } else {
            None
        };

        if r.remaining() != 0 {
            return Err(SolveError::InvalidFactorization);
        }

        Ok(Self {
            n,
            nnz,
            plan: Arc::new(()),
            coordinates,
            ordering,
            use_btf,
            structural_rank,
            num_singletons,
            pinned_prefix_len,
            unmatched_rows: unmatched_rows.into(),
            unmatched_cols: unmatched_cols.into(),
            row_perm: row_perm.into(),
            col_perm: col_perm.into(),
            inv_col_perm: inv_col_perm.into(),
            block_offsets: block_offsets.into(),
            max_block_size,
            max_panel_block,
            num_supernodes,
            max_supernode_width,
            has_etree_parallelism,
            blocks: blocks.into(),
            off_ptrs: off_ptrs.into(),
            off_rows: off_rows.into(),
            off_src_indices: off_src_indices.into(),
            mc64_scales,
        })
    }
}

fn validate_permutation(perm: &[usize], n: usize) -> Result<(), SolveError> {
    let mut seen = vec![false; n];

    for &idx in perm {
        if idx >= n || seen[idx] {
            return Err(SolveError::InvalidFactorization);
        }

        seen[idx] = true;
    }

    Ok(())
}

fn validate_index_permutation<I: SparseIndex>(
    perm: &[I],
    inv_perm: &[I],
    n: usize,
) -> Result<(), SolveError> {
    let mut seen = vec![false; n];

    for (k, &orig_i) in perm.iter().enumerate() {
        let orig = orig_i.to_usize();

        if orig >= n || seen[orig] || inv_perm[orig].to_usize() != k {
            return Err(SolveError::InvalidFactorization);
        }

        seen[orig] = true;
    }

    Ok(())
}

/// Content-addressed local disk cache for [`SymbolicLu`] analyses backed by
/// [`cauldrun_scheduler::MmapDiskCache`] under [`CACHE_NS_SYMBOLIC_LU`].
///
/// Keys each cached symbolic factorization by `(CACHE_NS_SYMBOLIC_LU, HostFingerprint,
/// pattern_sha256)` so repeat solves across processes reuse validated BTF, fill-reducing
/// permutations, and elimination-tree schedules directly from zero-copy `mmap` storage.
#[derive(Debug)]
pub struct SymbolicLuDiskCache {
    cache: MmapDiskCache,
    fingerprint: HostFingerprint,
}

impl SymbolicLuDiskCache {
    /// Open or create a [`SymbolicLuDiskCache`] using the live host CPU [`HostFingerprint`] from
    /// [`detect_host_fingerprint`].
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError`] if `config` is invalid or cache directory setup fails.
    pub fn open(config: MmapCacheConfig) -> Result<Self, MmapCacheError> {
        Self::open_with_fingerprint(config, detect_host_fingerprint("", false))
    }

    /// Open or create a [`SymbolicLuDiskCache`] bound to an explicit [`HostFingerprint`].
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError`] if `config` is invalid or cache directory setup fails.
    pub fn open_with_fingerprint(
        config: MmapCacheConfig,
        fingerprint: HostFingerprint,
    ) -> Result<Self, MmapCacheError> {
        let cache = MmapDiskCache::open(config)?;

        Ok(Self { cache, fingerprint })
    }

    /// Wrap an already-open [`MmapDiskCache`] with `fingerprint`.
    #[inline]
    pub fn from_cache(cache: MmapDiskCache, fingerprint: HostFingerprint) -> Self {
        Self { cache, fingerprint }
    }

    /// Borrow the underlying [`MmapDiskCache`].
    #[inline]
    pub fn cache(&self) -> &MmapDiskCache {
        &self.cache
    }

    /// Borrow the [`HostFingerprint`] scoping all cache keys for this handle.
    #[inline]
    pub fn fingerprint(&self) -> &HostFingerprint {
        &self.fingerprint
    }

    /// Capture point-in-time [`MmapCacheStats`] telemetry from the underlying disk cache.
    #[inline]
    pub fn stats(&self) -> MmapCacheStats {
        self.cache.stats()
    }

    /// Look up a cached [`SymbolicLu`] for `(pattern, options, exec)` under
    /// [`CACHE_NS_SYMBOLIC_LU`].
    ///
    /// Returns `Ok(None)` on cache miss or if a cached payload fails schema/pattern validation
    /// (treating incompatible entries safely as misses).
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError`] on unexpected filesystem or `mmap` I/O failure.
    pub fn get<I: SparseIndex>(
        &self,
        pattern: &CompressedPattern<I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
    ) -> Result<Option<SymbolicLu<I>>, MmapCacheError> {
        let key_digest = SymbolicLu::cache_key_digest(pattern, options, exec);
        let Some(entry) = self
            .cache
            .get(CACHE_NS_SYMBOLIC_LU, &self.fingerprint, key_digest)?
        else {
            return Ok(None);
        };

        let Ok(symbolic) = SymbolicLu::<I>::from_cache_bytes(entry.as_slice()) else {
            return Ok(None);
        };

        let matches_request = symbolic.pattern() == pattern
            && symbolic.ordering() == options.ordering
            && symbolic.use_btf() == options.use_btf
            && symbolic.pinned_prefix_len() == 0
            && symbolic.row_equilibration().is_none();

        if matches_request {
            Ok(Some(symbolic))
        } else {
            Ok(None)
        }
    }

    /// Persist a pattern-analyzed [`SymbolicLu`] into the disk cache under
    /// [`CACHE_NS_SYMBOLIC_LU`], returning the derived 32-byte cache key hash.
    ///
    /// Rejects value-dependent MC64 plans (`row_equilibration().is_some()`) and pinned-pivot plans
    /// (`pinned_prefix_len() > 0`) so pattern-keyed lookups can never return a mismatched plan.
    ///
    /// # Errors
    ///
    /// Returns [`MmapCacheError::InvalidKey`] if `symbolic` carries pinned pivots or MC64 scales,
    /// [`MmapCacheError::EntryTooLarge`] if the encoded payload exceeds `max_bytes`, or
    /// [`MmapCacheError::Io`] on filesystem or locking failure.
    pub fn put<I: SparseIndex>(
        &self,
        symbolic: &SymbolicLu<I>,
        exec: Executor<'_>,
    ) -> Result<[u8; 32], MmapCacheError> {
        if symbolic.pinned_prefix_len() != 0 || symbolic.row_equilibration().is_some() {
            return Err(MmapCacheError::InvalidKey {
                message:
                    "SymbolicLuDiskCache::put only caches pure pattern analyses without pinned pivots or MC64 scales"
                        .into(),
            });
        }

        let options = SymbolicLuOptions {
            ordering: symbolic.ordering(),
            use_btf: symbolic.use_btf(),
        };
        let key_digest = SymbolicLu::cache_key_digest(symbolic.pattern(), options, exec);
        let payload = symbolic.to_cache_bytes();

        self.cache.put(
            CACHE_NS_SYMBOLIC_LU,
            &self.fingerprint,
            key_digest,
            &payload,
        )
    }

    /// Return a cached [`SymbolicLu`] on hit (`(symbolic, true)`), or run [`SymbolicLu::analyze`]
    /// on miss, populate the disk cache atomically, and return `(symbolic, false)`.
    ///
    /// If the serialized plan exceeds `max_bytes` (`MmapCacheError::EntryTooLarge`), the freshly
    /// analyzed [`SymbolicLu`] is still returned cleanly with `cache_hit == false`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if `exec` is cancelled, [`SolveError::NonSquare`] if
    /// `pattern` is not square, [`SolveError::InsufficientScratch`] if fixed `scratch` is too
    /// small on cache miss, or [`SolveError::Operator`] on unexpected disk cache I/O failure.
    pub fn get_or_analyze<'s, I: SparseIndex>(
        &self,
        pattern: &CompressedPattern<I>,
        options: SymbolicLuOptions,
        exec: Executor<'_>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<(SymbolicLu<I>, bool), SolveError> {
        exec.check_cancelled()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        if let Some(hit) = self
            .get(pattern, options, exec)
            .map_err(|err| SolveError::operator(err.to_string()))?
        {
            return Ok((hit, true));
        }

        let symbolic = SymbolicLu::analyze(pattern, options, exec, scratch)?;

        match self.put(&symbolic, exec) {
            Ok(_) | Err(MmapCacheError::EntryTooLarge { .. }) => Ok((symbolic, false)),
            Err(err) => Err(SolveError::operator(err.to_string())),
        }
    }
}
