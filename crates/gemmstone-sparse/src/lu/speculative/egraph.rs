//! Guessed EGraph, elimination tree (`ETree`), level-ordered factor storage, and safe lock-free
//! atomic scalar buffers for [`super::SpeculativeEGraphLu`] (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use crate::index::SparseIndex;
use gemmstone_core::{Float, KernelScalar};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const NONE: usize = usize::MAX;
pub(super) const STATE_NOT_STARTED: u8 = 0;
pub(super) const STATE_DONE: u8 = 1;
pub(super) const STATE_FAILED: u8 = 2;

/// Pure-safe lock-free atomic storage for [`KernelScalar`] values (`f32`, `f64`, `Complex32`,
/// `Complex64`), enabling zero-`unsafe`, zero-lock, zero-allocation Pipeline Mode synchronization
/// across `cauldrun` worker threads.
///
/// Each scalar occupies `1` [`AtomicU64`] when real (`f32` or `f64`) and `2` [`AtomicU64`] words
/// when complex (`Complex32` or `Complex64`), using `Relaxed` bit loads/stores paired with
/// `Release`/`Acquire` per-column completion fences.
#[derive(Debug)]
pub(super) struct AtomicScalarBuf<T: KernelScalar> {
    words: Vec<AtomicU64>,
    _marker: PhantomData<T>,
}

impl<T: KernelScalar> Default for AtomicScalarBuf<T> {
    #[inline]
    fn default() -> Self {
        Self {
            words: Vec::new(),
            _marker: PhantomData,
        }
    }
}

impl<T: KernelScalar> AtomicScalarBuf<T> {
    #[inline]
    const fn words_per_elem() -> usize {
        if T::IS_REAL { 1 } else { 2 }
    }

    pub(super) fn ensure_len(&mut self, elems: usize) {
        let need = elems.saturating_mul(Self::words_per_elem());

        if self.words.len() < need {
            self.words.resize_with(need, || AtomicU64::new(0));
        }
    }

    #[inline(always)]
    pub(super) fn store(&self, idx: usize, val: T) {
        if T::IS_REAL {
            let bits = val.real().to_f64().to_bits();
            self.words[idx].store(bits, Ordering::Relaxed);
        } else {
            let base = idx * 2;
            let re_bits = val.real().to_f64().to_bits();
            let im_bits = val.imag().to_f64().to_bits();
            self.words[base].store(re_bits, Ordering::Relaxed);
            self.words[base + 1].store(im_bits, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(super) fn load(&self, idx: usize) -> T {
        if T::IS_REAL {
            let re = f64::from_bits(self.words[idx].load(Ordering::Relaxed));
            T::from_real(T::Real::from_f64(re))
        } else {
            let base = idx * 2;
            let re = f64::from_bits(self.words[base].load(Ordering::Relaxed));
            let im = f64::from_bits(self.words[base + 1].load(Ordering::Relaxed));
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        }
    }
}

/// Level-ordered guessed EGraph + ETree layout for a single BTF diagonal block of dimension `n`.
///
/// Columns `k in 0..n` are mapped into topological EGraph slots `slot = slot_of_col[k]` grouped
/// contiguously by EGraph level (`0..num_levels`). Wide front levels (`0..split_level`, slots
/// `0..tail_slot_start`) execute lock-free in Cluster Mode via `split_at_mut`; narrow tail
/// levels (`split_level..num_levels`, slots `tail_slot_start..n`) execute dynamically in
/// Pipeline Mode with atomic predecessor flags and deadlock-free interrupt polling.
#[derive(Clone, Debug)]
pub(super) struct EGraphBlock<T: KernelScalar, I: SparseIndex> {
    pub(super) offset: usize,
    pub(super) size: usize,
    /// Original symbolic block CSC input columns (`0..size`, indexed by original block col).
    pub(super) orig_col_ptrs: Vec<usize>,
    pub(super) orig_local_rows: Vec<I>,
    pub(super) orig_src_indices: Vec<usize>,
    /// Current column order `col_perm[k]` = original block column at mathematical pivot step `k`.
    pub(super) col_perm: Vec<usize>,
    /// Current row pivot order `row_perm[k]` = local unpivoted row pivoted at step `k`.
    pub(super) row_perm: Vec<usize>,
    /// Inverse of `row_perm`: `inv_row_perm[local_r] = k`.
    pub(super) inv_row_perm: Vec<usize>,

    // --- Guessed EGraph & ETree metadata (rebuilt only when pivoting occurs) ---
    /// `col_of_slot[slot]` = mathematical pivot step `k in 0..size` stored at `slot`.
    pub(super) col_of_slot: Vec<usize>,
    /// `slot_of_col[k]` = EGraph slot holding pivot step `k`.
    pub(super) slot_of_col: Vec<usize>,
    /// Contiguous level boundaries (`len == num_levels + 1`) in slot coordinates.
    pub(super) level_ptrs: Vec<usize>,
    /// First level routed to Pipeline Mode (`level_ptrs[split_level] == tail_slot_start`).
    pub(super) split_level: usize,
    /// First slot index routed to Pipeline Mode (`0..=size`).
    pub(super) tail_slot_start: usize,
    /// Forward `U`-DAG adjacency in column coordinates (`u_row_cols[u_row_ptrs[j]..]` = cols `k`
    /// where `U[j, k] != 0`) for fast unfinished-node closure on re-pivot.
    pub(super) u_row_ptrs: Vec<usize>,
    pub(super) u_row_cols: Vec<usize>,
    /// Elimination tree parent `etree[k] > k` (`NONE` for roots) built from `L + U^T`.
    pub(super) etree: Vec<usize>,

    // --- Pre-resolved per-slot scatter & factor storage (0 warm allocations!) ---
    /// Scatter boundaries (`len == size + 1`) into `slot_scatter_pairs`.
    pub(super) slot_scatter_ptrs: Vec<usize>,
    /// `(global_mat_val_offset, pivoted_row_k)` pairs in slot order.
    pub(super) slot_scatter_pairs: Vec<(u32, u32)>,
    /// Strict-lower `L` boundaries (`len == size + 1`) in slot order.
    pub(super) slot_l_ptrs: Vec<usize>,
    /// Pivoted row indices (`i > k`) of `L` in slot order.
    pub(super) slot_l_indices: Vec<I>,
    /// Strict-lower `L` values in slot order.
    pub(super) slot_l_values: Vec<T>,
    /// Strict-upper `U` boundaries (`len == size + 1`) in slot order.
    pub(super) slot_u_ptrs: Vec<usize>,
    /// Predecessor column indices (`j < k`, strictly ascending) of `U` in slot order.
    pub(super) slot_u_indices: Vec<I>,
    /// Pre-resolved predecessor EGraph slot `slot_of_col[j] < slot` matching `slot_u_indices`.
    pub(super) slot_u_dep_slots: Vec<u32>,
    /// Strict-upper `U` values in slot order.
    pub(super) slot_u_values: Vec<T>,
    /// Diagonal pivots `U[k, k]` in slot order.
    pub(super) slot_u_diag: Vec<T>,
    /// Safe reciprocals `1 / U[k, k]` in slot order (`T::ZERO` when out of normal range).
    pub(super) slot_u_inv_diag: Vec<T>,
}

/// Raw column-ordered CSC factors `(L, U, diag, row_perm, col_perm)` used to build or rebuild an
/// [`EGraphBlock`].
pub(super) struct RawBlockFactors<T: KernelScalar, I: SparseIndex> {
    pub(super) col_perm: Vec<usize>,
    pub(super) row_perm: Vec<usize>,
    pub(super) inv_row_perm: Vec<usize>,
    pub(super) l_ptrs: Vec<usize>,
    pub(super) l_indices: Vec<I>,
    pub(super) l_values: Vec<T>,
    pub(super) u_ptrs: Vec<usize>,
    pub(super) u_indices: Vec<I>,
    pub(super) u_values: Vec<T>,
    pub(super) u_diag: Vec<T>,
    pub(super) u_inv_diag: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> EGraphBlock<T, I> {
    /// Construct a fresh [`EGraphBlock`] from symbolic block structure and an initial pivoted
    /// factorization.
    pub(super) fn build(
        offset: usize,
        size: usize,
        orig_col_ptrs: Vec<usize>,
        orig_local_rows: Vec<I>,
        orig_src_indices: Vec<usize>,
        raw: RawBlockFactors<T, I>,
        cluster_min_width: usize,
    ) -> Self {
        let mut blk = Self {
            offset,
            size,
            orig_col_ptrs,
            orig_local_rows,
            orig_src_indices,
            col_perm: Vec::new(),
            row_perm: Vec::new(),
            inv_row_perm: Vec::new(),
            col_of_slot: Vec::new(),
            slot_of_col: Vec::new(),
            level_ptrs: vec![0],
            split_level: 0,
            tail_slot_start: 0,
            u_row_ptrs: vec![0],
            u_row_cols: Vec::new(),
            etree: Vec::new(),
            slot_scatter_ptrs: vec![0],
            slot_scatter_pairs: Vec::new(),
            slot_l_ptrs: vec![0],
            slot_l_indices: Vec::new(),
            slot_l_values: Vec::new(),
            slot_u_ptrs: vec![0],
            slot_u_indices: Vec::new(),
            slot_u_dep_slots: Vec::new(),
            slot_u_values: Vec::new(),
            slot_u_diag: Vec::new(),
            slot_u_inv_diag: Vec::new(),
        };

        blk.rebuild_from_raw(raw, cluster_min_width);
        blk
    }

    /// Rebuild the wide guessed EGraph, ETree, level-sorted slot layout, and pre-resolved
    /// scatter pairs from column-ordered pivoted factors `raw`.
    pub(super) fn rebuild_from_raw(
        &mut self,
        raw: RawBlockFactors<T, I>,
        cluster_min_width: usize,
    ) {
        let n = self.size;
        self.col_perm = raw.col_perm;
        self.row_perm = raw.row_perm;
        self.inv_row_perm = raw.inv_row_perm;

        if n == 0 {
            self.col_of_slot.clear();
            self.slot_of_col.clear();
            self.level_ptrs = vec![0];
            self.split_level = 0;
            self.tail_slot_start = 0;
            self.u_row_ptrs = vec![0];
            self.u_row_cols.clear();
            self.etree.clear();
            self.slot_scatter_ptrs = vec![0];
            self.slot_scatter_pairs.clear();
            self.slot_l_ptrs = vec![0];
            self.slot_l_indices.clear();
            self.slot_l_values.clear();
            self.slot_u_ptrs = vec![0];
            self.slot_u_indices.clear();
            self.slot_u_dep_slots.clear();
            self.slot_u_values.clear();
            self.slot_u_diag.clear();
            self.slot_u_inv_diag.clear();
            return;
        }

        // 1. Compute EGraph levels from `U` dependencies: `level[k] = 1 + max_{j in U[:, k]} level[j]`.
        let mut level = vec![0usize; n];
        let mut max_level = 0usize;

        for k in 0..n {
            let mut lvl = 0usize;

            for &j_idx in &raw.u_indices[raw.u_ptrs[k]..raw.u_ptrs[k + 1]] {
                let j = j_idx.to_usize();
                debug_assert!(j < k);
                lvl = lvl.max(level[j] + 1);
            }

            level[k] = lvl;

            if lvl > max_level {
                max_level = lvl;
            }
        }

        let num_levels = max_level + 1;
        let mut level_counts = vec![0usize; num_levels];

        for &lvl in &level {
            level_counts[lvl] += 1;
        }

        let mut level_ptrs = Vec::with_capacity(num_levels + 1);
        level_ptrs.push(0usize);

        for &cnt in &level_counts {
            let prev = level_ptrs.last().copied().unwrap_or(0);
            level_ptrs.push(prev + cnt);
        }

        let mut cursor = level_ptrs[..num_levels].to_vec();
        let mut col_of_slot = vec![0usize; n];
        let mut slot_of_col = vec![0usize; n];

        for (k, &lvl) in level.iter().enumerate() {
            let slot = cursor[lvl];
            cursor[lvl] = slot + 1;
            col_of_slot[slot] = k;
            slot_of_col[k] = slot;
        }

        // 2. Partition wide Cluster Mode prefix (`0..split_level`) from narrow Pipeline Mode tail
        //    (`split_level..num_levels`). Once level width drops below `cluster_min_width` and
        //    stays narrow, switch to Pipeline Mode; if all levels are narrow, route the full
        //    block through Pipeline Mode (or single-level Cluster if num_levels == 1).
        let threshold = cluster_min_width.max(1);
        let mut split_level = num_levels;

        if num_levels > 1 {
            // Find the earliest level from which all remaining levels are narrow, or the first
            // narrow level when a wide front transitions into a pipeline tail.
            for lvl in 0..num_levels {
                let width = level_ptrs[lvl + 1] - level_ptrs[lvl];

                if width < threshold {
                    split_level = lvl;
                    break;
                }
            }
        }

        let tail_slot_start = level_ptrs[split_level];

        // 3. Build reverse `U` adjacency (`j -> k` for `U[j, k] != 0`) and symmetric ETree from `L + U^T`.
        let mut u_row_counts = vec![0usize; n];

        for k in 0..n {
            for &j_idx in &raw.u_indices[raw.u_ptrs[k]..raw.u_ptrs[k + 1]] {
                u_row_counts[j_idx.to_usize()] += 1;
            }
        }

        let mut u_row_ptrs = Vec::with_capacity(n + 1);
        u_row_ptrs.push(0usize);

        for &cnt in &u_row_counts {
            let prev = u_row_ptrs.last().copied().unwrap_or(0);
            u_row_ptrs.push(prev + cnt);
        }

        let mut u_row_cursor = u_row_ptrs[..n].to_vec();
        let mut u_row_cols = vec![0usize; u_row_ptrs[n]];

        for k in 0..n {
            for &j_idx in &raw.u_indices[raw.u_ptrs[k]..raw.u_ptrs[k + 1]] {
                let j = j_idx.to_usize();
                let dst = u_row_cursor[j];
                u_row_cols[dst] = k;
                u_row_cursor[j] = dst + 1;
            }
        }

        // ETree parent `etree[j] = min({ i > j : L[i, j] != 0 } ∪ { k > j : U[j, k] != 0 })`.
        let mut etree = vec![NONE; n];

        for j in 0..n {
            let mut p = NONE;

            for &r_idx in &raw.l_indices[raw.l_ptrs[j]..raw.l_ptrs[j + 1]] {
                let r = r_idx.to_usize();

                if r > j && r < p {
                    p = r;
                }
            }

            for &k in &u_row_cols[u_row_ptrs[j]..u_row_ptrs[j + 1]] {
                if k > j && k < p {
                    p = k;
                }
            }

            etree[j] = p;
        }

        // 4. Pack `L`, `U`, `u_diag`, `u_inv_diag`, and input scatter pairs in contiguous slot order.
        let total_l = raw.l_indices.len();
        let total_u = raw.u_indices.len();

        let mut slot_l_ptrs = Vec::with_capacity(n + 1);
        let mut slot_l_indices = Vec::with_capacity(total_l);
        let mut slot_l_values = Vec::with_capacity(total_l);
        slot_l_ptrs.push(0usize);

        let mut slot_u_ptrs = Vec::with_capacity(n + 1);
        let mut slot_u_indices = Vec::with_capacity(total_u);
        let mut slot_u_dep_slots = Vec::with_capacity(total_u);
        let mut slot_u_values = Vec::with_capacity(total_u);
        slot_u_ptrs.push(0usize);

        let mut slot_u_diag = Vec::with_capacity(n);
        let mut slot_u_inv_diag = Vec::with_capacity(n);

        let mut slot_scatter_ptrs = Vec::with_capacity(n + 1);
        let mut slot_scatter_pairs = Vec::with_capacity(self.orig_src_indices.len());
        slot_scatter_ptrs.push(0usize);

        for &k in &col_of_slot {
            let ls = raw.l_ptrs[k];
            let le = raw.l_ptrs[k + 1];
            slot_l_indices.extend_from_slice(&raw.l_indices[ls..le]);
            slot_l_values.extend_from_slice(&raw.l_values[ls..le]);
            slot_l_ptrs.push(slot_l_indices.len());

            let us = raw.u_ptrs[k];
            let ue = raw.u_ptrs[k + 1];

            for pos in us..ue {
                let j_idx = raw.u_indices[pos];
                let dep_slot = slot_of_col[j_idx.to_usize()];
                slot_u_indices.push(j_idx);
                slot_u_dep_slots.push(dep_slot as u32);
                slot_u_values.push(raw.u_values[pos]);
            }

            slot_u_ptrs.push(slot_u_indices.len());
            slot_u_diag.push(raw.u_diag[k]);
            slot_u_inv_diag.push(raw.u_inv_diag[k]);

            let orig_c = self.col_perm[k];
            let cs = self.orig_col_ptrs[orig_c];
            let ce = self.orig_col_ptrs[orig_c + 1];

            for pos in cs..ce {
                let src = self.orig_src_indices[pos] as u32;
                let local_r = self.orig_local_rows[pos].to_usize();
                let piv_r = self.inv_row_perm[local_r] as u32;
                slot_scatter_pairs.push((src, piv_r));
            }

            slot_scatter_ptrs.push(slot_scatter_pairs.len());
        }

        self.col_of_slot = col_of_slot;
        self.slot_of_col = slot_of_col;
        self.level_ptrs = level_ptrs;
        self.split_level = split_level;
        self.tail_slot_start = tail_slot_start;
        self.u_row_ptrs = u_row_ptrs;
        self.u_row_cols = u_row_cols;
        self.etree = etree;
        self.slot_scatter_ptrs = slot_scatter_ptrs;
        self.slot_scatter_pairs = slot_scatter_pairs;
        self.slot_l_ptrs = slot_l_ptrs;
        self.slot_l_indices = slot_l_indices;
        self.slot_l_values = slot_l_values;
        self.slot_u_ptrs = slot_u_ptrs;
        self.slot_u_indices = slot_u_indices;
        self.slot_u_dep_slots = slot_u_dep_slots;
        self.slot_u_values = slot_u_values;
        self.slot_u_diag = slot_u_diag;
        self.slot_u_inv_diag = slot_u_inv_diag;
    }

    #[inline]
    pub(super) fn num_levels(&self) -> usize {
        self.level_ptrs.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn l_nnz(&self) -> usize {
        self.slot_l_indices.len()
    }

    #[inline]
    pub(super) fn u_nnz(&self) -> usize {
        self.slot_u_indices.len() + self.size
    }

    #[inline]
    pub(super) fn tail_l_len(&self) -> usize {
        if self.tail_slot_start >= self.size {
            0
        } else {
            self.slot_l_ptrs[self.size] - self.slot_l_ptrs[self.tail_slot_start]
        }
    }

    #[inline]
    pub(super) fn tail_u_len(&self) -> usize {
        if self.tail_slot_start >= self.size {
            0
        } else {
            self.slot_u_ptrs[self.size] - self.slot_u_ptrs[self.tail_slot_start]
        }
    }
}
