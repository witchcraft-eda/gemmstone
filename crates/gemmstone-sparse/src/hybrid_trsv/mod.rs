//! Structure-Adaptive Hybrid Parallel Sparse Triangular Solve (`HybridParallelTrsv`)
//! combining Cluster Mode + sequential narrow tail on the sparse top-left with equal-NNZ
//! trapezoid slicing `(R_k | T_k)` on the dense bottom-right corner (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

mod solve;

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::{
    ConjTrans, Diag, Executor, KernelScalar, LANE_ALIGN, MemStack, Side, SolveError, StackReq,
    VectorViewMut,
};

pub(super) const NONE: usize = usize::MAX;

/// Default bottom-right dense corner NNZ ratio threshold (`70%` of `nnz(L)` / `nnz(U)`).
pub const DEFAULT_HYBRID_TRSV_DENSE_RATIO: f64 = 0.70;
/// Default minimum nonzeros required in the dense bottom-right corner (`300_000`).
pub const DEFAULT_HYBRID_TRSV_DENSE_MIN_NNZ: usize = 300_000;
/// Default number of equal-NNZ trapezoid slices partitioning the dense bottom-right corner (`8`).
pub const DEFAULT_HYBRID_TRSV_NUM_SLICES: usize = 8;
/// Default minimum DAG level width for Cluster Mode parallel execution on the sparse top-left.
pub const DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WIDTH: usize = 16;
/// Default minimum DAG level work (`nodes + deps`) for Cluster Mode parallel execution.
pub const DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WORK: usize = 256;
/// Default minimum fill density of the bottom-right triangle (`2 * nnz / (d * (d + 1))`).
pub const DEFAULT_HYBRID_TRSV_DENSE_FILL: f64 = 0.20;

/// Configuration options for [`HybridParallelTrsv::analyze`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridTrsvOptions {
    /// Minimum fraction of triangular factor nonzeros contained in the bottom-right dense corner
    /// (`in (0.0, 1.0]`, default `0.70`).
    pub dense_ratio: f64,
    /// Minimum absolute nonzeros required in the bottom-right dense corner to activate trapezoid
    /// slicing (default `300_000`; configurable lower for small test matrices).
    pub dense_min_nnz: usize,
    /// Number of equal-NNZ trapezoid slices `(R_k | T_k)` partitioning the dense corner
    /// (`>= 1`, default `8`).
    pub num_slices: usize,
    /// Minimum fill density of the bottom-right triangle (`in (0.0, 1.0]`, default `0.20`).
    pub dense_fill_threshold: f64,
    /// Minimum DAG level width to dispatch Cluster Mode in parallel on the sparse top-left.
    pub cluster_min_width: usize,
    /// Minimum DAG level work (`nodes + deps`) to dispatch Cluster Mode in parallel.
    pub cluster_min_work: usize,
}

impl Default for HybridTrsvOptions {
    #[inline]
    fn default() -> Self {
        Self {
            dense_ratio: DEFAULT_HYBRID_TRSV_DENSE_RATIO,
            dense_min_nnz: DEFAULT_HYBRID_TRSV_DENSE_MIN_NNZ,
            num_slices: DEFAULT_HYBRID_TRSV_NUM_SLICES,
            dense_fill_threshold: DEFAULT_HYBRID_TRSV_DENSE_FILL,
            cluster_min_width: DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WIDTH,
            cluster_min_work: DEFAULT_HYBRID_TRSV_CLUSTER_MIN_WORK,
        }
    }
}

impl HybridTrsvOptions {
    /// Return a copy with `dense_ratio` updated.
    #[inline]
    pub const fn with_dense_ratio(mut self, dense_ratio: f64) -> Self {
        self.dense_ratio = dense_ratio;
        self
    }

    /// Return a copy with `dense_min_nnz` updated.
    #[inline]
    pub const fn with_dense_min_nnz(mut self, dense_min_nnz: usize) -> Self {
        self.dense_min_nnz = dense_min_nnz;
        self
    }

    /// Return a copy with `num_slices` updated.
    #[inline]
    pub const fn with_num_slices(mut self, num_slices: usize) -> Self {
        self.num_slices = num_slices;
        self
    }

    /// Return a copy with `dense_fill_threshold` updated.
    #[inline]
    pub const fn with_dense_fill_threshold(mut self, dense_fill_threshold: f64) -> Self {
        self.dense_fill_threshold = dense_fill_threshold;
        self
    }

    /// Return a copy with `cluster_min_width` updated.
    #[inline]
    pub const fn with_cluster_min_width(mut self, cluster_min_width: usize) -> Self {
        self.cluster_min_width = cluster_min_width;
        self
    }

    /// Return a copy with `cluster_min_work` updated.
    #[inline]
    pub const fn with_cluster_min_work(mut self, cluster_min_work: usize) -> Self {
        self.cluster_min_work = cluster_min_work;
        self
    }

    /// Validate all option invariants.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `dense_ratio` or `dense_fill_threshold` is not
    /// in `(0.0, 1.0]`, or if `num_slices == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !(self.dense_ratio > 0.0 && self.dense_ratio <= 1.0) {
            return Err(SolveError::InvalidOption {
                name: "dense_ratio",
                requirement: "in (0.0, 1.0]",
            });
        }

        if !(self.dense_fill_threshold > 0.0 && self.dense_fill_threshold <= 1.0) {
            return Err(SolveError::InvalidOption {
                name: "dense_fill_threshold",
                requirement: "in (0.0, 1.0]",
            });
        }

        if self.num_slices == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_slices",
                requirement: "at least 1",
            });
        }

        Ok(())
    }
}

/// Metadata describing one equal-NNZ trapezoid slice `(R_k | T_k)` in the bottom-right dense corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridTrsvSlice {
    /// Inclusive starting row index `s_k` of this trapezoid slice.
    pub row_start: usize,
    /// Exclusive ending row index `s_{k+1}` of this trapezoid slice.
    pub row_end: usize,
    /// Number of strict off-diagonal nonzeros in rectangular part `R_k` (solved via parallel SpMV).
    pub rect_nnz: usize,
    /// Number of strict triangular nonzeros in diagonal triangle `T_k` (solved sequentially).
    pub tri_nnz: usize,
}

/// Structural summary of an analyzed [`HybridParallelTrsv`] schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridTrsvStats {
    /// Matrix dimension `n`.
    pub dim: usize,
    /// Split index `P0` separating sparse top-left (`0..P0`) from dense bottom-right (`P0..n`).
    /// Equals `n` when no qualifying dense bottom-right corner is detected.
    pub split_index: usize,
    /// Total nonzeros in the active triangle (including diagonals present in the pattern).
    pub total_tri_nnz: usize,
    /// Nonzeros inside the bottom-right dense corner `[P0..n, P0..n]`.
    pub dense_corner_nnz: usize,
    /// Number of DAG levels in the sparse top-left region (`0..P0`).
    pub sparse_levels: usize,
    /// Number of wide Cluster Mode levels executed in parallel in the sparse top-left region.
    pub cluster_levels: usize,
    /// Number of equal-NNZ trapezoid slices in the dense bottom-right corner (`0` if sparse-only).
    pub num_slices: usize,
}

/// Precomputed structure-adaptive hybrid parallel sparse triangular solve schedule for `L` or `U`.
///
/// Built once per `(pattern, side, trans)` in `O(n + nnz)` time (including an `O(nnz)` in-place
/// pivot-partition pass separating rectangular `R_k` from triangular `T_k` entries per row) and
/// reused across arbitrary numeric updates and right-hand sides with **zero warm-loop heap
/// allocations**.
#[derive(Clone, Debug)]
pub struct HybridParallelTrsv {
    pub(super) n: usize,
    pub(super) major: Major,
    pub(super) nnz: usize,
    pub(super) pattern_hash: u128,
    pub(super) side: Side,
    pub(super) trans: ConjTrans,
    pub(super) eff_side: Side,
    pub(super) split_index: usize,
    pub(super) total_tri_nnz: usize,
    pub(super) dense_corner_nnz: usize,
    pub(super) cluster_min_width: usize,
    pub(super) cluster_min_work: usize,
    pub(super) max_cluster_width: usize,
    pub(super) cluster_levels: usize,
    pub(super) sparse_level_ptrs: Vec<usize>,
    pub(super) sparse_level_work: Vec<usize>,
    pub(super) sparse_level_nodes: Vec<usize>,
    pub(super) slices: Vec<HybridTrsvSlice>,
    pub(super) row_diag_offset: Vec<usize>,
    pub(super) row_dep_ptrs: Vec<usize>,
    pub(super) row_dep_split: Vec<usize>,
    pub(super) row_dep_cols: Vec<usize>,
    pub(super) row_dep_val_offsets: Vec<usize>,
}

impl HybridParallelTrsv {
    /// Analyze a square CSR or CSC [`CompressedPattern`] to build a reusable
    /// [`HybridParallelTrsv`] schedule in `O(n + nnz)` time.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation, or
    /// [`SolveError::NonSquare`] if `pattern` is not square.
    pub fn analyze<I: SparseIndex>(
        pattern: &CompressedPattern<I>,
        side: Side,
        trans: ConjTrans,
        options: HybridTrsvOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = pattern.nrows();
        let major = pattern.major();
        let nnz = pattern.nnz();
        let pattern_hash = pattern.pattern_hash();

        let eff_major = match trans {
            ConjTrans::NoTrans => major,
            ConjTrans::Trans | ConjTrans::ConjTrans => major.flip(),
        };
        let eff_side = match (side, trans) {
            (Side::Lower, ConjTrans::NoTrans)
            | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Lower,
            (Side::Upper, ConjTrans::NoTrans)
            | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Upper,
        };

        if n == 0 {
            return Ok(Self {
                n: 0,
                major,
                nnz,
                pattern_hash,
                side,
                trans,
                eff_side,
                split_index: 0,
                total_tri_nnz: 0,
                dense_corner_nnz: 0,
                cluster_min_width: options.cluster_min_width,
                cluster_min_work: options.cluster_min_work,
                max_cluster_width: 0,
                cluster_levels: 0,
                sparse_level_ptrs: vec![0],
                sparse_level_work: Vec::new(),
                sparse_level_nodes: Vec::new(),
                slices: Vec::new(),
                row_diag_offset: Vec::new(),
                row_dep_ptrs: vec![0],
                row_dep_split: Vec::new(),
                row_dep_cols: Vec::new(),
                row_dep_val_offsets: Vec::new(),
            });
        }

        let ptrs = pattern.ptrs();
        let indices = pattern.indices();

        // Pass 1: locate diagonal offsets, count strict-triangle dependencies per effective row,
        // and count bottom-right corner nonzeros (`min(r, c) >= p`).
        let mut row_diag_offset = vec![NONE; n];
        let mut row_dep_counts = vec![0usize; n];
        let mut min_rc_counts = vec![0usize; n];
        let mut total_tri_nnz = 0usize;

        for lane in 0..n {
            let s = ptrs[lane].to_usize();
            let e = ptrs[lane + 1].to_usize();

            for (local, &minor_i) in indices[s..e].iter().enumerate() {
                let pos = s + local;
                let minor = minor_i.to_usize();
                let (r, c) = match eff_major {
                    Major::Row => (lane, minor),
                    Major::Col => (minor, lane),
                };

                if r == c {
                    row_diag_offset[r] = pos;
                    min_rc_counts[r] += 1;
                    total_tri_nnz += 1;
                } else if (eff_side == Side::Lower && c < r) || (eff_side == Side::Upper && c > r) {
                    row_dep_counts[r] += 1;
                    min_rc_counts[r.min(c)] += 1;
                    total_tri_nnz += 1;
                }
            }
        }

        let mut row_dep_ptrs = Vec::with_capacity(n + 1);
        row_dep_ptrs.push(0usize);

        for &cnt in &row_dep_counts {
            let prev = row_dep_ptrs.last().copied().unwrap_or(0);
            row_dep_ptrs.push(prev + cnt);
        }

        let total_deps = row_dep_ptrs[n];
        let mut row_dep_cols = vec![0usize; total_deps];
        let mut row_dep_val_offsets = vec![0usize; total_deps];
        let mut cursor = row_dep_ptrs[..n].to_vec();

        // Pass 2: scatter strict-triangle dependency columns and direct value offsets.
        for lane in 0..n {
            let s = ptrs[lane].to_usize();
            let e = ptrs[lane + 1].to_usize();

            for (local, &minor_i) in indices[s..e].iter().enumerate() {
                let pos = s + local;
                let minor = minor_i.to_usize();
                let (r, c) = match eff_major {
                    Major::Row => (lane, minor),
                    Major::Col => (minor, lane),
                };

                if (eff_side == Side::Lower && c < r) || (eff_side == Side::Upper && c > r) {
                    let dst = cursor[r];
                    row_dep_cols[dst] = c;
                    row_dep_val_offsets[dst] = pos;
                    cursor[r] = dst + 1;
                }
            }
        }

        // Pass 3: find minimum split index `P0` whose bottom-right corner `[P0..n, P0..n]` holds
        // `>= dense_ratio * total_tri_nnz`, `>= dense_min_nnz`, and satisfies the dense-corner
        // fill-density criterion.
        let mut corner_nnz_suffix = vec![0usize; n + 1];

        for p in (0..n).rev() {
            corner_nnz_suffix[p] = corner_nnz_suffix[p + 1] + min_rc_counts[p];
        }

        let min_ratio_nnz = ((total_tri_nnz as f64) * options.dense_ratio).ceil() as usize;
        let min_required_nnz = min_ratio_nnz.max(options.dense_min_nnz);
        let mut split_index = n;
        let mut dense_corner_nnz = 0usize;

        if total_tri_nnz >= min_required_nnz && total_tri_nnz > 0 {
            for p in 0..n {
                let d = n - p;

                if d < options.num_slices {
                    break;
                }

                let c_nnz = corner_nnz_suffix[p];

                if c_nnz < min_required_nnz {
                    break;
                }

                let max_tri_entries = (d as f64) * ((d + 1) as f64) * 0.5;
                let fill_density = (c_nnz as f64) / max_tri_entries;
                let lead_len = min_rc_counts[p];
                let min_lead = (d / 8).max(2).min(d);

                if fill_density >= options.dense_fill_threshold && lead_len >= min_lead {
                    split_index = p;
                    dense_corner_nnz = c_nnz;
                    break;
                }
            }
        }

        // Pass 4: partition the dense bottom-right corner `[split_index..n)` into `m` equal-NNZ
        // trapezoid slices `(R_k | T_k)` and perform an `O(nnz)` in-place pivot-partition pass
        // per row separating `R_k` from `T_k`.
        let mut row_dep_split = row_dep_ptrs[1..=n].to_vec();
        let mut slices = Vec::new();

        if split_index < n {
            let m = options.num_slices.min(n - split_index).max(1);
            let mut slice_bounds = Vec::with_capacity(m + 1);
            slice_bounds.push(split_index);

            let corner_row_nnz: usize = (split_index..n)
                .map(|r| {
                    (row_dep_ptrs[r + 1] - row_dep_ptrs[r])
                        + usize::from(row_diag_offset[r] != NONE)
                })
                .sum();
            let mut cum_nnz = 0usize;
            let mut next_slice = 1usize;

            for r in split_index..n {
                let r_nnz = (row_dep_ptrs[r + 1] - row_dep_ptrs[r])
                    + usize::from(row_diag_offset[r] != NONE);
                cum_nnz += r_nnz;

                let rem_rows = n - (r + 1);
                let rem_slices = m - next_slice;

                if next_slice < m && rem_rows >= rem_slices {
                    let target = (corner_row_nnz.saturating_mul(next_slice)) / m;

                    if cum_nnz >= target || rem_rows == rem_slices {
                        slice_bounds.push(r + 1);
                        next_slice += 1;
                    }
                }
            }

            while slice_bounds.len() <= m {
                slice_bounds.push(n);
            }

            for k in 0..m {
                let s_k = slice_bounds[k];
                let e_k = slice_bounds[k + 1];
                let mut rect_nnz = 0usize;
                let mut tri_nnz = 0usize;

                match eff_side {
                    Side::Lower => {
                        for r in s_k..e_k {
                            let start = row_dep_ptrs[r];
                            let end = row_dep_ptrs[r + 1];
                            let mid = pivot_partition_row(
                                &mut row_dep_cols[start..end],
                                &mut row_dep_val_offsets[start..end],
                                s_k,
                            );
                            row_dep_split[r] = start + mid;
                            rect_nnz += mid;
                            tri_nnz += (end - start) - mid;
                        }
                    }
                    Side::Upper => {
                        for r in s_k..e_k {
                            let start = row_dep_ptrs[r];
                            let end = row_dep_ptrs[r + 1];
                            let mid = pivot_partition_row(
                                &mut row_dep_cols[start..end],
                                &mut row_dep_val_offsets[start..end],
                                e_k,
                            );
                            row_dep_split[r] = start + mid;
                            tri_nnz += mid;
                            rect_nnz += (end - start) - mid;
                        }
                    }
                }

                slices.push(HybridTrsvSlice {
                    row_start: s_k,
                    row_end: e_k,
                    rect_nnz,
                    tri_nnz,
                });
            }

            if eff_side == Side::Upper {
                for r in 0..split_index {
                    let start = row_dep_ptrs[r];
                    let end = row_dep_ptrs[r + 1];
                    let mid = pivot_partition_row(
                        &mut row_dep_cols[start..end],
                        &mut row_dep_val_offsets[start..end],
                        split_index,
                    );
                    row_dep_split[r] = start + mid;
                }
            }
        }

        // Pass 5: build Cluster Mode DAG level-sets for the sparse top-left `0..split_index`.
        let (
            sparse_level_ptrs,
            sparse_level_work,
            sparse_level_nodes,
            max_cluster_width,
            cluster_levels,
        ) = build_sparse_levels(
            split_index,
            eff_side,
            &row_dep_ptrs,
            &row_dep_split,
            &row_dep_cols,
            options.cluster_min_width,
            options.cluster_min_work,
        );

        Ok(Self {
            n,
            major,
            nnz,
            pattern_hash,
            side,
            trans,
            eff_side,
            split_index,
            total_tri_nnz,
            dense_corner_nnz,
            cluster_min_width: options.cluster_min_width,
            cluster_min_work: options.cluster_min_work,
            max_cluster_width,
            cluster_levels,
            sparse_level_ptrs,
            sparse_level_work,
            sparse_level_nodes,
            slices,
            row_diag_offset,
            row_dep_ptrs,
            row_dep_split,
            row_dep_cols,
            row_dep_val_offsets,
        })
    }

    /// Split index `P0` separating sparse top-left (`0..P0`) from dense bottom-right (`P0..n`).
    #[inline]
    pub fn split_index(&self) -> usize {
        self.split_index
    }

    /// Matrix triangle [`Side`] selected when building this schedule.
    #[inline]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Transpose / conjugate-transpose mode selected when building this schedule.
    #[inline]
    pub fn trans(&self) -> ConjTrans {
        self.trans
    }

    /// Returns `true` when a qualifying dense bottom-right corner (`P0 < n`) was detected.
    #[inline]
    pub fn has_dense_corner(&self) -> bool {
        self.split_index < self.n
    }

    /// Trapezoid slice descriptors `(R_k | T_k)` covering `P0..n` (empty when sparse-only).
    #[inline]
    pub fn slices(&self) -> &[HybridTrsvSlice] {
        &self.slices
    }

    /// Structural summary statistics for this analyzed schedule.
    #[inline]
    pub fn stats(&self) -> HybridTrsvStats {
        HybridTrsvStats {
            dim: self.n,
            split_index: self.split_index,
            total_tri_nnz: self.total_tri_nnz,
            dense_corner_nnz: self.dense_corner_nnz,
            sparse_levels: self.sparse_level_ptrs.len().saturating_sub(1),
            cluster_levels: self.cluster_levels,
            num_slices: self.slices.len(),
        }
    }

    /// Exact transient scratch memory required by [`Self::solve_in_place`] for zero-allocation
    /// parallel hybrid execution.
    #[inline]
    pub fn scratch_req<T: KernelScalar>(&self) -> StackReq {
        if self.max_cluster_width == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.max_cluster_width, LANE_ALIGN)
        }
    }

    /// Solve `op(A) * x = rhs` in place (`rhs` is overwritten with `x`) using Cluster Mode +
    /// sequential narrow tail on `0..P0` and equal-NNZ trapezoid slicing `(R_k | T_k)` on `P0..n`
    /// with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::NonSquare`] /
    /// [`SolveError::DimensionMismatch`] / [`SolveError::SymbolicMismatch`] on input mismatch,
    /// [`SolveError::InsufficientScratch`] if `stack` is smaller than [`Self::scratch_req`],
    /// [`SolveError::NonFinite`] on non-finite values, [`SolveError::singular`] on a missing or
    /// zero [`Diag::NonUnit`] diagonal, or [`SolveError::OutOfRange`] on overflow.
    pub fn solve_in_place<T: KernelScalar, I: SparseIndex>(
        &self,
        a: CompressedView<'_, T, I>,
        diag: Diag,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.solve_in_place_impl(a, diag, rhs, exec, stack)
    }
}

/// `O(deg(r))` in-place Lomuto pivot-partition placing entries with `col < pivot` before entries
/// with `col >= pivot`, returning the count of entries with `col < pivot`.
fn pivot_partition_row(cols: &mut [usize], offs: &mut [usize], pivot: usize) -> usize {
    let mut write = 0usize;

    for read in 0..cols.len() {
        if cols[read] < pivot {
            if write != read {
                cols.swap(write, read);
                offs.swap(write, read);
            }

            write += 1;
        }
    }

    write
}

fn build_sparse_levels(
    p0: usize,
    eff_side: Side,
    row_dep_ptrs: &[usize],
    row_dep_split: &[usize],
    row_dep_cols: &[usize],
    cluster_min_width: usize,
    cluster_min_work: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>, usize, usize) {
    if p0 == 0 {
        return (vec![0], Vec::new(), Vec::new(), 0, 0);
    }

    let mut node_level = vec![0usize; p0];
    let mut max_level = 0usize;

    match eff_side {
        Side::Lower => {
            for r in 0..p0 {
                let mut lvl = 0usize;

                for &c in &row_dep_cols[row_dep_ptrs[r]..row_dep_ptrs[r + 1]] {
                    debug_assert!(c < r);
                    lvl = lvl.max(node_level[c] + 1);
                }

                node_level[r] = lvl;

                if lvl > max_level {
                    max_level = lvl;
                }
            }
        }
        Side::Upper => {
            for r in (0..p0).rev() {
                let mut lvl = 0usize;

                for &c in &row_dep_cols[row_dep_ptrs[r]..row_dep_split[r]] {
                    debug_assert!(c > r && c < p0);
                    lvl = lvl.max(node_level[c] + 1);
                }

                node_level[r] = lvl;

                if lvl > max_level {
                    max_level = lvl;
                }
            }
        }
    }

    let num_levels = max_level + 1;
    let mut level_counts = vec![0usize; num_levels];

    for &lvl in &node_level {
        level_counts[lvl] += 1;
    }

    let mut level_ptrs = Vec::with_capacity(num_levels + 1);
    level_ptrs.push(0usize);

    for &cnt in &level_counts {
        let prev = level_ptrs.last().copied().unwrap_or(0);
        level_ptrs.push(prev + cnt);
    }

    let mut cursor = level_ptrs[..num_levels].to_vec();
    let mut level_nodes = vec![0usize; p0];
    let mut level_work = vec![0usize; num_levels];

    for (r, &lvl) in node_level.iter().enumerate() {
        let pos = cursor[lvl];
        level_nodes[pos] = r;
        cursor[lvl] = pos + 1;
        let dep_end = match eff_side {
            Side::Lower => row_dep_ptrs[r + 1],
            Side::Upper => row_dep_split[r],
        };
        level_work[lvl] += 1 + (dep_end - row_dep_ptrs[r]);
    }

    let mut max_cluster_width = 0usize;
    let mut cluster_levels = 0usize;

    for lvl in 0..num_levels {
        let width = level_ptrs[lvl + 1] - level_ptrs[lvl];

        if width >= cluster_min_width && level_work[lvl] >= cluster_min_work {
            cluster_levels += 1;

            if width > max_cluster_width {
                max_cluster_width = width;
            }
        }
    }

    (
        level_ptrs,
        level_work,
        level_nodes,
        max_cluster_width,
        cluster_levels,
    )
}
