//! Sparse-RHS elimination-tree / DAG reach triangular and LU solves (`Gilbert–Peierls`
//! non-recursive `dfs_reach`), touching strictly `O(|reach(b)|)` entries with caller-owned
//! [`SparseRhsWorkspace`] (**zero warm-loop heap allocations**).
//!
//! Supports `f32`, `f64`, `Complex32`, and `Complex64` across [`gemmstone_core::ConjTrans::NoTrans`],
//! [`gemmstone_core::ConjTrans::Trans`], and [`gemmstone_core::ConjTrans::ConjTrans`] (adjoint
//! solves) for:
//! - [`solve_sparse_rhs_lower`]
//! - [`solve_sparse_rhs_upper`]
//! - [`solve_sparse_rhs_lu`]
#![forbid(unsafe_code)]

mod lu_solve;
mod triangular;

use crate::compressed::CompressedPattern;
use crate::index::SparseIndex;
use crate::lu::numeric::{BlockFactor, BlockNumeric};
use crate::lu::{SparseLu, SymbolicLu};
use gemmstone_core::equilibrate::checked_div_field;
use gemmstone_core::{KernelScalar, Side, SolveError, StructureError};
pub use lu_solve::solve_sparse_rhs_lu;
pub use triangular::{solve_sparse_rhs_lower, solve_sparse_rhs_upper};

pub(super) const NONE: usize = usize::MAX;

#[inline(always)]
pub(super) fn apply_conj<T: KernelScalar>(x: T, conj: bool) -> T {
    if conj { x.conj() } else { x }
}

#[inline(always)]
pub(super) fn div_diag_cached<T: KernelScalar>(
    v: T,
    diag: T,
    inv_diag: T,
) -> Result<T, SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_field(v, diag)
}

/// Borrowed sparse solution returned by [`solve_sparse_rhs_lower`], [`solve_sparse_rhs_upper`],
/// and [`solve_sparse_rhs_lu`].
///
/// Borrows directly from the caller's [`SparseRhsWorkspace`] so warm solves perform **zero heap
/// allocations**.
#[derive(Clone, Copy, Debug)]
pub struct SparseRhsResult<'a, T: KernelScalar> {
    /// Row indices of reachable solution entries.
    pub indices: &'a [usize],
    /// Solution values corresponding to [`Self::indices`].
    pub values: &'a [T],
    /// Total number of columns/nodes traversed in the DAG reach (`<< n` for sparse RHSs).
    pub visited_cols: usize,
}

impl<T: KernelScalar> SparseRhsResult<'_, T> {
    /// Scatter this sparse solution into a caller-provided dense buffer `out` (zeroing `out`
    /// first).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] if any
    /// output index is `>= out.len()`.
    pub fn scatter_into_dense(&self, out: &mut [T]) -> Result<(), SolveError> {
        out.fill(T::ZERO);

        for (&idx, &val) in self.indices.iter().zip(self.values.iter()) {
            if idx >= out.len() {
                return Err(StructureError::IndexOutOfBounds {
                    index: idx,
                    bound: out.len(),
                }
                .into());
            }

            out[idx] = val;
        }

        Ok(())
    }
}

/// Cached transpose adjacency (CSC of `A^T`) storing direct value-offset pointers into `A.values()`
/// so numeric updates sharing the same sparsity pattern reuse the cache without allocations.
#[derive(Clone, Debug, Default)]
pub(super) struct PatternTransposeCache {
    pub(super) valid: bool,
    pub(super) pattern_hash: u128,
    pub(super) n: usize,
    pub(super) nnz: usize,
    pub(super) ptrs: Vec<usize>,
    pub(super) indices: Vec<usize>,
    pub(super) val_offsets: Vec<usize>,
    pub(super) diag_offsets: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct BlockTransposeCache {
    pub(super) l_t_ptrs: Vec<usize>,
    pub(super) l_t_cols: Vec<usize>,
    pub(super) l_t_val_offsets: Vec<usize>,
    pub(super) u_t_ptrs: Vec<usize>,
    pub(super) u_t_cols: Vec<usize>,
    pub(super) u_t_val_offsets: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct LuReachCache {
    pub(super) plan_ptr: usize,
    pub(super) pattern_epoch: u64,
    pub(super) n: usize,
    pub(super) has_transpose: bool,
    pub(super) inv_sym_row_perm: Vec<usize>,
    pub(super) block_of: Vec<usize>,
    pub(super) off_t_ptrs: Vec<usize>,
    pub(super) off_t_cols: Vec<usize>,
    pub(super) off_t_val_offsets: Vec<usize>,
    pub(super) blocks: Vec<Option<BlockTransposeCache>>,
}

/// Caller-owned reusable workspace for [`solve_sparse_rhs_lower`], [`solve_sparse_rhs_upper`],
/// and [`solve_sparse_rhs_lu`].
///
/// Maintains an always-zero scatter accumulator, monotonic `u64` DFS timestamp marks (avoiding
/// `O(n)` clears per solve), output buffers, and optional cached transpose indices for adjoint /
/// transpose solves so warm calls execute in strictly `O(|reach(b)|)` time with **zero heap
/// allocations**.
#[derive(Clone, Debug)]
pub struct SparseRhsWorkspace<T: KernelScalar> {
    pub(super) x: Vec<T>,
    pub(super) x_global: Vec<T>,
    pub(super) mark: Vec<u64>,
    pub(super) mark_tag: u64,
    pub(super) row_mark: Vec<u64>,
    pub(super) row_tag: u64,
    pub(super) dfs_stack: Vec<usize>,
    pub(super) dfs_ptr: Vec<usize>,
    pub(super) reach: Vec<usize>,
    pub(super) reach_l: Vec<usize>,
    pub(super) seeds: Vec<usize>,
    pub(super) block_head: Vec<usize>,
    pub(super) next_in_block: Vec<usize>,
    pub(super) active_blocks: Vec<usize>,
    pub(super) out_indices: Vec<usize>,
    pub(super) out_values: Vec<T>,
    pub(super) tri_trans_cache: PatternTransposeCache,
    pub(super) lu_cache: LuReachCache,
}

impl<T: KernelScalar> Default for SparseRhsWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SparseRhsWorkspace<T> {
    /// Construct an empty workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            x: Vec::new(),
            x_global: Vec::new(),
            mark: Vec::new(),
            mark_tag: 0,
            row_mark: Vec::new(),
            row_tag: 0,
            dfs_stack: Vec::new(),
            dfs_ptr: Vec::new(),
            reach: Vec::new(),
            reach_l: Vec::new(),
            seeds: Vec::new(),
            block_head: Vec::new(),
            next_in_block: Vec::new(),
            active_blocks: Vec::new(),
            out_indices: Vec::new(),
            out_values: Vec::new(),
            tri_trans_cache: PatternTransposeCache {
                valid: false,
                pattern_hash: 0,
                n: 0,
                nnz: 0,
                ptrs: Vec::new(),
                indices: Vec::new(),
                val_offsets: Vec::new(),
                diag_offsets: Vec::new(),
            },
            lu_cache: LuReachCache {
                plan_ptr: 0,
                pattern_epoch: 0,
                n: 0,
                has_transpose: false,
                inv_sym_row_perm: Vec::new(),
                block_of: Vec::new(),
                off_t_ptrs: Vec::new(),
                off_t_cols: Vec::new(),
                off_t_val_offsets: Vec::new(),
                blocks: Vec::new(),
            },
        }
    }

    /// Pre-allocate all working vectors for systems up to order `n`.
    pub fn with_capacity(n: usize) -> Self {
        let mut ws = Self::new();
        ws.ensure_dim(n, n);
        ws
    }

    /// Pre-cache the transpose adjacency of a triangular `pattern` so warm
    /// [`solve_sparse_rhs_lower`] / [`solve_sparse_rhs_upper`] transpose solves allocate zero
    /// heap memory.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square.
    pub fn prepare_triangular_transpose<I: SparseIndex>(
        &mut self,
        pattern: &CompressedPattern<I>,
    ) -> Result<(), SolveError> {
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = pattern.nrows();
        self.ensure_dim(n, n);
        self.ensure_tri_transpose(
            n,
            pattern.nnz(),
            pattern.pattern_hash(),
            pattern.ptrs(),
            pattern.indices(),
        );

        Ok(())
    }

    /// Pre-cache metadata (and optionally transpose `L`/`U`/`off` adjacencies) for `lu` so warm
    /// [`solve_sparse_rhs_lu`] calls allocate zero heap memory.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `lu` has invalid factors.
    pub fn prepare_lu<I: SparseIndex>(
        &mut self,
        lu: &SparseLu<T, I>,
        include_transpose: bool,
    ) -> Result<(), SolveError> {
        let numeric = lu.numeric();
        let sym = lu.symbolic();
        numeric.check_factors(sym)?;
        self.ensure_dim(sym.nrows(), sym.num_blocks());
        self.ensure_lu_cache(lu, include_transpose);
        Ok(())
    }

    pub(super) fn ensure_dim(&mut self, n: usize, num_blocks: usize) {
        if self.x.len() < n {
            self.x.resize(n, T::ZERO);
        }

        if self.x_global.len() < n {
            self.x_global.resize(n, T::ZERO);
        }

        if self.mark.len() < n {
            self.mark.resize(n, 0);
        }

        if self.row_mark.len() < n {
            self.row_mark.resize(n, 0);
        }

        if self.dfs_stack.len() < n {
            self.dfs_stack.resize(n, 0);
        }

        if self.dfs_ptr.len() < n {
            self.dfs_ptr.resize(n, 0);
        }

        if self.reach.len() < n {
            self.reach.resize(n, 0);
        }

        if self.reach_l.capacity() < n {
            self.reach_l.reserve(n - self.reach_l.capacity());
        }

        if self.seeds.capacity() < n {
            self.seeds.reserve(n - self.seeds.capacity());
        }

        if self.block_head.len() < num_blocks {
            self.block_head.resize(num_blocks, NONE);
        }

        if self.next_in_block.len() < n {
            self.next_in_block.resize(n, NONE);
        }

        if self.active_blocks.capacity() < num_blocks {
            self.active_blocks
                .reserve(num_blocks - self.active_blocks.capacity());
        }

        if self.out_indices.capacity() < n {
            self.out_indices.reserve(n - self.out_indices.capacity());
        }

        if self.out_values.capacity() < n {
            self.out_values.reserve(n - self.out_values.capacity());
        }
    }

    #[inline]
    pub(super) fn next_mark_tag(&mut self, len: usize) -> u64 {
        if self.mark_tag == u64::MAX {
            self.mark[..len].fill(0);
            self.mark_tag = 1;
        } else {
            self.mark_tag += 1;
        }
        self.mark_tag
    }

    #[inline]
    pub(super) fn next_row_tag(&mut self, len: usize) -> u64 {
        if self.row_tag == u64::MAX {
            self.row_mark[..len].fill(0);
            self.row_tag = 1;
        } else {
            self.row_tag += 1;
        }
        self.row_tag
    }

    pub(super) fn ensure_tri_transpose<I: SparseIndex>(
        &mut self,
        n: usize,
        nnz: usize,
        pattern_hash: u128,
        ptrs: &[I],
        indices: &[I],
    ) {
        if self.tri_trans_cache.valid
            && self.tri_trans_cache.pattern_hash == pattern_hash
            && self.tri_trans_cache.n == n
            && self.tri_trans_cache.nnz == nnz
        {
            return;
        }

        let mut counts = vec![0usize; n];
        let mut diag_offsets = vec![NONE; n];

        for lane in 0..n {
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();

            for (off, &minor_i) in indices[start..end].iter().enumerate() {
                let minor = minor_i.to_usize();
                counts[minor] += 1;

                if minor == lane {
                    diag_offsets[lane] = start + off;
                }
            }
        }

        let mut t_ptrs = Vec::with_capacity(n + 1);
        t_ptrs.push(0);
        let mut total = 0usize;

        for &c in &counts {
            total += c;
            t_ptrs.push(total);
        }

        let mut t_indices = vec![0usize; total];
        let mut t_val_offsets = vec![0usize; total];
        let mut cursor = t_ptrs[..n].to_vec();

        // Iterating `lane = 0..n` naturally keeps `t_indices` sorted ascending in every lane.
        for lane in 0..n {
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();

            for (off, &minor_i) in indices[start..end].iter().enumerate() {
                let minor = minor_i.to_usize();
                let dst = cursor[minor];
                t_indices[dst] = lane;
                t_val_offsets[dst] = start + off;
                cursor[minor] = dst + 1;
            }
        }

        self.tri_trans_cache = PatternTransposeCache {
            valid: true,
            pattern_hash,
            n,
            nnz,
            ptrs: t_ptrs,
            indices: t_indices,
            val_offsets: t_val_offsets,
            diag_offsets,
        };
    }

    pub(super) fn ensure_lu_cache<I: SparseIndex>(
        &mut self,
        lu: &SparseLu<T, I>,
        need_transpose: bool,
    ) {
        let sym = lu.symbolic();
        let num = lu.numeric();
        let plan_ptr = std::sync::Arc::as_ptr(&sym.plan) as usize;
        let epoch = num.pattern_epoch;
        let n = sym.nrows();

        let base_valid = self.lu_cache.plan_ptr == plan_ptr
            && self.lu_cache.pattern_epoch == epoch
            && self.lu_cache.n == n;

        if base_valid && (!need_transpose || self.lu_cache.has_transpose) {
            return;
        }

        if !base_valid {
            self.lu_cache.plan_ptr = plan_ptr;
            self.lu_cache.pattern_epoch = epoch;
            self.lu_cache.n = n;
            self.lu_cache.has_transpose = false;

            self.lu_cache.inv_sym_row_perm.clear();
            self.lu_cache.inv_sym_row_perm.resize(n, 0);
            for (ord_r, &orig_r) in sym.row_perm().iter().enumerate() {
                self.lu_cache.inv_sym_row_perm[orig_r] = ord_r;
            }

            self.lu_cache.block_of.clear();
            self.lu_cache.block_of.resize(n, 0);
            let offsets = sym.block_offsets();
            for b in 0..sym.num_blocks() {
                self.lu_cache.block_of[offsets[b]..offsets[b + 1]].fill(b);
            }
        }

        if need_transpose && !self.lu_cache.has_transpose {
            build_lu_transpose_cache(sym, num, &mut self.lu_cache);
            self.lu_cache.has_transpose = true;
        }
    }
}

fn build_lu_transpose_cache<T: KernelScalar, I: SparseIndex>(
    sym: &SymbolicLu<I>,
    num: &crate::lu::NumericLu<T, I>,
    cache: &mut LuReachCache,
) {
    let n = sym.nrows();

    // Transpose `off` (strictly upper BTF CSC -> strictly lower BTF CSR / `off^T` CSC).
    let mut off_counts = vec![0usize; n];
    for k in 0..n {
        for &r_i in &sym.off_rows[sym.off_ptrs[k]..sym.off_ptrs[k + 1]] {
            off_counts[r_i.to_usize()] += 1;
        }
    }

    let mut off_t_ptrs = Vec::with_capacity(n + 1);
    off_t_ptrs.push(0);
    let mut off_total = 0usize;
    for &c in &off_counts {
        off_total += c;
        off_t_ptrs.push(off_total);
    }

    let mut off_t_cols = vec![0usize; off_total];
    let mut off_t_val_offsets = vec![0usize; off_total];
    let mut cursor = off_t_ptrs[..n].to_vec();

    for k in 0..n {
        let s = sym.off_ptrs[k];
        let e = sym.off_ptrs[k + 1];

        for (local, &r_i) in sym.off_rows[s..e].iter().enumerate() {
            let r = r_i.to_usize();
            let dst = cursor[r];
            off_t_cols[dst] = k;
            off_t_val_offsets[dst] = s + local;
            cursor[r] = dst + 1;
        }
    }

    cache.off_t_ptrs = off_t_ptrs;
    cache.off_t_cols = off_t_cols;
    cache.off_t_val_offsets = off_t_val_offsets;

    cache.blocks.clear();
    cache.blocks.reserve(num.blocks.len());

    for blk in &num.blocks {
        match blk {
            BlockNumeric::Singleton { .. } => cache.blocks.push(None),
            BlockNumeric::Factor(bf) => {
                cache.blocks.push(Some(build_block_transpose_cache(bf)));
            }
        }
    }
}

fn build_block_transpose_cache<T: KernelScalar, I: SparseIndex>(
    bf: &BlockFactor<T, I>,
) -> BlockTransposeCache {
    let bs = bf.size;

    let (l_t_ptrs, l_t_cols, l_t_val_offsets) = transpose_factor_csc(bs, &bf.l_ptrs, &bf.l_indices);
    let (u_t_ptrs, u_t_cols, u_t_val_offsets) = transpose_factor_csc(bs, &bf.u_ptrs, &bf.u_indices);

    BlockTransposeCache {
        l_t_ptrs,
        l_t_cols,
        l_t_val_offsets,
        u_t_ptrs,
        u_t_cols,
        u_t_val_offsets,
    }
}

fn transpose_factor_csc<I: SparseIndex>(
    bs: usize,
    ptrs: &[usize],
    indices: &[I],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; bs];

    for col in 0..bs {
        for &r_i in &indices[ptrs[col]..ptrs[col + 1]] {
            counts[r_i.to_usize()] += 1;
        }
    }

    let mut t_ptrs = Vec::with_capacity(bs + 1);
    t_ptrs.push(0);
    let mut total = 0usize;

    for &c in &counts {
        total += c;
        t_ptrs.push(total);
    }

    let mut t_cols = vec![0usize; total];
    let mut t_val_offsets = vec![0usize; total];
    let mut cursor = t_ptrs[..bs].to_vec();

    for col in 0..bs {
        let s = ptrs[col];
        let e = ptrs[col + 1];

        for (local, &r_i) in indices[s..e].iter().enumerate() {
            let r = r_i.to_usize();
            let dst = cursor[r];
            t_cols[dst] = col;
            t_val_offsets[dst] = s + local;
            cursor[r] = dst + 1;
        }
    }

    (t_ptrs, t_cols, t_val_offsets)
}

/// Non-recursive Gilbert–Peierls DFS reachability on a directed graph stored in compressed
/// adjacency form `(ptrs, indices)`.
///
/// Starting from `seeds`, writes all reachable nodes in reverse-DFS topological post-order into
/// `reach_out[top..n]` and returns `top` (so `&reach_out[top..n]` is ordered with dependencies
/// before dependents). Touches strictly `O(|reach| + edges_out(reach))` entries with **zero heap
/// allocations**.
#[allow(clippy::too_many_arguments)]
pub fn dfs_reach<I: SparseIndex>(
    n: usize,
    ptrs: &[usize],
    indices: &[I],
    seeds: &[usize],
    mark: &mut [u64],
    mark_tag: u64,
    dfs_stack: &mut [usize],
    dfs_ptr: &mut [usize],
    reach_out: &mut [usize],
) -> usize {
    let mut top = n;

    for &seed in seeds {
        if seed >= n || mark[seed] == mark_tag {
            continue;
        }

        mark[seed] = mark_tag;
        dfs_stack[0] = seed;
        dfs_ptr[0] = ptrs[seed];
        let mut sp = 1usize;

        while sp > 0 {
            let u = dfs_stack[sp - 1];
            let mut p = dfs_ptr[sp - 1];
            let end = ptrs[u + 1];
            let mut pushed = false;

            while p < end {
                let v = indices[p].to_usize();
                p += 1;

                if v < n && mark[v] != mark_tag {
                    dfs_ptr[sp - 1] = p;
                    mark[v] = mark_tag;
                    dfs_stack[sp] = v;
                    dfs_ptr[sp] = ptrs[v];
                    sp += 1;
                    pushed = true;
                    break;
                }
            }

            if !pushed {
                sp -= 1;
                top -= 1;
                reach_out[top] = u;
            }
        }
    }

    top
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dfs_reach_tri_csc<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    eff_side: Side,
    seeds: &[usize],
    mark: &mut [u64],
    mark_tag: u64,
    dfs_stack: &mut [usize],
    dfs_ptr: &mut [usize],
    reach_out: &mut [usize],
) -> usize {
    let mut top = n;

    for &seed in seeds {
        if seed >= n || mark[seed] == mark_tag {
            continue;
        }

        let (start_p, _) = strict_tri_bounds(ptrs, indices, seed, eff_side);
        mark[seed] = mark_tag;
        dfs_stack[0] = seed;
        dfs_ptr[0] = start_p;
        let mut sp = 1usize;

        while sp > 0 {
            let u = dfs_stack[sp - 1];
            let mut p = dfs_ptr[sp - 1];
            let (_, end_p) = strict_tri_bounds(ptrs, indices, u, eff_side);
            let mut pushed = false;

            while p < end_p {
                let v = indices[p].to_usize();
                p += 1;

                if v < n && mark[v] != mark_tag {
                    dfs_ptr[sp - 1] = p;
                    let (child_start, _) = strict_tri_bounds(ptrs, indices, v, eff_side);
                    mark[v] = mark_tag;
                    dfs_stack[sp] = v;
                    dfs_ptr[sp] = child_start;
                    sp += 1;
                    pushed = true;
                    break;
                }
            }

            if !pushed {
                sp -= 1;
                top -= 1;
                reach_out[top] = u;
            }
        }
    }

    top
}

#[inline]
pub(super) fn strict_tri_bounds<I: SparseIndex>(
    ptrs: &[I],
    indices: &[I],
    col: usize,
    eff_side: Side,
) -> (usize, usize) {
    let cs = ptrs[col].to_usize();
    let ce = ptrs[col + 1].to_usize();
    let slice = &indices[cs..ce];

    match eff_side {
        Side::Lower => {
            let off = slice.partition_point(|r| r.to_usize() <= col);
            (cs + off, ce)
        }
        Side::Upper => {
            let off = slice.partition_point(|r| r.to_usize() < col);
            (cs, cs + off)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dfs_reach_tri_cached(
    n: usize,
    ptrs: &[usize],
    indices: &[usize],
    eff_side: Side,
    seeds: &[usize],
    mark: &mut [u64],
    mark_tag: u64,
    dfs_stack: &mut [usize],
    dfs_ptr: &mut [usize],
    reach_out: &mut [usize],
) -> usize {
    let mut top = n;

    let bounds = |col: usize| -> (usize, usize) {
        let cs = ptrs[col];
        let ce = ptrs[col + 1];
        let slice = &indices[cs..ce];

        match eff_side {
            Side::Lower => {
                let off = slice.partition_point(|&r| r <= col);
                (cs + off, ce)
            }
            Side::Upper => {
                let off = slice.partition_point(|&r| r < col);
                (cs, cs + off)
            }
        }
    };

    for &seed in seeds {
        if seed >= n || mark[seed] == mark_tag {
            continue;
        }

        let (start_p, _) = bounds(seed);
        mark[seed] = mark_tag;
        dfs_stack[0] = seed;
        dfs_ptr[0] = start_p;
        let mut sp = 1usize;

        while sp > 0 {
            let u = dfs_stack[sp - 1];
            let mut p = dfs_ptr[sp - 1];
            let (_, end_p) = bounds(u);
            let mut pushed = false;

            while p < end_p {
                let v = indices[p];
                p += 1;

                if v < n && mark[v] != mark_tag {
                    dfs_ptr[sp - 1] = p;
                    let (child_start, _) = bounds(v);
                    mark[v] = mark_tag;
                    dfs_stack[sp] = v;
                    dfs_ptr[sp] = child_start;
                    sp += 1;
                    pushed = true;
                    break;
                }
            }

            if !pushed {
                sp -= 1;
                top -= 1;
                reach_out[top] = u;
            }
        }
    }

    top
}
