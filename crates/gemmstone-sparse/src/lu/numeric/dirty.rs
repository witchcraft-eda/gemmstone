//! Subtree-dirty partial refactorization (`refactor_dirty_columns`) for [`crate::SparseLu`].
//!
//! Given a subset of modified original columns `dirty_cols`, computes their exact forward
//! elimination-tree / `U`-factor dependency closure (`dirty_ancestors`), refactorizes **only**
//! those columns in place using caller-owned [`DirtyRefactorWorkspace`] (**zero warm-loop heap
//! allocations**), and leaves every untouched column and subtree strictly bit-for-bit identical.
#![forbid(unsafe_code)]

use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use crate::lu::symbolic::BlockSymbolic;
use crate::lu::{NumericLuOptions, RefactorStatus, SymbolicLu};
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, MemStack, One, SolveError, StructureError, Zero,
};

use super::{
    BlockFactor, BlockInput, BlockNumeric, NumericLu, RefactorTols, UNPIVOTED, div_with_inv,
    fast_mag, fast_mag_in_range, fast_tol, next_pattern_epoch, safe_inv_diag, safe_inv_diag_from,
    validate_square_pattern,
};

/// Summary statistics returned by [`crate::SparseLu::refactor_dirty_columns`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRefactorReport {
    /// Whether existing pivots were reused or one or more dirty blocks repivoted.
    pub status: RefactorStatus,
    /// Total number of columns `n` in the factored matrix.
    pub total_cols: usize,
    /// Number of unique modified original input columns supplied by the caller.
    pub dirty_input_cols: usize,
    /// Number of columns actually refactorized (dirty inputs plus their `U`/etree ancestors).
    pub refactored_cols: usize,
    /// Number of columns completely untouched and preserved bit-identically (`total_cols - refactored_cols`).
    pub skipped_cols: usize,
    /// Number of BTF diagonal blocks touched.
    pub dirty_blocks: usize,
    /// Total number of BTF diagonal blocks in the symbolic decomposition.
    pub total_blocks: usize,
}

#[derive(Clone, Debug)]
struct BlockURowCache {
    u_row_ptrs: Vec<usize>,
    u_row_cols: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
struct CachedDependencyGraph {
    plan_ptr: usize,
    pattern_epoch: u64,
    n: usize,
    block_of: Vec<usize>,
    block_u_rows: Vec<Option<BlockURowCache>>,
}

/// Caller-owned reusable workspace for [`crate::SparseLu::refactor_dirty_columns`].
///
/// Caches the per-block reverse `U` dependency adjacency keyed by `(plan, pattern_epoch)` so
/// repeated warm partial refactors execute with **zero heap allocations** and strictly
/// `O(|dirty_ancestors|)` work.
#[derive(Clone, Debug)]
pub struct DirtyRefactorWorkspace<T: KernelScalar> {
    x: Vec<T>,
    col_mark: Vec<u64>,
    col_tag: u64,
    queue: Vec<usize>,
    dirty_local: Vec<usize>,
    dirty_pairs: Vec<(usize, usize)>,
    cache: CachedDependencyGraph,
}

impl<T: KernelScalar> Default for DirtyRefactorWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> DirtyRefactorWorkspace<T> {
    /// Construct an empty workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            x: Vec::new(),
            col_mark: Vec::new(),
            col_tag: 0,
            queue: Vec::new(),
            dirty_local: Vec::new(),
            dirty_pairs: Vec::new(),
            cache: CachedDependencyGraph {
                plan_ptr: 0,
                pattern_epoch: 0,
                n: 0,
                block_of: Vec::new(),
                block_u_rows: Vec::new(),
            },
        }
    }

    /// Pre-build the dependency cache and reserve all scratch buffers for `lu` so the very first
    /// warm [`crate::SparseLu::refactor_dirty_columns`] call allocates zero bytes on the heap.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if `lu` is invalid.
    pub fn prepare<I: SparseIndex>(
        &mut self,
        lu: &crate::SparseLu<T, I>,
    ) -> Result<(), SolveError> {
        let numeric = lu.numeric();
        let symbolic = lu.symbolic();
        numeric.check_factors(symbolic)?;
        self.ensure_cache(numeric, symbolic);
        Ok(())
    }

    fn ensure_cache<I: SparseIndex>(&mut self, numeric: &NumericLu<T, I>, sym: &SymbolicLu<I>) {
        let plan_ptr = std::sync::Arc::as_ptr(&sym.plan) as usize;
        let epoch = numeric.pattern_epoch;
        let n = sym.nrows();
        let max_bs = sym.max_block_size();

        if self.x.len() < max_bs {
            self.x.resize(max_bs, T::ZERO);
        }

        if self.col_mark.len() < max_bs {
            self.col_mark.resize(max_bs, 0);
        }

        if self.queue.capacity() < max_bs {
            self.queue.reserve(max_bs - self.queue.capacity());
        }

        if self.dirty_local.capacity() < max_bs {
            self.dirty_local
                .reserve(max_bs - self.dirty_local.capacity());
        }

        if self.dirty_pairs.capacity() < n {
            self.dirty_pairs.reserve(n - self.dirty_pairs.capacity());
        }

        if self.cache.plan_ptr == plan_ptr && self.cache.pattern_epoch == epoch && self.cache.n == n
        {
            return;
        }

        self.cache.plan_ptr = plan_ptr;
        self.cache.pattern_epoch = epoch;
        self.cache.n = n;

        self.cache.block_of.clear();
        self.cache.block_of.resize(n, 0);
        let offsets = sym.block_offsets();
        for b in 0..sym.num_blocks() {
            self.cache.block_of[offsets[b]..offsets[b + 1]].fill(b);
        }

        self.cache.block_u_rows.clear();
        self.cache.block_u_rows.reserve(numeric.blocks.len());

        for blk in &numeric.blocks {
            match blk {
                BlockNumeric::Singleton { .. } => self.cache.block_u_rows.push(None),
                BlockNumeric::Factor(bf) => {
                    self.cache.block_u_rows.push(Some(build_u_row_cache(bf)));
                }
            }
        }
    }

    #[inline]
    fn next_tag(&mut self, len: usize) -> u64 {
        if self.col_tag == u64::MAX {
            self.col_mark[..len].fill(0);
            self.col_tag = 1;
        } else {
            self.col_tag += 1;
        }
        self.col_tag
    }
}

fn build_u_row_cache<T: KernelScalar, I: SparseIndex>(bf: &BlockFactor<T, I>) -> BlockURowCache {
    let bs = bf.size;
    let mut counts = vec![0usize; bs];

    for k in 0..bs {
        for &j_idx in &bf.u_indices[bf.u_ptrs[k]..bf.u_ptrs[k + 1]] {
            counts[j_idx.to_usize()] += 1;
        }
    }

    let mut u_row_ptrs = Vec::with_capacity(bs + 1);
    u_row_ptrs.push(0);
    let mut total = 0usize;

    for &c in &counts {
        total += c;
        u_row_ptrs.push(total);
    }

    let mut u_row_cols = vec![0usize; total];
    let mut cursor = u_row_ptrs[..bs].to_vec();

    for k in 0..bs {
        for &j_idx in &bf.u_indices[bf.u_ptrs[k]..bf.u_ptrs[k + 1]] {
            let j = j_idx.to_usize();
            let dst = cursor[j];
            u_row_cols[dst] = k;
            cursor[j] = dst + 1;
        }
    }

    BlockURowCache {
        u_row_ptrs,
        u_row_cols,
    }
}

/// Mark all columns reachable from `seeds` in the block's `U` dependency DAG (which coincides with
/// elimination-tree ancestors on symmetric-pattern / MNA matrices and is exact on general
/// unsymmetric pivoted blocks), storing sorted local column indices in `dirty_local`.
fn collect_dirty_ancestors_in_block(
    u_rows: &BlockURowCache,
    bs: usize,
    seeds: &[(usize, usize)],
    col_mark: &mut [u64],
    tag: u64,
    queue: &mut Vec<usize>,
    dirty_local: &mut Vec<usize>,
) {
    queue.clear();
    dirty_local.clear();

    for &(_, local_c) in seeds {
        if local_c < bs && col_mark[local_c] != tag {
            col_mark[local_c] = tag;
            queue.push(local_c);
            dirty_local.push(local_c);
        }
    }

    let mut head = 0usize;

    while head < queue.len() {
        let j = queue[head];
        head += 1;

        let start = u_rows.u_row_ptrs[j];
        let end = u_rows.u_row_ptrs[j + 1];

        for &k in &u_rows.u_row_cols[start..end] {
            if col_mark[k] != tag {
                col_mark[k] = tag;
                queue.push(k);
                dirty_local.push(k);
            }
        }
    }

    dirty_local.sort_unstable();
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Refactorize **only** the sorted local columns in `dirty_cols` in place, leaving all other
    /// columns of `L`, `U`, `u_diag`, and `u_inv_diag` untouched and bit-identical.
    ///
    /// Returns `Ok(true)` if any dirty column violated pivot stability and requires a full block
    /// repivot.
    #[allow(clippy::too_many_arguments)]
    fn refactor_dirty_subset(
        &mut self,
        col_ptrs: &[usize],
        local_rows: &[I],
        src_indices: &[usize],
        mat_values: &[T],
        dirty_cols: &[usize],
        tols: RefactorTols<T::Real>,
        x: &mut [T],
        exec: Executor<'_>,
    ) -> Result<bool, SolveError> {
        let n = self.size;

        if self.inv_row_perm.len() != n {
            self.inv_row_perm.resize(n, UNPIVOTED);
            self.inv_row_perm.fill(UNPIVOTED);
            for (k, &orig_r) in self.row_perm.iter().enumerate() {
                if orig_r < n {
                    self.inv_row_perm[orig_r] = k;
                }
            }
        }

        // Disable supernodal dense panel cache since we update the CSC L/U arrays directly.
        self.snode_plan.enabled = false;

        let RefactorTols {
            piv_tol,
            refac_tol,
            min_piv,
        } = tols;
        let piv_tol_m = fast_tol::<T>(piv_tol);
        let refac_tol_m = fast_tol::<T>(refac_tol);
        let min_piv_m = fast_tol::<T>(min_piv);

        let use_tape = self.tape.valid && self.tape.source_id == 0;
        let scatter_pairs = &self.tape.scatter_pairs;

        for (step_idx, &k) in dirty_cols.iter().enumerate() {
            if step_idx.is_multiple_of(64) {
                exec.check_cancelled()?;
            }

            let c_start = col_ptrs[k];
            let c_end = col_ptrs[k + 1];
            let mut col_max_m = T::Real::ZERO;

            if use_tape {
                for &(src, piv_r) in &scatter_pairs[c_start..c_end] {
                    let v = mat_values[src as usize];

                    if !v.is_finite() {
                        x[..n].fill(T::ZERO);
                        return Err(SolveError::NonFinite);
                    }

                    let a = fast_mag(v);

                    if a > col_max_m {
                        col_max_m = a;
                    }

                    x[piv_r as usize] = v;
                }
            } else {
                for pos in c_start..c_end {
                    let v = mat_values[src_indices[pos]];

                    if !v.is_finite() {
                        x[..n].fill(T::ZERO);
                        return Err(SolveError::NonFinite);
                    }

                    let a = fast_mag(v);

                    if a > col_max_m {
                        col_max_m = a;
                    }

                    let piv_r = self.inv_row_perm[local_rows[pos].to_usize()];

                    if piv_r >= n {
                        x[..n].fill(T::ZERO);
                        return Ok(true);
                    }

                    x[piv_r] = v;
                }
            }

            let mut nonfinite = false;
            let us = self.u_ptrs[k];
            let ue = self.u_ptrs[k + 1];

            for u_pos in us..ue {
                let j = self.u_indices[u_pos].to_usize();
                let xj = x[j];
                x[j] = T::ZERO;

                if !xj.is_finite() {
                    nonfinite = true;
                }

                self.u_values[u_pos] = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;
                let ls = self.l_ptrs[j];
                let le = self.l_ptrs[j + 1];

                for (&l_idx, &lv) in self.l_indices[ls..le].iter().zip(&self.l_values[ls..le]) {
                    let i = l_idx.to_usize();
                    x[i] = Arithmetic::mul_add(lv, neg_xj, x[i]);
                }
            }

            let diag = x[k];
            x[k] = T::ZERO;

            if nonfinite || !diag.is_finite() || diag == T::ZERO {
                x[..n].fill(T::ZERO);
                return Ok(true);
            }

            let diag_m = fast_mag(diag);
            let col_fast_ok = fast_mag_in_range::<T>(diag_m, col_max_m, T::Real::ZERO, min_piv);

            if col_fast_ok {
                if diag_m < min_piv_m || diag_m < refac_tol_m * col_max_m {
                    x[..n].fill(T::ZERO);
                    return Ok(true);
                }
            } else {
                let diag_abs = diag.abs();
                let mut col_max = T::Real::ZERO;

                for pos in c_start..c_end {
                    let a = mat_values[src_indices[pos]].abs();

                    if a > col_max {
                        col_max = a;
                    }
                }

                if diag_abs < min_piv || diag_abs < refac_tol * col_max {
                    x[..n].fill(T::ZERO);
                    return Ok(true);
                }
            }

            self.u_diag[k] = diag;
            let inv_diag = KernelScalar::div_fast(T::ONE, diag);
            let safe_inv = safe_inv_diag_from(diag, inv_diag);
            self.u_inv_diag[k] = safe_inv;

            let l_start = self.l_ptrs[k];
            let l_end = self.l_ptrs[k + 1];
            let mut max_below_m = T::Real::ZERO;
            let mut need_exact_below = !T::IS_REAL && !col_fast_ok;
            let mut l_nonfinite = false;

            if safe_inv != T::ZERO {
                for (&r_idx, l_slot) in self.l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut self.l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize();
                    let xi = x[i];
                    x[i] = T::ZERO;

                    let a = fast_mag(xi);

                    if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = KernelScalar::mul_fast(xi, safe_inv);

                    if !val.is_finite() {
                        l_nonfinite = true;
                    }

                    *l_slot = val;
                }
            } else {
                let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;

                for (&r_idx, l_slot) in self.l_indices[l_start..l_end]
                    .iter()
                    .zip(&mut self.l_values[l_start..l_end])
                {
                    let i = r_idx.to_usize();
                    let xi = x[i];
                    x[i] = T::ZERO;

                    let a = fast_mag(xi);

                    if a > max_below_m {
                        max_below_m = a;
                    }

                    let val = div_with_inv(xi, diag, inv_diag, use_mul);

                    if !val.is_finite() {
                        l_nonfinite = true;
                    }

                    *l_slot = val;
                }
            }

            if l_nonfinite {
                return Ok(true);
            }

            if !need_exact_below && !fast_mag_in_range::<T>(diag_m, col_max_m, max_below_m, min_piv)
            {
                need_exact_below = true;
            }

            if max_below_m > T::Real::ZERO {
                if !need_exact_below {
                    if diag_m < piv_tol_m * max_below_m {
                        return Ok(true);
                    }
                } else {
                    let diag_abs = diag.abs();
                    let mut max_l_abs = T::Real::ZERO;

                    for &lv in &self.l_values[l_start..l_end] {
                        let a = lv.abs();

                        if a > max_l_abs {
                            max_l_abs = a;
                        }
                    }

                    // Since `lv = xi / diag`, `diag_abs < piv_tol * max_below` iff `piv_tol * max_l_abs > 1`.
                    if !max_l_abs.is_finite()
                        || (piv_tol * max_l_abs > T::Real::ONE && diag_abs > T::Real::ZERO)
                    {
                        return Ok(true);
                    }
                }
            }
        }

        Ok(false)
    }
}

impl<T: KernelScalar, I: SparseIndex> NumericLu<T, I> {
    /// Compute the exact set of original column indices affected when `dirty_cols` are modified
    /// (the modified columns plus all elimination-tree / `U`-factor ancestors).
    pub(crate) fn dirty_ancestors(
        &self,
        symbolic: &SymbolicLu<I>,
        dirty_cols: &[usize],
        work: &mut DirtyRefactorWorkspace<T>,
    ) -> Result<Vec<usize>, SolveError> {
        self.check_factors(symbolic)?;
        work.ensure_cache(self, symbolic);

        let n = self.n;
        let inv_col_perm = symbolic.inv_col_perm();
        let col_perm = symbolic.col_perm();
        let block_offsets = symbolic.block_offsets();

        work.dirty_pairs.clear();

        for &orig_c in dirty_cols {
            if orig_c >= n {
                return Err(StructureError::IndexOutOfBounds {
                    index: orig_c,
                    bound: n,
                }
                .into());
            }

            let ord_c = inv_col_perm[orig_c].to_usize();
            let b = work.cache.block_of[ord_c];
            let local_c = ord_c - block_offsets[b];
            work.dirty_pairs.push((b, local_c));
        }

        work.dirty_pairs.sort_unstable();
        work.dirty_pairs.dedup();

        let mut affected = Vec::new();
        let mut idx = 0usize;

        while idx < work.dirty_pairs.len() {
            let b = work.dirty_pairs[idx].0;
            let run_start = idx;

            while idx < work.dirty_pairs.len() && work.dirty_pairs[idx].0 == b {
                idx += 1;
            }

            let offset = block_offsets[b];
            let bs = block_offsets[b + 1] - offset;

            if work.cache.block_u_rows[b].is_some() {
                let tag = work.next_tag(bs);
                if let Some(u_rows) = work.cache.block_u_rows[b].as_ref() {
                    collect_dirty_ancestors_in_block(
                        u_rows,
                        bs,
                        &work.dirty_pairs[run_start..idx],
                        &mut work.col_mark,
                        tag,
                        &mut work.queue,
                        &mut work.dirty_local,
                    );
                }

                for &local_k in &work.dirty_local {
                    affected.push(col_perm[offset + local_k].to_usize());
                }
            } else {
                affected.push(col_perm[offset].to_usize());
            }
        }

        affected.sort_unstable();

        Ok(affected)
    }

    /// Snapshot `(u_col_values, u_diag, l_col_values)` for an original column `orig_col`
    /// (useful for verifying exact bit-identity of untouched columns).
    pub(crate) fn factor_column_snapshot(
        &self,
        symbolic: &SymbolicLu<I>,
        orig_col: usize,
    ) -> Result<(Vec<T>, T, Vec<T>), SolveError> {
        self.check_factors(symbolic)?;

        if orig_col >= self.n {
            return Err(StructureError::IndexOutOfBounds {
                index: orig_col,
                bound: self.n,
            }
            .into());
        }

        let ord_c = symbolic.inv_col_perm()[orig_col].to_usize();
        let offsets = symbolic.block_offsets();
        let b = offsets
            .partition_point(|&off| off <= ord_c)
            .saturating_sub(1);
        let local_c = ord_c - offsets[b];

        match &self.blocks[b] {
            BlockNumeric::Singleton { diag, .. } => Ok((Vec::new(), *diag, Vec::new())),
            BlockNumeric::Factor(bf) => Ok((
                bf.u_values[bf.u_ptrs[local_c]..bf.u_ptrs[local_c + 1]].to_vec(),
                bf.u_diag[local_c],
                bf.l_values[bf.l_ptrs[local_c]..bf.l_ptrs[local_c + 1]].to_vec(),
            )),
        }
    }

    /// Partial subtree-dirty refactorization updating **only** columns in `dirty_cols` and their
    /// elimination-tree / `U`-factor ancestors in place using `work` (**zero warm-loop heap
    /// allocations** when no block requires repivoting).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refactor_dirty_columns(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        dirty_cols: &[usize],
        work: &mut DirtyRefactorWorkspace<T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<DirtyRefactorReport, SolveError> {
        validate_square_pattern(mat, symbolic)?;
        self.check_factors(symbolic)?;
        exec.check_cancelled()?;

        let n = self.n;
        let total_blocks = symbolic.num_blocks();

        if n == 0 || dirty_cols.is_empty() {
            return Ok(DirtyRefactorReport {
                status: RefactorStatus::Reused,
                total_cols: n,
                dirty_input_cols: 0,
                refactored_cols: 0,
                skipped_cols: n,
                dirty_blocks: 0,
                total_blocks,
            });
        }

        work.ensure_cache(self, symbolic);

        let vals = mat.values();
        let inv_col_perm = symbolic.inv_col_perm();
        let block_offsets = symbolic.block_offsets();
        let off_ptrs = &symbolic.off_ptrs;
        let off_src = &symbolic.off_src_indices;

        work.dirty_pairs.clear();

        for &orig_c in dirty_cols {
            if orig_c >= n {
                return Err(StructureError::IndexOutOfBounds {
                    index: orig_c,
                    bound: n,
                }
                .into());
            }

            let ord_c = inv_col_perm[orig_c].to_usize();
            let b = work.cache.block_of[ord_c];
            let local_c = ord_c - block_offsets[b];
            work.dirty_pairs.push((b, local_c));
        }

        work.dirty_pairs.sort_unstable();
        work.dirty_pairs.dedup();
        let dirty_input_cols = work.dirty_pairs.len();

        // Update upper off-diagonal BTF entries strictly for dirty columns.
        for &(b, local_c) in &work.dirty_pairs {
            let ord_c = block_offsets[b] + local_c;
            let os = off_ptrs[ord_c];
            let oe = off_ptrs[ord_c + 1];

            for pos in os..oe {
                let v = vals[off_src[pos]];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                self.off_values[pos] = v;
            }
        }

        let tols = RefactorTols {
            piv_tol: T::Real::from_f64(options.pivot_tolerance),
            refac_tol: T::Real::from_f64(options.refactor_pivot_tolerance),
            min_piv: T::Real::from_f64(options.min_pivot_abs),
        };
        let min_piv = tols.min_piv;

        let mut any_repivoted = false;
        let mut refactored_cols = 0usize;
        let mut dirty_blocks = 0usize;
        let mut idx = 0usize;

        while idx < work.dirty_pairs.len() {
            exec.check_cancelled()?;
            let b = work.dirty_pairs[idx].0;
            let run_start = idx;

            while idx < work.dirty_pairs.len() && work.dirty_pairs[idx].0 == b {
                idx += 1;
            }

            dirty_blocks += 1;

            match (&symbolic.blocks[b], &mut self.blocks[b]) {
                (
                    BlockSymbolic::Singleton { offset, diag_src },
                    BlockNumeric::Singleton { diag, inv_diag },
                ) => {
                    let Some(src) = *diag_src else {
                        self.valid = false;
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    };

                    let v = vals[src];

                    if !v.is_finite() {
                        self.valid = false;
                        return Err(SolveError::NonFinite);
                    }

                    if v == T::ZERO || (min_piv > T::Real::ZERO && v.abs() < min_piv) {
                        self.valid = false;
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    }

                    *diag = v;
                    *inv_diag = safe_inv_diag(v);
                    refactored_cols += 1;
                }
                (
                    BlockSymbolic::Block {
                        offset,
                        size,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        supernodes,
                        etree_plan,
                        ..
                    },
                    BlockNumeric::Factor(bf),
                ) => {
                    let bs = *size;
                    let tag = work.next_tag(bs);

                    if let Some(u_rows) = work.cache.block_u_rows[b].as_ref() {
                        collect_dirty_ancestors_in_block(
                            u_rows,
                            bs,
                            &work.dirty_pairs[run_start..idx],
                            &mut work.col_mark,
                            tag,
                            &mut work.queue,
                            &mut work.dirty_local,
                        );
                    }

                    let needs_repivot = match bf.refactor_dirty_subset(
                        col_ptrs,
                        local_rows,
                        src_indices,
                        vals,
                        &work.dirty_local,
                        tols,
                        &mut work.x[..bs],
                        exec,
                    ) {
                        Ok(flag) => flag,
                        Err(e) => {
                            self.valid = false;
                            return Err(e);
                        }
                    };

                    if needs_repivot {
                        let input = BlockInput {
                            col_ptrs,
                            local_rows,
                            src_indices,
                            source_id: 0,
                            supernodes,
                            etree_plan,
                            mat_values: vals,
                        };

                        if let Err(e) = bf.factor_block(input, options, exec, stack) {
                            self.valid = false;
                            return Err(
                                e.map_pivot(|k| symbolic.col_perm()[*offset + k].to_usize())
                            );
                        }

                        any_repivoted = true;
                        refactored_cols += bs;
                    } else {
                        refactored_cols += work.dirty_local.len();
                    }
                }
                _ => return Err(SolveError::InvalidFactorization),
            }
        }

        if any_repivoted {
            self.pattern_epoch = next_pattern_epoch();
        }

        Ok(DirtyRefactorReport {
            status: if any_repivoted {
                RefactorStatus::Repivoted
            } else {
                RefactorStatus::Reused
            },
            total_cols: n,
            dirty_input_cols,
            refactored_cols,
            skipped_cols: n.saturating_sub(refactored_cols),
            dirty_blocks,
            total_blocks,
        })
    }
}
