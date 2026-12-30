//! Stages 2–4 of KLU-style sparse LU (`factor`, fast pattern-reusing `refactor`,
//! `solve_in_place`) supporting Block Triangular Form (BTF), `1 × 1` singleton bypass,
//! parallel independent BTF diagonal block factorization/refactorization via `Executor` fission,
//! and composable sparse `ProductAccumulator` backward error / iterative refinement.

mod diagnostics;
pub(crate) mod dirty;
mod etree_par;
mod scalar;
mod solve;
mod supernodal;
mod tape;

pub use diagnostics::{
    compressed_hermitian_norm_1, compressed_hermitian_norm_1_scratch_req,
    compressed_hermitian_norm_1_with_scratch, compressed_norm_1, compressed_norm_1_scratch_req,
    compressed_norm_1_with_scratch, sparse_backward_error_with_residuals,
    sparse_componentwise_backward_error, sparse_componentwise_backward_error_scratch_req,
    sparse_componentwise_backward_error_trans,
    sparse_componentwise_backward_error_trans_with_scratch,
    sparse_componentwise_backward_error_with_scratch,
};
pub use dirty::{DirtyRefactorReport, DirtyRefactorWorkspace};

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

static NEXT_PATTERN_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn next_pattern_epoch() -> u64 {
    NEXT_PATTERN_EPOCH.fetch_add(1, AtomicOrdering::Relaxed)
}

use crate::compressed::CompressedView;
use crate::coo::PatternSlots;
use crate::index::SparseIndex;
use crate::lu::symbolic::{BlockSymbolic, LuEtreeParallelPlan, MAX_SUPERNODE_PANEL};
use crate::lu::{NumericLuOptions, RefactorStatus, SymbolicLu};
use gemmstone_core::SolveError;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MemStack, StackReq, Zero,
};

use self::tape::{RefactorTape, SupernodalRefactorPlan};

const UNPIVOTED: usize = usize::MAX;

#[inline]
pub(super) fn div_with_inv<T: KernelScalar>(v: T, diag: T, inv_diag: T, use_mul: bool) -> T {
    if use_mul {
        let m = v * inv_diag;
        if m.is_finite() {
            m
        } else {
            KernelScalar::div_fast(v, diag)
        }
    } else {
        KernelScalar::div_fast(v, diag)
    }
}

#[inline]
pub(super) fn safe_inv_diag_from<T: KernelScalar>(diag: T, inv_diag: T) -> T {
    if !inv_diag.is_finite() || inv_diag == T::ZERO {
        return T::ZERO;
    }

    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let diag_max = diag.real().abs().max(diag.imag().abs());
    let inv_max = inv_diag.real().abs().max(inv_diag.imag().abs());

    if diag_max >= min_norm && inv_max >= min_norm {
        inv_diag
    } else {
        T::ZERO
    }
}

#[inline]
pub(super) fn safe_inv_diag<T: KernelScalar>(diag: T) -> T {
    safe_inv_diag_from(diag, KernelScalar::div_fast(T::ONE, diag))
}

/// Fast magnitude metric for pivot and column-scale comparisons:
/// - Real scalars: exact `|v|` (single `fabs` instruction).
/// - Complex scalars: `|v|² = re² + im²` (zero `sqrt`/`hypot`), paired with [`fast_mag_in_range`].
#[inline(always)]
pub(super) fn fast_mag<T: KernelScalar>(v: T) -> T::Real {
    if T::IS_REAL {
        v.real().abs()
    } else {
        v.abs_sq()
    }
}

/// True when squared complex magnitude `diag_m` and comparison maxima `(col_m, below_m)` are
/// safely within normal exponent range so squared comparisons are mathematically exact.
#[inline(always)]
pub(super) fn fast_mag_in_range<T: KernelScalar>(
    diag_m: T::Real,
    col_m: T::Real,
    below_m: T::Real,
    min_piv: T::Real,
) -> bool {
    if T::IS_REAL {
        return true;
    }

    let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
    let min_piv_ok = min_piv == T::Real::ZERO
        || ((min_piv * min_piv).is_finite() && min_piv * min_piv >= min_sq);

    diag_m.is_finite() && diag_m >= min_sq && col_m.is_finite() && below_m.is_finite() && min_piv_ok
}

/// Scale threshold factor for [`fast_mag`] (`tol` for real, `tol²` for complex).
#[inline(always)]
pub(super) fn fast_tol<T: KernelScalar>(tol: T::Real) -> T::Real {
    if T::IS_REAL { tol } else { tol * tol }
}

/// Read-only symbolic and value slice bundle describing one BTF diagonal block.
#[derive(Clone, Copy)]
struct BlockInput<'a, T: KernelScalar, I: SparseIndex> {
    col_ptrs: &'a [usize],
    local_rows: &'a [I],
    src_indices: &'a [usize],
    source_id: u64,
    supernodes: &'a [(usize, usize)],
    etree_plan: &'a LuEtreeParallelPlan,
    mat_values: &'a [T],
}

/// Pivot and refactorization stability thresholds converted to `T::Real`.
#[derive(Clone, Copy)]
struct RefactorTols<R> {
    piv_tol: R,
    refac_tol: R,
    min_piv: R,
}

#[derive(Clone, Debug)]
pub(crate) struct BlockFactor<T: KernelScalar, I: SparseIndex> {
    pub(crate) size: usize,
    pub(crate) l_ptrs: Vec<usize>,
    pub(crate) l_indices: Vec<I>,
    pub(crate) l_values: Vec<T>,
    pub(crate) u_ptrs: Vec<usize>,
    pub(crate) u_indices: Vec<I>,
    pub(crate) u_values: Vec<T>,
    pub(crate) u_diag: Vec<T>,
    /// Precomputed safe reciprocals `1 / u_diag[k]` (`T::ZERO` when out of normal range).
    pub(crate) u_inv_diag: Vec<T>,
    /// Local row permutation inside the diagonal block: `row_perm[k]` is block-local row at step `k`.
    pub(crate) row_perm: Vec<usize>,
    pub(crate) inv_row_perm: Vec<usize>,
    /// Pre-resolved branchless scatter/elimination tape for fast zero-alloc `refactor`.
    tape: RefactorTape,
    /// Supernodal `SME2` frontal plan for large 2D/3D PEX & coupled blocks.
    snode_plan: SupernodalRefactorPlan<T>,
    /// True when current pivots stay strictly inside their `LuEtreeParallelPlan` subtrees.
    etree_pivots_isolated: bool,
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    fn new(size: usize, est_nnz: usize) -> Self {
        Self {
            size,
            l_ptrs: vec![0; size + 1],
            l_indices: Vec::with_capacity(est_nnz),
            l_values: Vec::with_capacity(est_nnz),
            u_ptrs: vec![0; size + 1],
            u_indices: Vec::with_capacity(est_nnz),
            u_values: Vec::with_capacity(est_nnz),
            u_diag: vec![T::ZERO; size],
            u_inv_diag: vec![T::ZERO; size],
            row_perm: vec![0; size],
            inv_row_perm: vec![UNPIVOTED; size],
            tape: RefactorTape::default(),
            snode_plan: SupernodalRefactorPlan::default(),
            etree_pivots_isolated: false,
        }
    }

    fn copy_from(&mut self, src: &Self) {
        self.size = src.size;
        self.l_ptrs.clone_from(&src.l_ptrs);
        self.l_indices.clone_from(&src.l_indices);
        self.l_values.clone_from(&src.l_values);
        self.u_ptrs.clone_from(&src.u_ptrs);
        self.u_indices.clone_from(&src.u_indices);
        self.u_values.clone_from(&src.u_values);
        self.u_diag.clone_from(&src.u_diag);
        self.u_inv_diag.clone_from(&src.u_inv_diag);
        self.row_perm.clone_from(&src.row_perm);
        self.inv_row_perm.clone_from(&src.inv_row_perm);
        self.tape.scatter_pairs.clone_from(&src.tape.scatter_pairs);
        self.tape.source_id = src.tape.source_id;
        self.tape.valid = src.tape.valid;
        self.snode_plan.clone_from(&src.snode_plan);
        self.etree_pivots_isolated = src.etree_pivots_isolated;
    }

    fn factor_block(
        &mut self,
        input: BlockInput<'_, T, I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.size;
        self.etree_pivots_isolated = false;

        if exec.lanes() > 1
            && input.etree_plan.has_parallelism()
            && self.try_factor_block_etree_parallel(input, options, exec, stack)?
        {
            return Ok(());
        }

        if !input.supernodes.is_empty() {
            let pw_cap = input
                .supernodes
                .iter()
                .map(|&(s0, s1)| s1.saturating_sub(s0))
                .max()
                .unwrap_or(1)
                .clamp(1, MAX_SUPERNODE_PANEL);
            let need = StackReq::new_aligned::<T>(n * pw_cap, LANE_ALIGN)
                .and(StackReq::new_aligned::<T>(pw_cap * pw_cap, LANE_ALIGN))
                .and(StackReq::new_aligned::<T>(n * pw_cap, LANE_ALIGN))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<u64>(n));

            if stack.can_hold(need) {
                return self.factor_block_supernodal(input, options, pw_cap, exec, stack);
            }
        }

        self.factor_block_scalar(input, options, exec, stack)
    }
}

/// Composed per-block source indices mapping directly into an external flat value arena
/// (`PatternSlots`) without an intermediate `CompressedMat` gather pass.
#[derive(Clone, Debug)]
pub(crate) enum BoundBlockSlots {
    Singleton(Option<usize>),
    Block(Vec<usize>),
}

/// Pre-composed direct value-arena index binding for a `(SymbolicLu, PatternSlots)` pair
/// with unique 1-to-1 slots.
#[derive(Clone, Debug)]
pub(crate) struct BoundLuSlots {
    pub(crate) slots_id: u64,
    pub(crate) off_slot_indices: Vec<usize>,
    pub(crate) block_slots: Vec<BoundBlockSlots>,
}

impl BoundLuSlots {
    /// Compose `symbolic`'s internal value offsets through `map.primary_slots()`.
    pub(crate) fn compile<I: SparseIndex>(symbolic: &SymbolicLu<I>, map: &PatternSlots<I>) -> Self {
        debug_assert!(map.is_unique());
        let primary = map.primary_slots();

        let off_slot_indices = symbolic
            .off_src_indices
            .iter()
            .map(|&s| primary[s])
            .collect();

        let block_slots = symbolic
            .blocks
            .iter()
            .map(|sb| match sb {
                BlockSymbolic::Singleton { diag_src, .. } => {
                    BoundBlockSlots::Singleton(diag_src.map(|s| primary[s]))
                }
                BlockSymbolic::Block { src_indices, .. } => {
                    BoundBlockSlots::Block(src_indices.iter().map(|&s| primary[s]).collect())
                }
            })
            .collect();

        Self {
            slots_id: map.slots_id(),
            off_slot_indices,
            block_slots,
        }
    }
}

/// Source indexing mode for [`NumericLu`] factorization and refactorization.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ValueSource<'a> {
    /// Values come directly from a pattern-aligned `CompressedView` (`0..nnz`).
    Pattern,
    /// Values come directly from an external flat slot arena via pre-composed indices.
    Bound(&'a BoundLuSlots),
}

impl<'a> ValueSource<'a> {
    #[inline]
    fn source_id(self) -> u64 {
        match self {
            Self::Pattern => 0,
            Self::Bound(b) => b.slots_id,
        }
    }

    #[inline]
    fn block_slots(self) -> Option<&'a [BoundBlockSlots]> {
        match self {
            Self::Pattern => None,
            Self::Bound(b) => Some(&b.block_slots),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum BlockNumeric<T: KernelScalar, I: SparseIndex> {
    Singleton { diag: T, inv_diag: T },
    Factor(Box<BlockFactor<T, I>>),
}

/// Persistent numeric sparse LU factors for `P * A * Q` (single block or BTF multi-block).
///
/// Growable factor buffers live inside `NumericLu` and retain capacity across calls;
/// all per-column scatter, DFS reachability, and solve workspaces come strictly from `&mut MemStack`.
#[derive(Clone, Debug)]
pub struct NumericLu<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    plan: Arc<()>,
    pub(super) valid: bool,
    pub(crate) pattern_epoch: u64,
    pub(crate) blocks: Vec<BlockNumeric<T, I>>,
    pub(crate) off_values: Vec<T>,
}

/// Safe, zero-allocation parallel block execution using `Executor::join` binary fission
/// weighted by block work (`nnz`), keeping 128-byte-aligned disjoint sub-stacks.
fn par_for_blocks<T, I, F>(
    exec: Executor<'_>,
    stack: &mut MemStack,
    sym_blocks: &[BlockSymbolic<I>],
    bound_blocks: Option<&[BoundBlockSlots]>,
    num_blocks: &mut [BlockNumeric<T, I>],
    f: &F,
) -> Result<bool, SolveError>
where
    T: KernelScalar,
    I: SparseIndex,
    F: Fn(
            &BlockSymbolic<I>,
            Option<&BoundBlockSlots>,
            &mut BlockNumeric<T, I>,
            Executor<'_>,
            &mut MemStack,
        ) -> Result<bool, SolveError>
        + Sync,
{
    if exec.lanes() <= 1 || num_blocks.len() <= 1 {
        let mut any_flag = false;

        for (idx, (sb, nb)) in sym_blocks.iter().zip(num_blocks.iter_mut()).enumerate() {
            exec.check_cancelled()?;
            let bb = bound_blocks.map(|bs| &bs[idx]);
            any_flag |= f(sb, bb, nb, exec, stack)?;
        }

        return Ok(any_flag);
    }

    let total_weight: usize = sym_blocks.iter().map(BlockSymbolic::work_weight).sum();
    let left_lanes = exec.lanes() / 2;
    let target = (total_weight * left_lanes) / exec.lanes();
    let mut acc = 0usize;
    let mut mid = 1usize;
    for (idx, sb) in sym_blocks.iter().enumerate().take(sym_blocks.len() - 1) {
        acc += sb.work_weight();
        mid = idx + 1;
        if acc >= target {
            break;
        }
    }

    let (sl, sr) = sym_blocks.split_at(mid);
    let (bl, br) = match bound_blocks {
        Some(bs) => {
            let (l, r) = bs.split_at(mid);
            (Some(l), Some(r))
        }
        None => (None, None),
    };
    let (nl, nr) = num_blocks.split_at_mut(mid);
    let (rl, rr) = exec.join(
        stack,
        |le, ls| par_for_blocks(le, ls, sl, bl, nl, f),
        |re, rs| par_for_blocks(re, rs, sr, br, nr, f),
    );
    Ok(rl? | rr?)
}

impl<T: KernelScalar, I: SparseIndex> NumericLu<T, I> {
    /// Stage 2: Gilbert-Peierls sparse LU factorization across all BTF blocks
    /// (parallelized across independent BTF diagonal blocks when `exec.lanes() > 1`).
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        validate_square_pattern(mat, symbolic)?;
        Self::factor_values(
            mat.values(),
            ValueSource::Pattern,
            symbolic,
            options,
            exec,
            stack,
        )
    }

    /// Stage 2 directly from a validated value slice and [`ValueSource`].
    pub(crate) fn factor_values(
        vals: &[T],
        source: ValueSource<'_>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let blocks = symbolic
            .blocks
            .iter()
            .map(|sb| match sb {
                BlockSymbolic::Singleton { .. } => BlockNumeric::Singleton {
                    diag: T::ZERO,
                    inv_diag: T::ZERO,
                },
                BlockSymbolic::Block { size, est_nnz, .. } => {
                    BlockNumeric::Factor(Box::new(BlockFactor::new(*size, *est_nnz)))
                }
            })
            .collect();
        let mut lu = Self {
            n: symbolic.nrows(),
            plan: Arc::clone(&symbolic.plan),
            valid: false,
            pattern_epoch: 0,
            blocks,
            off_values: vec![T::ZERO; symbolic.off_src_indices.len()],
        };
        lu.factor_into_values(vals, source, symbolic, options, exec, stack)?;
        Ok(lu)
    }

    fn check_plan(&self, symbolic: &SymbolicLu<I>) -> Result<(), SolveError> {
        if self.n != symbolic.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: (symbolic.nrows(), symbolic.nrows()),
            });
        }
        if !Arc::ptr_eq(&self.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }
        Ok(())
    }

    pub(crate) fn check_factors(&self, symbolic: &SymbolicLu<I>) -> Result<(), SolveError> {
        self.check_plan(symbolic)?;
        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }
        Ok(())
    }

    pub(super) fn copy_from(&mut self, src: &Self) {
        debug_assert!(Arc::ptr_eq(&self.plan, &src.plan));
        self.n = src.n;
        self.valid = src.valid;
        self.pattern_epoch = next_pattern_epoch();
        self.off_values.clone_from(&src.off_values);
        if self.blocks.len() == src.blocks.len() {
            for (dst_b, src_b) in self.blocks.iter_mut().zip(src.blocks.iter()) {
                match (dst_b, src_b) {
                    (
                        BlockNumeric::Singleton {
                            diag: dd,
                            inv_diag: di,
                        },
                        BlockNumeric::Singleton {
                            diag: sd,
                            inv_diag: si,
                        },
                    ) => {
                        *dd = *sd;
                        *di = *si;
                    }
                    (BlockNumeric::Factor(d), BlockNumeric::Factor(s)) => d.copy_from(s),
                    (slot, s) => *slot = s.clone(),
                }
            }
        } else {
            self.blocks.clone_from(&src.blocks);
        }
    }

    /// Re-run full Stage 2 factorization using the original symbolic plan or a clone.
    /// A failure after mutation invalidates the factors until the next successful build.
    #[cfg(test)]
    pub fn factor_into(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        validate_square_pattern(mat, symbolic)?;
        self.factor_into_values(
            mat.values(),
            ValueSource::Pattern,
            symbolic,
            options,
            exec,
            stack,
        )
    }

    pub(crate) fn factor_into_values(
        &mut self,
        vals: &[T],
        source: ValueSource<'_>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.check_plan(symbolic)?;
        exec.check_cancelled()?;
        self.valid = false;

        let off_indices: &[usize] = match source {
            ValueSource::Pattern => &symbolic.off_src_indices,
            ValueSource::Bound(b) => &b.off_slot_indices,
        };

        for (dst, &src) in self.off_values.iter_mut().zip(off_indices.iter()) {
            let v = vals[src];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            *dst = v;
        }

        let source_id = source.source_id();
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        par_for_blocks(
            exec,
            stack,
            &symbolic.blocks,
            source.block_slots(),
            &mut self.blocks,
            &|sb, bb, nb, block_exec, s| match (sb, nb) {
                (
                    BlockSymbolic::Singleton { offset, diag_src },
                    BlockNumeric::Singleton { diag, inv_diag },
                ) => {
                    let active_diag = match bb {
                        Some(BoundBlockSlots::Singleton(slot)) => *slot,
                        _ => *diag_src,
                    };
                    let Some(src) = active_diag else {
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    };
                    let v = vals[src];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    if v == T::ZERO || (min_piv > T::Real::ZERO && v.abs() < min_piv) {
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    }
                    *diag = v;
                    *inv_diag = safe_inv_diag(v);
                    Ok(false)
                }
                (
                    BlockSymbolic::Block {
                        offset,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        supernodes,
                        etree_plan,
                        ..
                    },
                    BlockNumeric::Factor(bf),
                ) => {
                    let active_src: &[usize] = match bb {
                        Some(BoundBlockSlots::Block(slots)) => slots,
                        _ => src_indices,
                    };
                    let input = BlockInput {
                        col_ptrs,
                        local_rows,
                        src_indices: active_src,
                        source_id,
                        supernodes,
                        etree_plan,
                        mat_values: vals,
                    };

                    bf.factor_block(input, options, block_exec, s)
                        .map_err(|e| {
                            e.map_pivot(|k| symbolic.col_perm()[*offset + k].to_usize())
                        })?;
                    Ok(false)
                }
                _ => Err(SolveError::NonSquare),
            },
        )?;

        exec.check_cancelled()?;
        self.pattern_epoch = next_pattern_epoch();
        self.valid = true;
        Ok(())
    }

    /// Stage 3: Fast numeric refactorization reusing existing pivot permutations and `L`/`U`
    /// sparsity patterns across all BTF blocks (**zero heap allocations** on `Reused`).
    ///
    /// Runs independent BTF blocks in parallel when `exec.lanes() > 1`. If any block's diagonal
    /// pivot becomes unstable, that block automatically repivots via full `factor_block` and
    /// `refactor` returns `Ok(RefactorStatus::Repivoted)`. After a failed numeric update,
    /// solves are rejected and the next refactor rebuilds all blocks.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<RefactorStatus, SolveError> {
        validate_square_pattern(mat, symbolic)?;
        self.refactor_values(
            mat.values(),
            ValueSource::Pattern,
            symbolic,
            options,
            exec,
            stack,
        )
    }

    pub(crate) fn refactor_values(
        &mut self,
        vals: &[T],
        source: ValueSource<'_>,
        symbolic: &SymbolicLu<I>,
        options: NumericLuOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<RefactorStatus, SolveError> {
        // A failed update can leave partially written blocks and stale tapes.
        // Never replay them, even if the previous pivot order would work again.
        if !self.valid {
            self.factor_into_values(vals, source, symbolic, options, exec, stack)?;
            return Ok(RefactorStatus::Repivoted);
        }
        self.check_plan(symbolic)?;
        exec.check_cancelled()?;
        self.valid = false;

        let off_indices: &[usize] = match source {
            ValueSource::Pattern => &symbolic.off_src_indices,
            ValueSource::Bound(b) => &b.off_slot_indices,
        };

        for (dst, &src) in self.off_values.iter_mut().zip(off_indices.iter()) {
            let v = vals[src];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            *dst = v;
        }

        let source_id = source.source_id();
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        let any_repivoted = par_for_blocks(
            exec,
            stack,
            &symbolic.blocks,
            source.block_slots(),
            &mut self.blocks,
            &|sb, bb, nb, block_exec, s| match (sb, nb) {
                (
                    BlockSymbolic::Singleton { offset, diag_src },
                    BlockNumeric::Singleton { diag, inv_diag },
                ) => {
                    let active_diag = match bb {
                        Some(BoundBlockSlots::Singleton(slot)) => *slot,
                        _ => *diag_src,
                    };
                    let Some(src) = active_diag else {
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    };
                    let v = vals[src];
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    if v == T::ZERO || (min_piv > T::Real::ZERO && v.abs() < min_piv) {
                        return Err(SolveError::singular(
                            symbolic.col_perm()[*offset].to_usize(),
                        ));
                    }
                    *diag = v;
                    *inv_diag = safe_inv_diag(v);
                    Ok(false)
                }
                (
                    BlockSymbolic::Block {
                        offset,
                        col_ptrs,
                        local_rows,
                        src_indices,
                        supernodes,
                        etree_plan,
                        ..
                    },
                    BlockNumeric::Factor(bf),
                ) => {
                    let active_src: &[usize] = match bb {
                        Some(BoundBlockSlots::Block(slots)) => slots,
                        _ => src_indices,
                    };
                    let input = BlockInput {
                        col_ptrs,
                        local_rows,
                        src_indices: active_src,
                        source_id,
                        supernodes,
                        etree_plan,
                        mat_values: vals,
                    };

                    bf.refactor_block(input, options, block_exec, s)
                        .map_err(|e| e.map_pivot(|k| symbolic.col_perm()[*offset + k].to_usize()))
                }
                _ => Err(SolveError::NonSquare),
            },
        )?;

        exec.check_cancelled()?;
        self.valid = true;
        if any_repivoted {
            self.pattern_epoch = next_pattern_epoch();
            Ok(RefactorStatus::Repivoted)
        } else {
            Ok(RefactorStatus::Reused)
        }
    }

    /// Freeze a factored `NumericLu` for solve-only reuse (`solve_in_place` /
    /// `solve_vec_in_place`), releasing refactor-only `inv_row_perm`, `RefactorTape`,
    /// and `SupernodalRefactorPlan` storage plus excess L/U buffer capacity.
    pub fn freeze(&mut self) {
        for blk in &mut self.blocks {
            if let BlockNumeric::Factor(f) = blk {
                f.inv_row_perm = Vec::new();
                f.tape = RefactorTape::default();
                f.snode_plan = SupernodalRefactorPlan::default();
                f.l_indices.shrink_to_fit();
                f.l_values.shrink_to_fit();
                f.u_indices.shrink_to_fit();
                f.u_values.shrink_to_fit();
            }
        }
        self.off_values.shrink_to_fit();
    }

    /// Order of the square matrix represented by these factors.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Total strictly-lower nonzeros stored across all diagonal blocks of `L`.
    #[inline]
    pub fn l_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                BlockNumeric::Singleton { .. } => 0,
                BlockNumeric::Factor(bf) => bf.l_values.len(),
            })
            .sum()
    }

    /// Total nonzeros stored across all diagonal blocks of `U` (including diagonals & singletons).
    #[inline]
    pub fn u_nnz(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| match b {
                BlockNumeric::Singleton { .. } => 1,
                BlockNumeric::Factor(bf) => bf.u_values.len() + bf.u_diag.len(),
            })
            .sum()
    }

    /// Number of off-diagonal upper-BTF entries retained outside diagonal blocks.
    #[inline]
    pub fn off_diag_nnz(&self) -> usize {
        self.off_values.len()
    }

    /// Global pivoted row permutation (`perm[piv_r] = orig_r`) combining BTF/AMD symbolic row
    /// ordering with block-local partial pivoting.
    pub(crate) fn global_row_perm(
        &self,
        symbolic: &SymbolicLu<I>,
    ) -> Result<Vec<usize>, SolveError> {
        self.check_factors(symbolic)?;
        let sym_row_perm = symbolic.row_perm();
        let mut perm = vec![0usize; self.n];
        for (sb, nb) in symbolic.blocks.iter().zip(&self.blocks) {
            match (sb, nb) {
                (BlockSymbolic::Singleton { offset, .. }, BlockNumeric::Singleton { .. }) => {
                    perm[*offset] = sym_row_perm[*offset];
                }
                (BlockSymbolic::Block { offset, size, .. }, BlockNumeric::Factor(bf)) => {
                    for i in 0..*size {
                        perm[*offset + i] = sym_row_perm[*offset + bf.row_perm[i]];
                    }
                }
                _ => return Err(SolveError::InvalidFactorization),
            }
        }
        Ok(perm)
    }
}

fn validate_square_pattern<T, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    symbolic: &SymbolicLu<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }
    if mat.nrows() != symbolic.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.nrows(), symbolic.nrows()),
            actual: mat.shape(),
        });
    }
    if mat.major() != symbolic.pattern().major()
        || mat.nnz() != symbolic.nnz()
        || mat.pattern_hash() != symbolic.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }
    Ok(())
}

/// In-place allocation-free sort of a sparse column's `(indices, values)` by ascending index.
pub(super) fn sort_sparse_lane<T: Copy, I: SparseIndex>(indices: &mut [I], values: &mut [T]) {
    let len = indices.len();
    if len <= 1 {
        return;
    }
    if len <= 24 {
        for i in 1..len {
            let key_i = indices[i];
            let key_v = values[i];
            let mut j = i;
            while j > 0 && indices[j - 1] > key_i {
                indices[j] = indices[j - 1];
                values[j] = values[j - 1];
                j -= 1;
            }
            indices[j] = key_i;
            values[j] = key_v;
        }
        return;
    }
    if len <= 701 {
        const GAPS: &[usize] = &[301, 132, 57, 23, 10, 4, 1];
        for &gap in GAPS {
            if gap >= len {
                continue;
            }
            for i in gap..len {
                let key_i = indices[i];
                let key_v = values[i];
                let mut j = i;
                while j >= gap && indices[j - gap] > key_i {
                    indices[j] = indices[j - gap];
                    values[j] = values[j - gap];
                    j -= gap;
                }
                indices[j] = key_i;
                values[j] = key_v;
            }
        }
        return;
    }
    let sift_down = |indices: &mut [I], values: &mut [T], mut root: usize, end: usize| {
        loop {
            let left = 2 * root + 1;
            if left >= end {
                break;
            }
            let right = left + 1;
            let mut largest = root;
            if indices[left] > indices[largest] {
                largest = left;
            }
            if right < end && indices[right] > indices[largest] {
                largest = right;
            }
            if largest == root {
                break;
            }
            indices.swap(root, largest);
            values.swap(root, largest);
            root = largest;
        }
    };
    for start in (0..len / 2).rev() {
        sift_down(indices, values, start, len);
    }
    for end in (1..len).rev() {
        indices.swap(0, end);
        values.swap(0, end);
        sift_down(indices, values, 0, end);
    }
}
