//! Zero-allocation sparse triangular solve (`sptrsv`) and DAG level-set parallel sparse
//! triangular solves (`sptrsv_levels`, `sptrsv_parallel`, `sptrsv_parallel_multi`) directly on
//! CSR and CSC [`CompressedView<'_, T, I>`] matrices across all combinations of [`Side`],
//! [`Diag`], and [`ConjTrans`].

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, ConjTrans, Diag, Executor, KernelScalar, LANE_ALIGN, MatrixViewMut, MemBuffer,
    MemStack, Scratch, Side, SolveError, StackReq, VectorView, VectorViewMut, checked_div_field,
};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

const NONE: usize = usize::MAX;

/// Minimum independent nodes within a single DAG level to fork parallel `Executor::join` tasks.
const PARALLEL_LEVEL_MIN_WIDTH: usize = 64;
/// Minimum total level work (`nodes + strict-triangle deps`) to amortize thread fork/join latency.
const PARALLEL_LEVEL_MIN_WORK: usize = 2048;

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, conj: bool) -> T {
    if conj { x.conj() } else { x }
}

/// Solve the sparse triangular system `op(A) x = b` in place (`rhs` is overwritten with `x`)
/// directly on a square CSR or CSC [`CompressedView<'_, T, I>`] with **zero heap allocations**.
///
/// Only the triangle selected by `side` (`Side::Lower` or `Side::Upper`) of `A` is read; entries
/// in the opposite triangle are ignored. Under [`ConjTrans::Trans`] or [`ConjTrans::ConjTrans`],
/// the triangular solve transposes `A` without copying or allocating.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs.len() != a.nrows()`, [`SolveError::NonFinite`] if `rhs` or any read matrix entry is
/// non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero,
/// or [`SolveError::OutOfRange`] if triangular substitution overflows or underflows out of
/// representable range.
pub fn sptrsv<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    rhs: VectorViewMut<'_, T>,
) -> Result<(), SolveError> {
    sptrsv_with_executor(a, side, diag, trans, rhs, Executor::Seq)
}

/// Solve `op(A) x = b` in place with cooperative cancellation checks via `exec` and **zero heap
/// allocations**. See [`sptrsv`] for full semantics.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
/// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs.len() != a.nrows()`, [`SolveError::NonFinite`] if `rhs` or any read matrix entry is
/// non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero,
/// or [`SolveError::OutOfRange`] if triangular substitution overflows or underflows out of
/// representable range.
pub fn sptrsv_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    mut rhs: VectorViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }
    if n == 0 {
        return Ok(());
    }

    for v in rhs.as_view().iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    let eff_a = match trans {
        ConjTrans::NoTrans => a,
        ConjTrans::Trans | ConjTrans::ConjTrans => a.transpose(),
    };
    let eff_side = match (side, trans) {
        (Side::Lower, ConjTrans::NoTrans)
        | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Lower,
        (Side::Upper, ConjTrans::NoTrans)
        | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Upper,
    };

    match (eff_a.major(), eff_side) {
        (Major::Row, Side::Lower) => {
            // Forward row-oriented solve: row r uses c < r and optional diagonal c == r.
            for r in 0..n {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = eff_a.lane(r);
                let mut sum = rhs[r];
                let mut diag_val: Option<T> = None;

                for (&c_idx, &v_raw) in cols.iter().zip(vals) {
                    let c = c_idx.to_usize();
                    if c > r {
                        break;
                    }
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let v = apply_conj(v_raw, conj);
                    if c < r {
                        sum = Arithmetic::mul_add(-v, rhs[c], sum);
                    } else {
                        diag_val = Some(v);
                    }
                }

                rhs[r] = match diag {
                    Diag::Unit => {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        sum
                    }
                    Diag::NonUnit => {
                        let d = diag_val.ok_or_else(|| SolveError::singular(r))?;
                        if d == T::ZERO {
                            return Err(SolveError::singular(r));
                        }
                        checked_div_field(sum, d)?
                    }
                };
            }
        }
        (Major::Row, Side::Upper) => {
            // Backward row-oriented solve: row r uses c > r and optional diagonal c == r.
            for r in (0..n).rev() {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = eff_a.lane(r);
                let mut sum = rhs[r];
                let mut diag_val: Option<T> = None;

                let start = cols.partition_point(|c| c.to_usize() < r);
                for (&c_idx, &v_raw) in cols[start..].iter().zip(&vals[start..]) {
                    let c = c_idx.to_usize();
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let v = apply_conj(v_raw, conj);
                    if c == r {
                        diag_val = Some(v);
                    } else {
                        sum = Arithmetic::mul_add(-v, rhs[c], sum);
                    }
                }

                rhs[r] = match diag {
                    Diag::Unit => {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        sum
                    }
                    Diag::NonUnit => {
                        let d = diag_val.ok_or_else(|| SolveError::singular(r))?;
                        if d == T::ZERO {
                            return Err(SolveError::singular(r));
                        }
                        checked_div_field(sum, d)?
                    }
                };
            }
        }
        (Major::Col, Side::Lower) => {
            // Forward column-oriented solve: column j divides rhs[j] then scatters into i > j.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (rows, vals) = eff_a.lane(j);
                let start = rows.partition_point(|r| r.to_usize() < j);

                let (xj, tail_start) = match diag {
                    Diag::Unit => {
                        let xj = rhs[j];
                        if !xj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        let ts = if start < rows.len() && rows[start].to_usize() == j {
                            start + 1
                        } else {
                            start
                        };
                        (xj, ts)
                    }
                    Diag::NonUnit => {
                        if start >= rows.len() || rows[start].to_usize() != j {
                            return Err(SolveError::singular(j));
                        }
                        let d_raw = vals[start];
                        if !d_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let d = apply_conj(d_raw, conj);
                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }
                        let xj = checked_div_field(rhs[j], d)?;
                        rhs[j] = xj;
                        (xj, start + 1)
                    }
                };

                let neg_xj = -xj;
                for (&i_idx, &v_raw) in rows[tail_start..].iter().zip(&vals[tail_start..]) {
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let i = i_idx.to_usize();
                    let v = apply_conj(v_raw, conj);
                    rhs[i] = Arithmetic::mul_add(v, neg_xj, rhs[i]);
                }
            }
        }
        (Major::Col, Side::Upper) => {
            // Backward column-oriented solve: column j divides rhs[j] then scatters into i < j.
            for j in (0..n).rev() {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (rows, vals) = eff_a.lane(j);
                let diag_pos = rows.partition_point(|r| r.to_usize() < j);

                let xj = match diag {
                    Diag::Unit => {
                        let xj = rhs[j];
                        if !xj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        xj
                    }
                    Diag::NonUnit => {
                        if diag_pos >= rows.len() || rows[diag_pos].to_usize() != j {
                            return Err(SolveError::singular(j));
                        }
                        let d_raw = vals[diag_pos];
                        if !d_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let d = apply_conj(d_raw, conj);
                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }
                        let xj = checked_div_field(rhs[j], d)?;
                        rhs[j] = xj;
                        xj
                    }
                };

                let neg_xj = -xj;
                for (&i_idx, &v_raw) in rows[..diag_pos].iter().zip(&vals[..diag_pos]) {
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let i = i_idx.to_usize();
                    let v = apply_conj(v_raw, conj);
                    rhs[i] = Arithmetic::mul_add(v, neg_xj, rhs[i]);
                }
            }
        }
    }

    Ok(())
}

/// Precomputed topological DAG level-set schedule for lock-free parallel sparse triangular solves
/// ([`sptrsv_parallel`] and [`sptrsv_parallel_multi`]).
///
/// Built once per `(pattern, side, trans)` via [`sptrsv_levels`] in `O(n + nnz)` time and reused
/// across arbitrary numeric value updates and right-hand sides sharing the same sparsity pattern.
#[derive(Clone, Debug)]
pub struct SptrsvLevelSchedule {
    n: usize,
    major: Major,
    nnz: usize,
    pattern_hash: u128,
    side: Side,
    trans: ConjTrans,
    max_level_width: usize,
    max_level_work: usize,
    /// Level boundaries (`len == num_levels() + 1`) into `level_nodes`.
    level_ptrs: Vec<usize>,
    /// Total work (`nodes + deps`) in each DAG level.
    level_work: Vec<usize>,
    /// Row/node indices grouped contiguously by topological DAG level.
    level_nodes: Vec<usize>,
    /// Direct offset into `a.values()` of diagonal entry `(r, r)` (`usize::MAX` if absent).
    row_diag_offset: Vec<usize>,
    /// Row boundaries (`len == n + 1`) into `row_dep_cols` and `row_dep_val_offsets`.
    row_dep_ptrs: Vec<usize>,
    /// Strictly ascending dependency column indices (`c < r` for effective lower, `c > r` for upper).
    row_dep_cols: Vec<usize>,
    /// Direct offsets into `a.values()` matching each dependency entry in `row_dep_cols`.
    row_dep_val_offsets: Vec<usize>,
}

impl SptrsvLevelSchedule {
    /// Matrix dimension `n` of the analyzed square triangular pattern.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Original matrix triangle [`Side`] selected when building this schedule.
    #[inline]
    pub fn side(&self) -> Side {
        self.side
    }

    /// Transpose / conjugate-transpose mode selected when building this schedule.
    #[inline]
    pub fn trans(&self) -> ConjTrans {
        self.trans
    }

    /// Number of sequential DAG levels (critical-path length).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.level_ptrs.len().saturating_sub(1)
    }

    /// Maximum number of mutually independent rows/nodes in any single DAG level.
    #[inline]
    pub fn max_level_width(&self) -> usize {
        self.max_level_width
    }

    /// Level bucket boundaries (`len == num_levels() + 1`) into [`Self::level_nodes`].
    #[inline]
    pub fn level_ptrs(&self) -> &[usize] {
        &self.level_ptrs
    }

    /// All row/node indices grouped contiguously by DAG level.
    #[inline]
    pub fn level_nodes(&self) -> &[usize] {
        &self.level_nodes
    }

    /// Independent row/node indices belonging to `level`.
    ///
    /// # Panics
    ///
    /// Panics if `level >= self.num_levels()`.
    #[inline]
    pub fn level(&self, level: usize) -> &[usize] {
        &self.level_nodes[self.level_ptrs[level]..self.level_ptrs[level + 1]]
    }
}

/// Analyze a square CSR or CSC [`CompressedPattern`] to build a reusable [`SptrsvLevelSchedule`]
/// in `O(n + nnz)` time.
///
/// Computes `level[r] = 1 + max_{c in dep(r)} level[c]` (with `level[r] = 0` for dependency-free
/// rows), groups independent rows into contiguous level buckets, and pre-indexes direct gather
/// offsets into `a.values()` so both CSR and CSC matrices execute lock-free level-by-level in
/// parallel without `unsafe` code.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern.nrows() != pattern.ncols()`.
pub fn sptrsv_levels<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    side: Side,
    trans: ConjTrans,
) -> Result<SptrsvLevelSchedule, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();
    let major = pattern.major();
    let nnz = pattern.nnz();
    let pattern_hash = pattern.pattern_hash();

    if n == 0 {
        return Ok(SptrsvLevelSchedule {
            n: 0,
            major,
            nnz,
            pattern_hash,
            side,
            trans,
            max_level_width: 0,
            max_level_work: 0,
            level_ptrs: vec![0],
            level_work: Vec::new(),
            level_nodes: Vec::new(),
            row_diag_offset: Vec::new(),
            row_dep_ptrs: vec![0],
            row_dep_cols: Vec::new(),
            row_dep_val_offsets: Vec::new(),
        });
    }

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

    let ptrs = pattern.ptrs();
    let indices = pattern.indices();

    // Pass 1: locate diagonal offsets and count strict-triangle dependencies per effective row.
    let mut row_diag_offset = vec![NONE; n];
    let mut row_dep_counts = vec![0usize; n];

    for lane in 0..n {
        let start = ptrs[lane].to_usize();
        let end = ptrs[lane + 1].to_usize();

        for (local, &minor_i) in indices[start..end].iter().enumerate() {
            let pos = start + local;
            let minor = minor_i.to_usize();
            let (r, c) = match eff_major {
                Major::Row => (lane, minor),
                Major::Col => (minor, lane),
            };

            if r == c {
                row_diag_offset[r] = pos;
            } else if (eff_side == Side::Lower && c < r) || (eff_side == Side::Upper && c > r) {
                row_dep_counts[r] += 1;
            }
        }
    }

    let mut row_dep_ptrs = Vec::with_capacity(n + 1);
    row_dep_ptrs.push(0usize);

    for &cnt in &row_dep_counts {
        row_dep_ptrs.push(row_dep_ptrs.last().unwrap() + cnt);
    }

    let total_deps = *row_dep_ptrs.last().unwrap();
    let mut row_dep_cols = vec![0usize; total_deps];
    let mut row_dep_val_offsets = vec![0usize; total_deps];
    let mut cursor = row_dep_ptrs[..n].to_vec();

    // Pass 2: scatter strict-triangle dependency columns and source value offsets.
    // Iterating lanes `0..n` in ascending order naturally keeps `c` strictly increasing per row.
    for lane in 0..n {
        let start = ptrs[lane].to_usize();
        let end = ptrs[lane + 1].to_usize();

        for (local, &minor_i) in indices[start..end].iter().enumerate() {
            let pos = start + local;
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

    // Pass 3: compute topological DAG level for each node in `O(n + total_deps)`.
    let mut node_level = vec![0usize; n];
    let mut max_level = 0usize;

    match eff_side {
        Side::Lower => {
            for r in 0..n {
                let mut lvl = 0usize;

                for &c in &row_dep_cols[row_dep_ptrs[r]..row_dep_ptrs[r + 1]] {
                    lvl = lvl.max(node_level[c] + 1);
                }

                node_level[r] = lvl;

                if lvl > max_level {
                    max_level = lvl;
                }
            }
        }
        Side::Upper => {
            for r in (0..n).rev() {
                let mut lvl = 0usize;

                for &c in &row_dep_cols[row_dep_ptrs[r]..row_dep_ptrs[r + 1]] {
                    lvl = lvl.max(node_level[c] + 1);
                }

                node_level[r] = lvl;

                if lvl > max_level {
                    max_level = lvl;
                }
            }
        }
    }

    // Pass 4: group independent nodes into contiguous level buckets.
    let num_levels = max_level + 1;
    let mut level_counts = vec![0usize; num_levels];

    for &lvl in &node_level {
        level_counts[lvl] += 1;
    }

    let max_level_width = level_counts.iter().copied().max().unwrap_or(0);
    let mut level_ptrs = Vec::with_capacity(num_levels + 1);
    level_ptrs.push(0usize);

    for &cnt in &level_counts {
        level_ptrs.push(level_ptrs.last().unwrap() + cnt);
    }

    let mut level_cursor = level_ptrs[..num_levels].to_vec();
    let mut level_nodes = vec![0usize; n];
    let mut level_work = vec![0usize; num_levels];

    for (r, &lvl) in node_level.iter().enumerate() {
        let pos = level_cursor[lvl];
        level_nodes[pos] = r;
        level_cursor[lvl] = pos + 1;
        level_work[lvl] += 1 + (row_dep_ptrs[r + 1] - row_dep_ptrs[r]);
    }
    let max_level_work = level_work.iter().copied().max().unwrap_or(0);

    Ok(SptrsvLevelSchedule {
        n,
        major,
        nnz,
        pattern_hash,
        side,
        trans,
        max_level_width,
        max_level_work,
        level_ptrs,
        level_work,
        level_nodes,
        row_diag_offset,
        row_dep_ptrs,
        row_dep_cols,
        row_dep_val_offsets,
    })
}

fn validate_schedule<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    schedule: &SptrsvLevelSchedule,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    if a.nrows() != schedule.n {
        return Err(SolveError::DimensionMismatch {
            expected: (schedule.n, schedule.n),
            actual: a.shape(),
        });
    }

    if a.major() != schedule.major
        || a.nnz() != schedule.nnz
        || a.pattern_hash() != schedule.pattern_hash
        || trans != schedule.trans
    {
        return Err(SolveError::SymbolicMismatch);
    }

    Ok(())
}

/// Exact transient scratch memory required by [`sptrsv_parallel_with_scratch`] for zero-allocation
/// parallel level-set execution.
#[inline]
pub fn sptrsv_parallel_scratch_req<T: KernelScalar>(schedule: &SptrsvLevelSchedule) -> StackReq {
    if schedule.max_level_width < PARALLEL_LEVEL_MIN_WIDTH
        || schedule.max_level_work < PARALLEL_LEVEL_MIN_WORK
    {
        return StackReq::EMPTY;
    }

    StackReq::new_aligned::<T>(schedule.max_level_width, LANE_ALIGN)
}

#[inline]
fn solve_node_scalar<T: KernelScalar>(
    r: usize,
    vals: &[T],
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    conj: bool,
    rhs_ro: VectorView<'_, T>,
    rhs_slice: Option<&[T]>,
) -> Result<T, SolveError> {
    let dep_start = schedule.row_dep_ptrs[r];
    let dep_end = schedule.row_dep_ptrs[r + 1];
    let dep_cols = &schedule.row_dep_cols[dep_start..dep_end];
    let dep_offs = &schedule.row_dep_val_offsets[dep_start..dep_end];

    let mut sum = match rhs_slice {
        Some(s) => s[r],
        None => rhs_ro[r],
    };

    if let Some(s) = rhs_slice {
        for (&c, &off) in dep_cols.iter().zip(dep_offs) {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, s[c], sum);
        }
    } else {
        for (&c, &off) in dep_cols.iter().zip(dep_offs) {
            let v_raw = vals[off];

            if !v_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let v = apply_conj(v_raw, conj);
            sum = Arithmetic::mul_add(-v, rhs_ro[c], sum);
        }
    }

    match diag {
        Diag::Unit => {
            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            Ok(sum)
        }
        Diag::NonUnit => {
            let diag_off = schedule.row_diag_offset[r];

            if diag_off == NONE {
                return Err(SolveError::singular(r));
            }

            let d_raw = vals[diag_off];

            if !d_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let d = apply_conj(d_raw, conj);

            if d == T::ZERO {
                return Err(SolveError::singular(r));
            }

            checked_div_field(sum, d)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_level_chunk<T: KernelScalar>(
    nodes: &[usize],
    out: &mut [T],
    vals: &[T],
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    conj: bool,
    rhs_ro: VectorView<'_, T>,
    rhs_slice: Option<&[T]>,
    min_chunk: usize,
    failed: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if failed.load(AtomicOrdering::Relaxed) {
        return Ok(());
    }

    if exec.lanes() > 1 && nodes.len() > min_chunk {
        let mid = nodes.len() / 2;
        let (n_lo, n_hi) = nodes.split_at(mid);
        let (o_lo, o_hi) = out.split_at_mut(mid);
        let (r_lo, r_hi) = exec.join(
            stack,
            |e, s| {
                eval_level_chunk(
                    n_lo, o_lo, vals, schedule, diag, conj, rhs_ro, rhs_slice, min_chunk, failed,
                    e, s,
                )
            },
            |e, s| {
                eval_level_chunk(
                    n_hi, o_hi, vals, schedule, diag, conj, rhs_ro, rhs_slice, min_chunk, failed,
                    e, s,
                )
            },
        );
        r_lo?;
        r_hi?;
        return Ok(());
    }

    for (idx, (&r, dst)) in nodes.iter().zip(out.iter_mut()).enumerate() {
        if idx.is_multiple_of(128) {
            if failed.load(AtomicOrdering::Relaxed) {
                return Ok(());
            }

            if exec.is_cancelled() {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(SolveError::Cancelled);
            }
        }

        match solve_node_scalar(r, vals, schedule, diag, conj, rhs_ro, rhs_slice) {
            Ok(val) => *dst = val,
            Err(err) => {
                failed.store(true, AtomicOrdering::Relaxed);
                return Err(err);
            }
        }
    }

    Ok(())
}

#[inline]
fn solve_node_slice<T: KernelScalar>(
    r: usize,
    vals: &[T],
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    conj: bool,
    rhs: &mut [T],
) -> Result<(), SolveError> {
    let dep_start = schedule.row_dep_ptrs[r];
    let dep_end = schedule.row_dep_ptrs[r + 1];
    let dep_cols = &schedule.row_dep_cols[dep_start..dep_end];
    let dep_offs = &schedule.row_dep_val_offsets[dep_start..dep_end];

    let mut sum = rhs[r];
    for (&c, &off) in dep_cols.iter().zip(dep_offs) {
        let v_raw = vals[off];
        if !v_raw.is_finite() {
            return Err(SolveError::NonFinite);
        }
        let v = apply_conj(v_raw, conj);
        sum = Arithmetic::mul_add(-v, rhs[c], sum);
    }

    rhs[r] = match diag {
        Diag::Unit => {
            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            sum
        }
        Diag::NonUnit => {
            let diag_off = schedule.row_diag_offset[r];
            if diag_off == NONE {
                return Err(SolveError::singular(r));
            }
            let d_raw = vals[diag_off];
            if !d_raw.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let d = apply_conj(d_raw, conj);
            if d == T::ZERO {
                return Err(SolveError::singular(r));
            }
            checked_div_field(sum, d)?
        }
    };
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn sptrsv_parallel_core<T: KernelScalar>(
    vals: &[T],
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    conj: bool,
    mut rhs: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    allow_in_scope: bool,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let can_parallel = exec.lanes() > 1
        && (allow_in_scope || !exec.is_in_parallel_scope())
        && schedule.max_level_width >= PARALLEL_LEVEL_MIN_WIDTH
        && schedule.max_level_work >= PARALLEL_LEVEL_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

    let num_levels = schedule.num_levels();

    if !can_parallel {
        if let Some(rhs_slice) = rhs.as_mut_slice() {
            for lvl in 0..num_levels {
                if lvl.is_multiple_of(32) {
                    exec.check_cancelled()?;
                }
                for &r in schedule.level(lvl) {
                    solve_node_slice(r, vals, schedule, diag, conj, rhs_slice)?;
                }
            }
            return Ok(());
        }

        for lvl in 0..num_levels {
            exec.check_cancelled()?;
            let nodes = schedule.level(lvl);

            for (idx, &r) in nodes.iter().enumerate() {
                if idx.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let val = {
                    let rhs_ro = rhs.as_view();
                    let rhs_slice = rhs_ro.as_slice();
                    solve_node_scalar(r, vals, schedule, diag, conj, rhs_ro, rhs_slice)?
                };
                rhs[r] = val;
            }
        }

        return Ok(());
    }

    let req = sptrsv_parallel_scratch_req::<T>(schedule);
    let mut scratch = Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(req)?;
    let (mut level_out, _) =
        stack.make_aligned_with::<T>(schedule.max_level_width, LANE_ALIGN, |_| T::ZERO);

    for lvl in 0..num_levels {
        exec.check_cancelled()?;
        let nodes = schedule.level(lvl);

        if nodes.len() < PARALLEL_LEVEL_MIN_WIDTH
            || schedule.level_work[lvl] < PARALLEL_LEVEL_MIN_WORK
        {
            if let Some(rhs_slice) = rhs.as_mut_slice() {
                for &r in nodes {
                    solve_node_slice(r, vals, schedule, diag, conj, rhs_slice)?;
                }
            } else {
                for &r in nodes {
                    let val = {
                        let rhs_ro = rhs.as_view();
                        let rhs_slice = rhs_ro.as_slice();
                        solve_node_scalar(r, vals, schedule, diag, conj, rhs_ro, rhs_slice)?
                    };
                    rhs[r] = val;
                }
            }

            continue;
        }

        let min_chunk = (nodes.len() / (exec.lanes() * 2)).clamp(32, 512);
        let out_slice = &mut level_out[..nodes.len()];
        let failed = AtomicBool::new(false);

        {
            let rhs_ro = rhs.as_view();
            let rhs_slice = rhs_ro.as_slice();
            eval_level_chunk(
                nodes,
                out_slice,
                vals,
                schedule,
                diag,
                conj,
                rhs_ro,
                rhs_slice,
                min_chunk,
                &failed,
                exec,
                MemStack::new(&mut []),
            )?;
        }

        if let Some(rhs_slice) = rhs.as_mut_slice() {
            for (&r, &val) in nodes.iter().zip(out_slice.iter()) {
                rhs_slice[r] = val;
            }
        } else {
            for (&r, &val) in nodes.iter().zip(out_slice.iter()) {
                rhs[r] = val;
            }
        }
    }

    Ok(())
}

/// Solve `op(A) x = b` in place using a precomputed [`SptrsvLevelSchedule`], parallelizing
/// independent nodes within each DAG level across `exec` lanes with **zero heap allocations**
/// using caller-provided `stack` (sized via [`sptrsv_parallel_scratch_req`]).
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
/// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if `a` or
/// `rhs` dimensions differ from `schedule`, [`SolveError::SymbolicMismatch`] if `a`'s orientation,
/// nonzero count, pattern hash, or `trans` differs from `schedule`,
/// [`SolveError::InsufficientScratch`] if `stack` is smaller than [`sptrsv_parallel_scratch_req`]
/// during parallel execution, [`SolveError::NonFinite`] if `rhs` or any read matrix entry is
/// non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero,
/// or [`SolveError::OutOfRange`] on arithmetic overflow or underflow.
pub fn sptrsv_parallel_with_scratch<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    trans: ConjTrans,
    rhs: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    validate_schedule(a, schedule, trans)?;

    let n = schedule.n;

    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }

    if n == 0 {
        return Ok(());
    }

    for v in rhs.as_view().iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    sptrsv_parallel_core(a.values(), schedule, diag, conj, rhs, exec, false, stack)
}

/// Solve `op(A) x = b` in place using a precomputed [`SptrsvLevelSchedule`], parallelizing
/// independent nodes within each DAG level across `exec` lanes for both CSR and CSC matrices.
///
/// For zero-allocation repeated solves, pre-allocate a [`MemBuffer`] sized by
/// [`sptrsv_parallel_scratch_req`] and call [`sptrsv_parallel_with_scratch`].
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
/// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if `a` or
/// `rhs` dimensions differ from `schedule`, [`SolveError::SymbolicMismatch`] if `a`'s orientation,
/// nonzero count, pattern hash, or `trans` differs from `schedule`, [`SolveError::NonFinite`] if
/// `rhs` or any read matrix entry is non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`]
/// diagonal entry is missing or zero, or [`SolveError::OutOfRange`] on arithmetic overflow or
/// underflow.
pub fn sptrsv_parallel<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    trans: ConjTrans,
    rhs: VectorViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let needs_buf = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && schedule.max_level_width >= PARALLEL_LEVEL_MIN_WIDTH
        && schedule.max_level_work >= PARALLEL_LEVEL_MIN_WORK
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

    if needs_buf {
        let mut buf = MemBuffer::new(sptrsv_parallel_scratch_req::<T>(schedule));
        sptrsv_parallel_with_scratch(a, schedule, diag, trans, rhs, exec, MemStack::new(&mut buf))
    } else {
        sptrsv_parallel_with_scratch(a, schedule, diag, trans, rhs, exec, MemStack::new(&mut []))
    }
}

#[allow(clippy::too_many_arguments)]
fn sptrsv_multi_chunk<T: KernelScalar>(
    vals: &[T],
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    conj: bool,
    mut rhs: MatrixViewMut<'_, T>,
    failed: &AtomicBool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if failed.load(AtomicOrdering::Relaxed) {
        return Ok(());
    }

    let nc = rhs.ncols();

    if exec.lanes() > 1 && nc >= 2 {
        let mid = if nc >= 8 {
            ((nc / 2) / 4 * 4).max(4)
        } else {
            nc / 2
        };
        let (rhs_lo, rhs_hi) = rhs.split_at_columns(mid)?;
        let (r_lo, r_hi) = exec.join(
            stack,
            |e, s| sptrsv_multi_chunk(vals, schedule, diag, conj, rhs_lo, failed, e, s),
            |e, s| sptrsv_multi_chunk(vals, schedule, diag, conj, rhs_hi, failed, e, s),
        );
        r_lo?;
        r_hi?;
        return Ok(());
    }

    if exec.lanes() > 1
        && nc == 1
        && schedule.max_level_width >= PARALLEL_LEVEL_MIN_WIDTH
        && schedule.max_level_work >= PARALLEL_LEVEL_MIN_WORK
    {
        let req = sptrsv_parallel_scratch_req::<T>(schedule);
        let col = rhs.into_column(0)?;
        let res = if stack.can_hold(req) {
            sptrsv_parallel_core(vals, schedule, diag, conj, col, exec, true, stack)
        } else {
            let mut buf = MemBuffer::new(req);
            sptrsv_parallel_core(
                vals,
                schedule,
                diag,
                conj,
                col,
                exec,
                true,
                MemStack::new(&mut buf),
            )
        };

        if res.is_err() {
            failed.store(true, AtomicOrdering::Relaxed);
        }

        return res;
    }

    let num_levels = schedule.num_levels();

    // Fast path for contiguous column-major RHS (`row_stride == 1`): 4-column register blocking.
    if rhs.layout().row_stride() == 1 {
        let mut col0 = 0usize;

        while col0 + 4 <= nc {
            let (_, panel) = rhs.reborrow().split_at_columns(col0)?;
            let (mut c0, rest1) = panel.split_at_columns(1)?;
            let (mut c1, rest2) = rest1.split_at_columns(1)?;
            let (mut c2, rest3) = rest2.split_at_columns(1)?;
            let (mut c3, _) = rest3.split_at_columns(1)?;
            let mut y0v = c0.column_mut(0)?;
            let mut y1v = c1.column_mut(0)?;
            let mut y2v = c2.column_mut(0)?;
            let mut y3v = c3.column_mut(0)?;
            let y0 = y0v.as_mut_slice().expect("rs == 1");
            let y1 = y1v.as_mut_slice().expect("rs == 1");
            let y2 = y2v.as_mut_slice().expect("rs == 1");
            let y3 = y3v.as_mut_slice().expect("rs == 1");

            for lvl in 0..num_levels {
                if failed.load(AtomicOrdering::Relaxed) {
                    return Ok(());
                }

                if exec.is_cancelled() {
                    failed.store(true, AtomicOrdering::Relaxed);
                    return Err(SolveError::Cancelled);
                }

                for &r in schedule.level(lvl) {
                    let dep_start = schedule.row_dep_ptrs[r];
                    let dep_end = schedule.row_dep_ptrs[r + 1];
                    let dep_cols = &schedule.row_dep_cols[dep_start..dep_end];
                    let dep_offs = &schedule.row_dep_val_offsets[dep_start..dep_end];
                    let mut s0 = y0[r];
                    let mut s1 = y1[r];
                    let mut s2 = y2[r];
                    let mut s3 = y3[r];

                    for (&c, &off) in dep_cols.iter().zip(dep_offs) {
                        let v_raw = vals[off];

                        if !v_raw.is_finite() {
                            failed.store(true, AtomicOrdering::Relaxed);
                            return Err(SolveError::NonFinite);
                        }

                        let neg_v = -apply_conj(v_raw, conj);
                        s0 = Arithmetic::mul_add(neg_v, y0[c], s0);
                        s1 = Arithmetic::mul_add(neg_v, y1[c], s1);
                        s2 = Arithmetic::mul_add(neg_v, y2[c], s2);
                        s3 = Arithmetic::mul_add(neg_v, y3[c], s3);
                    }

                    match diag {
                        Diag::Unit => {
                            if !s0.is_finite()
                                || !s1.is_finite()
                                || !s2.is_finite()
                                || !s3.is_finite()
                            {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(SolveError::OutOfRange);
                            }

                            y0[r] = s0;
                            y1[r] = s1;
                            y2[r] = s2;
                            y3[r] = s3;
                        }
                        Diag::NonUnit => {
                            let diag_off = schedule.row_diag_offset[r];

                            if diag_off == NONE {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(SolveError::singular(r));
                            }

                            let d_raw = vals[diag_off];

                            if !d_raw.is_finite() {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(SolveError::NonFinite);
                            }

                            let d = apply_conj(d_raw, conj);

                            if d == T::ZERO {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(SolveError::singular(r));
                            }

                            let div_or_fail = |num: T| -> Result<T, SolveError> {
                                match checked_div_field(num, d) {
                                    Ok(val) => Ok(val),
                                    Err(err) => {
                                        failed.store(true, AtomicOrdering::Relaxed);
                                        Err(err)
                                    }
                                }
                            };

                            y0[r] = div_or_fail(s0)?;
                            y1[r] = div_or_fail(s1)?;
                            y2[r] = div_or_fail(s2)?;
                            y3[r] = div_or_fail(s3)?;
                        }
                    }
                }
            }

            col0 += 4;
        }

        for j in col0..nc {
            let mut col = rhs.column_mut(j)?;
            let res = sptrsv_parallel_core(
                vals,
                schedule,
                diag,
                conj,
                col.reborrow(),
                exec,
                true,
                MemStack::new(&mut []),
            );

            if res.is_err() {
                failed.store(true, AtomicOrdering::Relaxed);
                return res;
            }
        }

        return Ok(());
    }

    // General / row-major RHS path: iterate levels and update all `nc` columns per row.
    for lvl in 0..num_levels {
        if failed.load(AtomicOrdering::Relaxed) {
            return Ok(());
        }

        if exec.is_cancelled() {
            failed.store(true, AtomicOrdering::Relaxed);
            return Err(SolveError::Cancelled);
        }

        for &r in schedule.level(lvl) {
            let dep_start = schedule.row_dep_ptrs[r];
            let dep_end = schedule.row_dep_ptrs[r + 1];
            let dep_cols = &schedule.row_dep_cols[dep_start..dep_end];
            let dep_offs = &schedule.row_dep_val_offsets[dep_start..dep_end];

            for (&c, &off) in dep_cols.iter().zip(dep_offs) {
                let v_raw = vals[off];

                if !v_raw.is_finite() {
                    failed.store(true, AtomicOrdering::Relaxed);
                    return Err(SolveError::NonFinite);
                }

                let neg_v = -apply_conj(v_raw, conj);

                for j in 0..nc {
                    rhs[(r, j)] = Arithmetic::mul_add(neg_v, rhs[(c, j)], rhs[(r, j)]);
                }
            }

            match diag {
                Diag::Unit => {
                    for j in 0..nc {
                        if !rhs[(r, j)].is_finite() {
                            failed.store(true, AtomicOrdering::Relaxed);
                            return Err(SolveError::OutOfRange);
                        }
                    }
                }
                Diag::NonUnit => {
                    let diag_off = schedule.row_diag_offset[r];

                    if diag_off == NONE {
                        failed.store(true, AtomicOrdering::Relaxed);
                        return Err(SolveError::singular(r));
                    }

                    let d_raw = vals[diag_off];

                    if !d_raw.is_finite() {
                        failed.store(true, AtomicOrdering::Relaxed);
                        return Err(SolveError::NonFinite);
                    }

                    let d = apply_conj(d_raw, conj);

                    if d == T::ZERO {
                        failed.store(true, AtomicOrdering::Relaxed);
                        return Err(SolveError::singular(r));
                    }

                    for j in 0..nc {
                        let q = checked_div_field(rhs[(r, j)], d);

                        match q {
                            Ok(val) => rhs[(r, j)] = val,
                            Err(err) => {
                                failed.store(true, AtomicOrdering::Relaxed);
                                return Err(err);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Solve `op(A) X = B` in place across multiple right-hand sides (`rhs` of shape `n × nrhs`) using
/// a precomputed [`SptrsvLevelSchedule`] and `exec`.
///
/// Splits right-hand side columns across `exec` lanes with zero per-level synchronization when
/// `nrhs >= 2`, and engages DAG level-set parallelism on any single-column partition that still
/// holds multiple lanes.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
/// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if `a` or
/// `rhs` dimensions differ from `schedule`, [`SolveError::SymbolicMismatch`] if `a`'s orientation,
/// nonzero count, pattern hash, or `trans` differs from `schedule`, [`SolveError::NonFinite`] if
/// `rhs` or any read matrix entry is non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`]
/// diagonal entry is missing or zero, or [`SolveError::OutOfRange`] on arithmetic overflow or
/// underflow.
pub fn sptrsv_parallel_multi<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    schedule: &SptrsvLevelSchedule,
    diag: Diag,
    trans: ConjTrans,
    rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    validate_schedule(a, schedule, trans)?;

    let n = schedule.n;
    let nrhs = rhs.ncols();

    if rhs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: rhs.shape(),
        });
    }

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    if nrhs == 1 {
        return sptrsv_parallel(a, schedule, diag, trans, rhs.into_column(0)?, exec);
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    let can_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;
    let run_exec = if can_parallel { exec } else { Executor::Seq };
    let failed = AtomicBool::new(false);

    sptrsv_multi_chunk(
        a.values(),
        schedule,
        diag,
        conj,
        rhs,
        &failed,
        run_exec,
        MemStack::new(&mut []),
    )
}
