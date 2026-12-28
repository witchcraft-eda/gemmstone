//! Multifrontal supernodal QR numeric factorization, workspace reuse, and factor accessors.

use crate::{CompressedMat, CompressedPattern, CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::{
    Executor, Float, KernelScalar, MemBuffer, MemStack, NumericError, One, StackReq, Zero,
};

use super::householder::factor_front_columns;
use super::symbolic::QrFrontTask;
use super::{NONE, SparseQrOptions, SymbolicSparseQr};

/// Numeric metadata recorded per front during factorization for `Q^H` application in solves.
#[derive(Debug, Clone, Copy)]
pub(super) struct FrontFactorMeta {
    pub(super) col_start: usize,
    pub(super) pivot_cols: usize,
    pub(super) m_c: usize,
    pub(super) r_piv_end: usize,
    pub(super) num_reflectors: usize,
    pub(super) contrib_rows: usize,
    pub(super) orig_row_start: usize,
    pub(super) orig_row_end: usize,
    pub(super) child_ptr: usize,
    pub(super) child_end: usize,
    pub(super) v_start: usize,
    pub(super) tau_start: usize,
}

/// COLAMD-ordered elimination-tree supernodal / blocked Householder sparse QR of a tall
/// (`nrows >= ncols`) real or complex matrix (`T: KernelScalar`).
///
/// The factor stores the upper-triangular `R` factor in flat CSR arrays (`r_ptrs`, `r_cols`,
/// `r_vals`) in COLAMD-ordered column coordinates (`A P = Q R`) alongside packed frontal
/// Householder reflectors, without forming normal equations or the dense `m × m` matrix `Q`.
/// Supports single-RHS solves ([`Self::solve`], [`Self::solve_into`]), multi-RHS solves
/// ([`Self::solve_multi_rhs`], [`Self::solve_multi_rhs_into`]), `R`-factor extraction
/// ([`Self::r_factor`]), and rank-deficiency detection ([`Self::rank`], [`Self::is_full_rank`]).
#[derive(Debug, Clone)]
pub struct SparseQr<T: KernelScalar = f64> {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) rank: usize,
    pub(super) rank_tolerance: T::Real,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    pub(super) col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    pub(super) unperm_swaps: Vec<(usize, usize)>,
    /// Flat CSR row pointers for upper-triangular `R` (`len == cols + 1`).
    pub(super) r_ptrs: Vec<usize>,
    /// Flat CSR column indices for `R` (`r_cols[r_ptrs[i]] == i` when row `i` is live).
    pub(super) r_cols: Vec<usize>,
    /// Flat CSR numerical values for `R`.
    pub(super) r_vals: Vec<T>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    pub(super) sorted_active_rows: Vec<usize>,
    /// Numeric metadata for each supernodal front.
    pub(super) front_metas: Vec<FrontFactorMeta>,
    /// Original row indices grouped contiguously by owning front.
    pub(super) front_orig_rows: Vec<usize>,
    /// Child front indices grouped contiguously by parent front.
    pub(super) front_children: Vec<usize>,
    /// For each ordered column `0..cols`, its local pivot row within its front (`NONE` if dead).
    pub(super) pivot_rows: Vec<usize>,
    /// Flat packed Householder reflector tails `v_k[1..]` across all fronts.
    pub(super) v_data: Vec<T>,
    /// Flat Householder reflector scalars `tau` across all fronts.
    pub(super) tau: Vec<T>,
}

/// Reusable numeric factorization workspace for [`SparseQr<T>`] avoiding repeated COLAMD
/// analysis and scratch reallocations across numeric updates sharing the same sparsity pattern.
pub struct SparseQrWorkspace<T: KernelScalar = f64> {
    factor: SparseQr<T>,
    valid: bool,
    front_buf: Vec<T>,
    contrib_pool: Vec<T>,
    child_contrib_offset: Vec<usize>,
    child_contrib_rows: Vec<usize>,
    col_scale: Vec<T::Real>,
    col_tols: Vec<T::Real>,
    wy_t: Vec<T>,
    wy_y: Vec<T>,
    wy_w: Vec<T>,
    wy_w2: Vec<T>,
    gemm_scratch: MemBuffer,
}

impl<T: KernelScalar> std::fmt::Debug for SparseQrWorkspace<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseQrWorkspace")
            .field("valid", &self.valid)
            .field("rows", &self.factor.nrows())
            .field("cols", &self.factor.ncols())
            .field("rank", &self.factor.rank())
            .field("gemm_scratch_bytes", &self.gemm_scratch.len())
            .finish_non_exhaustive()
    }
}

impl<T: KernelScalar> Clone for SparseQrWorkspace<T> {
    fn clone(&self) -> Self {
        Self {
            factor: self.factor.clone(),
            valid: self.valid,
            front_buf: self.front_buf.clone(),
            contrib_pool: self.contrib_pool.clone(),
            child_contrib_offset: self.child_contrib_offset.clone(),
            child_contrib_rows: self.child_contrib_rows.clone(),
            col_scale: self.col_scale.clone(),
            col_tols: self.col_tols.clone(),
            wy_t: self.wy_t.clone(),
            wy_y: self.wy_y.clone(),
            wy_w: self.wy_w.clone(),
            wy_w2: self.wy_w2.clone(),
            gemm_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

impl<T: KernelScalar> Default for SparseQrWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SparseQrWorkspace<T> {
    /// Create an empty reusable workspace without allocating.
    pub fn new() -> Self {
        Self {
            factor: SparseQr::empty(),
            valid: false,
            front_buf: Vec::new(),
            contrib_pool: Vec::new(),
            child_contrib_offset: Vec::new(),
            child_contrib_rows: Vec::new(),
            col_scale: Vec::new(),
            col_tols: Vec::new(),
            wy_t: Vec::new(),
            wy_y: Vec::new(),
            wy_w: Vec::new(),
            wy_w2: Vec::new(),
            gemm_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }

    /// Borrow the most recent valid [`SparseQr<T>`] factor, if any.
    #[inline]
    pub fn current(&self) -> Option<&SparseQr<T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`], reusing internal frontal,
    /// reflector, `R`, and Compact-WY scratch buffers with zero heap allocations once warm.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a`'s shape differs from `symbolic`,
    /// [`SolveError::SymbolicMismatch`] if `a`'s orientation, nonzero count, or pattern hash
    /// differs from `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_symbolic_options(a, symbolic, SparseQrOptions::default())
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`] using explicit [`SparseQrOptions`],
    /// reusing internal scratch buffers with zero heap allocations once warm.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_symbolic_executor(a, symbolic, options, Executor::Seq)
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`] using explicit [`SparseQrOptions`]
    /// and a parallel [`Executor`], executing disjoint column-elimination-tree front subtrees
    /// concurrently via `Executor::join` when `exec.lanes() > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is negative or non-finite, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.valid = false;
        factor_qr_into(
            a,
            symbolic,
            options,
            exec,
            &mut self.factor,
            &mut self.front_buf,
            &mut self.contrib_pool,
            &mut self.child_contrib_offset,
            &mut self.child_contrib_rows,
            &mut self.col_scale,
            &mut self.col_tols,
            &mut self.wy_t,
            &mut self.wy_y,
            &mut self.wy_w,
            &mut self.wy_w2,
            &mut self.gemm_scratch,
        )?;
        self.valid = true;
        Ok(&self.factor)
    }

    /// Analyze and factor `a` into this workspace in one call using `exec` for parallel
    /// elimination-tree front execution.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::factor_with_symbolic_executor`].
    pub fn factor_with_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic_executor(a, &sym, SparseQrOptions::default(), exec)
    }

    /// Analyze and factor `a` into this workspace in one call.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Householder reflection overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic(a, &sym)
    }

    /// Analyze and factor `a` into this workspace using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if
    /// `a` contains a non-finite entry, [`SolveError::OutOfRange`] on numerical overflow, or
    /// [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] when rank-deficient and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        options: SparseQrOptions,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic_options(a, &sym, options)
    }

    /// Analyze and factor `a` into this workspace allowing rank-deficient matrices so
    /// [`SparseQr::rank`] and [`SparseQr::r_factor`] can be inspected.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, or [`SolveError::OutOfRange`]
    /// on numerical overflow.
    pub fn factor_rank_revealing<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.factor_with_options(a, SparseQrOptions::rank_revealing())
    }
}

/// Local outputs produced by a closed front subtree `[f_start..f_end)` during parallel QR.
struct QrSubtreeOut<T: KernelScalar> {
    r_row_lens: Vec<usize>,
    r_cols: Vec<usize>,
    r_vals: Vec<T>,
    v_data: Vec<T>,
    tau: Vec<T>,
    front_metas: Vec<FrontFactorMeta>,
    contrib_pool: Vec<T>,
    child_contrib_offset: Vec<usize>,
    child_contrib_rows: Vec<usize>,
    rank: usize,
}

impl<T: KernelScalar> QrSubtreeOut<T> {
    fn new(num_fronts: usize, num_cols: usize) -> Self {
        Self {
            r_row_lens: Vec::with_capacity(num_cols),
            r_cols: Vec::new(),
            r_vals: Vec::new(),
            v_data: Vec::new(),
            tau: Vec::new(),
            front_metas: Vec::with_capacity(num_fronts),
            contrib_pool: Vec::new(),
            child_contrib_offset: Vec::with_capacity(num_fronts),
            child_contrib_rows: Vec::with_capacity(num_fronts),
            rank: 0,
        }
    }

    fn merge(&mut self, right: Self) {
        let v_shift = self.v_data.len();
        let tau_shift = self.tau.len();
        let c_shift = self.contrib_pool.len();

        self.r_row_lens.extend_from_slice(&right.r_row_lens);
        self.r_cols.extend_from_slice(&right.r_cols);
        self.r_vals.extend_from_slice(&right.r_vals);
        self.v_data.extend_from_slice(&right.v_data);
        self.tau.extend_from_slice(&right.tau);
        self.contrib_pool.extend_from_slice(&right.contrib_pool);
        self.child_contrib_rows
            .extend_from_slice(&right.child_contrib_rows);

        for off in right.child_contrib_offset {
            self.child_contrib_offset.push(off + c_shift);
        }

        for mut meta in right.front_metas {
            meta.v_start += v_shift;
            meta.tau_start += tau_shift;
            self.front_metas.push(meta);
        }

        self.rank += right.rank;
    }
}

/// Factor fronts `f_begin..f_end` sequentially into `sub` (whose base front is `base_front` and
/// whose base ordered column is `base_col`).
#[allow(clippy::too_many_arguments)]
fn factor_qr_fronts_into<T: KernelScalar>(
    vals: &[T],
    symbolic: &SymbolicSparseQr,
    col_tols: &[T::Real],
    base_front: usize,
    base_col: usize,
    f_begin: usize,
    f_end: usize,
    pivot_rows: &mut [usize],
    sub: &mut QrSubtreeOut<T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let mut front_buf: Vec<T> = Vec::new();
    let mut wy_t: Vec<T> = Vec::new();
    let mut wy_y: Vec<T> = Vec::new();
    let mut wy_w: Vec<T> = Vec::new();
    let mut wy_w2: Vec<T> = Vec::new();
    let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

    for f in f_begin..f_end {
        exec.check_cancelled()?;
        let plan = &symbolic.fronts[f];
        let w_c = plan.pivot_cols;
        let width_c = plan.width;
        let t_c = width_c - w_c;
        let n_orig = plan.orig_row_end - plan.orig_row_start;

        let mut m_c = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            m_c += sub.child_contrib_rows[child - base_front];
        }

        let v_start = sub.v_data.len();
        let tau_start = sub.tau.len();
        let local_col_start = plan.col_start - base_col;

        if m_c == 0 {
            pivot_rows[local_col_start..local_col_start + w_c].fill(NONE);
            sub.r_row_lens.resize(sub.r_row_lens.len() + w_c, 0);
            sub.child_contrib_offset.push(0);
            sub.child_contrib_rows.push(0);
            sub.front_metas.push(FrontFactorMeta {
                col_start: plan.col_start,
                pivot_cols: w_c,
                m_c: 0,
                r_piv_end: 0,
                num_reflectors: 0,
                contrib_rows: 0,
                orig_row_start: plan.orig_row_start,
                orig_row_end: plan.orig_row_end,
                child_ptr: plan.child_ptr,
                child_end: plan.child_end,
                v_start,
                tau_start,
            });
            continue;
        }

        front_buf.clear();
        front_buf.resize(m_c * width_c, T::ZERO);

        for (local_r, row_idx) in (plan.orig_row_start..plan.orig_row_end).enumerate() {
            let start = symbolic.in_ptrs[row_idx];
            let end = symbolic.in_ptrs[row_idx + 1];

            for p in start..end {
                let v = vals[symbolic.in_src_offsets[p]];

                if v != T::ZERO {
                    let lc = symbolic.in_local_cols[p];
                    front_buf[lc * m_c + local_r] = v;
                }
            }
        }

        let mut row_off = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            let cr = sub.child_contrib_rows[child - base_front];

            if cr == 0 {
                continue;
            }

            let c_plan = &symbolic.fronts[child];
            let c_tc = c_plan.width - c_plan.pivot_cols;
            let c_off = sub.child_contrib_offset[child - base_front];
            let map_ptr = c_plan.parent_col_map_ptr;

            for k in 0..c_tc {
                let dst_col = symbolic.child_to_parent_col[map_ptr + k];
                let src = &sub.contrib_pool[c_off + k * cr..c_off + (k + 1) * cr];
                front_buf[dst_col * m_c + row_off..dst_col * m_c + row_off + cr]
                    .copy_from_slice(src);
            }

            row_off += cr;
        }

        let mut r_cur = 0usize;
        factor_front_columns(
            &mut front_buf,
            m_c,
            width_c,
            0,
            w_c,
            &mut r_cur,
            Some(&col_tols[plan.col_start..plan.col_start + w_c]),
            Some(&mut pivot_rows[local_col_start..local_col_start + w_c]),
            &mut sub.v_data,
            &mut sub.tau,
            &mut wy_t,
            &mut wy_y,
            &mut wy_w,
            &mut wy_w2,
            &mut gemm_scratch,
        )?;

        let r_piv_end = r_cur;
        let f_cols = &symbolic.front_cols[plan.col_ptr..plan.col_ptr + width_c];

        for k in 0..w_c {
            let pr = pivot_rows[local_col_start + k];
            let before = sub.r_vals.len();

            if pr != NONE {
                sub.rank += 1;
                let diag_val = front_buf[k * m_c + pr];
                sub.r_cols.push(f_cols[k]);
                sub.r_vals.push(diag_val);

                for c in (k + 1)..width_c {
                    let v = front_buf[c * m_c + pr];

                    if v != T::ZERO {
                        sub.r_cols.push(f_cols[c]);
                        sub.r_vals.push(v);
                    }
                }
            }

            sub.r_row_lens.push(sub.r_vals.len() - before);
        }

        let rem = m_c - r_piv_end;
        let contrib_rows = if plan.parent_front != NONE && t_c > 0 && rem > 0 {
            if rem > t_c {
                factor_front_columns(
                    &mut front_buf,
                    m_c,
                    width_c,
                    w_c,
                    width_c,
                    &mut r_cur,
                    None,
                    None,
                    &mut sub.v_data,
                    &mut sub.tau,
                    &mut wy_t,
                    &mut wy_y,
                    &mut wy_w,
                    &mut wy_w2,
                    &mut gemm_scratch,
                )?;
                r_cur - r_piv_end
            } else {
                rem
            }
        } else {
            0
        };

        let num_reflectors = r_cur;

        if contrib_rows > 0 {
            let off = sub.contrib_pool.len();

            for k in 0..t_c {
                let col_idx = w_c + k;
                let slice =
                    &front_buf[col_idx * m_c + r_piv_end..col_idx * m_c + r_piv_end + contrib_rows];
                sub.contrib_pool.extend_from_slice(slice);
            }

            sub.child_contrib_offset.push(off);
            sub.child_contrib_rows.push(contrib_rows);
        } else {
            sub.child_contrib_offset.push(0);
            sub.child_contrib_rows.push(0);
        }

        sub.front_metas.push(FrontFactorMeta {
            col_start: plan.col_start,
            pivot_cols: w_c,
            m_c,
            r_piv_end,
            num_reflectors,
            contrib_rows,
            orig_row_start: plan.orig_row_start,
            orig_row_end: plan.orig_row_end,
            child_ptr: plan.child_ptr,
            child_end: plan.child_end,
            v_start,
            tau_start,
        });
    }

    Ok(())
}

fn factor_qr_parallel_node<T: KernelScalar>(
    node_idx: usize,
    vals: &[T],
    symbolic: &SymbolicSparseQr,
    col_tols: &[T::Real],
    pivot_rows: &mut [usize],
    exec: Executor<'_>,
) -> Result<QrSubtreeOut<T>, SolveError> {
    let front_col_start = |f: usize| {
        if f < symbolic.fronts.len() {
            symbolic.fronts[f].col_start
        } else {
            symbolic.cols
        }
    };

    match symbolic.front_plan.nodes[node_idx] {
        QrFrontTask::Seq { f_start, f_end } => {
            let base_col = front_col_start(f_start);
            let end_col = front_col_start(f_end);
            let mut sub = QrSubtreeOut::new(f_end - f_start, end_col - base_col);
            factor_qr_fronts_into(
                vals, symbolic, col_tols, f_start, base_col, f_start, f_end, pivot_rows, &mut sub,
                exec,
            )?;
            Ok(sub)
        }
        QrFrontTask::Fork {
            left,
            right,
            f_start,
            f_mid,
            f_sep,
            f_end,
        } => {
            let base_col = front_col_start(f_start);
            let end_col = front_col_start(f_end);

            if exec.lanes() <= 1 {
                let mut sub = QrSubtreeOut::new(f_end - f_start, end_col - base_col);
                factor_qr_fronts_into(
                    vals, symbolic, col_tols, f_start, base_col, f_start, f_end, pivot_rows,
                    &mut sub, exec,
                )?;
                return Ok(sub);
            }

            let mid_col = front_col_start(f_mid);
            let sep_col = front_col_start(f_sep);
            let left_cols = mid_col - base_col;
            let right_cols = sep_col - mid_col;

            let (mut merged, right_sub) = {
                let (piv_l, rem) = pivot_rows.split_at_mut(left_cols);
                let (piv_r, _) = rem.split_at_mut(right_cols);

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| factor_qr_parallel_node(left, vals, symbolic, col_tols, piv_l, el),
                    |er, _| factor_qr_parallel_node(right, vals, symbolic, col_tols, piv_r, er),
                );

                (res_l?, res_r?)
            };

            merged.merge(right_sub);

            if f_sep < f_end {
                factor_qr_fronts_into(
                    vals,
                    symbolic,
                    col_tols,
                    f_start,
                    base_col,
                    f_sep,
                    f_end,
                    pivot_rows,
                    &mut merged,
                    exec,
                )?;
            }

            Ok(merged)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_qr_into<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    symbolic: &SymbolicSparseQr,
    options: SparseQrOptions,
    exec: Executor<'_>,
    out: &mut SparseQr<T>,
    front_buf: &mut Vec<T>,
    contrib_pool: &mut Vec<T>,
    child_contrib_offset: &mut Vec<usize>,
    child_contrib_rows: &mut Vec<usize>,
    col_scale: &mut Vec<T::Real>,
    col_tols: &mut Vec<T::Real>,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if let Some(tol) = options.rank_tolerance
        && (!tol.is_finite() || tol < 0.0)
    {
        return Err(SolveError::InvalidOption {
            name: "rank_tolerance",
            requirement: "finite and nonnegative",
        });
    }

    let (m, n) = (a.nrows(), a.ncols());

    if m != symbolic.rows || n != symbolic.cols {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.rows, symbolic.cols),
            actual: (m, n),
        });
    }

    if a.major() != symbolic.major
        || a.nnz() != symbolic.nnz
        || a.pattern_hash() != symbolic.pattern_hash
    {
        return Err(SolveError::SymbolicMismatch);
    }

    let vals = a.values();

    for &v in vals {
        if !v.is_finite() {
            return Err(NumericError::NonFinite.into());
        }
    }

    out.rows = m;
    out.cols = n;
    out.rank = 0;
    out.rank_tolerance = T::Real::ZERO;
    out.col_perm.clear();
    out.col_perm.extend_from_slice(&symbolic.col_perm);
    out.unperm_swaps.clear();
    out.unperm_swaps.extend_from_slice(&symbolic.unperm_swaps);
    out.sorted_active_rows.clear();
    out.sorted_active_rows
        .extend_from_slice(&symbolic.sorted_active_rows);
    out.r_ptrs.clear();
    out.r_cols.clear();
    out.r_vals.clear();
    out.front_metas.clear();
    out.front_orig_rows.clear();
    out.front_orig_rows
        .extend_from_slice(&symbolic.front_orig_rows);
    out.front_children.clear();
    out.front_children
        .extend_from_slice(&symbolic.front_children);
    out.pivot_rows.clear();
    out.pivot_rows.resize(n, NONE);
    out.v_data.clear();
    out.tau.clear();

    if n == 0 {
        out.r_ptrs.push(0);
        out.rank_tolerance = options
            .rank_tolerance
            .map_or(T::Real::ZERO, T::Real::from_f64);
        return Ok(());
    }

    let active_rows = symbolic.front_orig_rows.len();

    if active_rows == 0 {
        out.r_ptrs.resize(n + 1, 0);
        out.rank = 0;
        out.rank_tolerance = options
            .rank_tolerance
            .map_or(T::Real::ZERO, T::Real::from_f64);

        if !options.allow_rank_deficient {
            return Err(SolveError::rank_deficient(0, n));
        }

        return Ok(());
    }

    // Compute per-column max magnitude and nonzero row count for rank tolerance scaling.
    col_scale.clear();
    col_scale.resize(n, T::Real::ZERO);
    let mut nonzero_rows = 0usize;

    for row_idx in 0..active_rows {
        let start = symbolic.in_ptrs[row_idx];
        let end = symbolic.in_ptrs[row_idx + 1];
        let mut row_has_nz = false;

        for p in start..end {
            let v = vals[symbolic.in_src_offsets[p]];

            if v != T::ZERO {
                row_has_nz = true;
                let ord_c = symbolic.in_cols[p];
                let mag = v.abs();

                if mag > col_scale[ord_c] {
                    col_scale[ord_c] = mag;
                }
            }
        }

        if row_has_nz {
            nonzero_rows += 1;
        }
    }

    let row_scale = T::Real::from_usize(nonzero_rows.max(1)).unwrap_or(T::Real::ONE);
    let eps_row = T::Real::EPSILON * row_scale;
    let mut max_col_scale = T::Real::ZERO;

    for &s in col_scale.iter() {
        if s > max_col_scale {
            max_col_scale = s;
        }
    }

    col_tols.clear();
    col_tols.resize(n, T::Real::ZERO);

    match options.rank_tolerance {
        Some(user_tol) => {
            let tol = T::Real::from_f64(user_tol);
            col_tols.fill(tol);
            out.rank_tolerance = tol;
        }
        None => {
            for (dst, &s) in col_tols.iter_mut().zip(col_scale.iter()) {
                *dst = eps_row * s;
            }

            out.rank_tolerance = eps_row * max_col_scale;
        }
    }

    let num_fronts = symbolic.fronts.len();

    if exec.lanes() > 1 && symbolic.front_plan.has_parallelism() {
        let root = factor_qr_parallel_node(0, vals, symbolic, col_tols, &mut out.pivot_rows, exec)?;

        out.r_ptrs.reserve(n + 1);
        out.r_ptrs.push(0usize);
        let mut acc = 0usize;

        for &len in &root.r_row_lens {
            acc += len;
            out.r_ptrs.push(acc);
        }

        out.r_cols = root.r_cols;
        out.r_vals = root.r_vals;
        out.v_data = root.v_data;
        out.tau = root.tau;
        out.front_metas = root.front_metas;
        out.rank = root.rank;

        if out.rank < n && !options.allow_rank_deficient {
            return Err(SolveError::rank_deficient(out.rank, n));
        }

        return Ok(());
    }

    contrib_pool.clear();
    child_contrib_offset.clear();
    child_contrib_offset.resize(num_fronts, 0);
    child_contrib_rows.clear();
    child_contrib_rows.resize(num_fronts, 0);

    out.r_ptrs.reserve(n + 1);
    out.r_ptrs.push(0usize);
    out.front_metas.reserve(num_fronts);

    let mut total_rank = 0usize;

    for (f, plan) in symbolic.fronts.iter().enumerate() {
        let w_c = plan.pivot_cols;
        let width_c = plan.width;
        let t_c = width_c - w_c;
        let n_orig = plan.orig_row_end - plan.orig_row_start;

        let mut m_c = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            m_c += child_contrib_rows[child];
        }

        debug_assert!(m_c <= plan.max_rows);

        let v_start = out.v_data.len();
        let tau_start = out.tau.len();

        if m_c == 0 {
            out.pivot_rows[plan.col_start..plan.col_start + w_c].fill(NONE);
            out.r_ptrs.resize(out.r_ptrs.len() + w_c, out.r_vals.len());

            out.front_metas.push(FrontFactorMeta {
                col_start: plan.col_start,
                pivot_cols: w_c,
                m_c: 0,
                r_piv_end: 0,
                num_reflectors: 0,
                contrib_rows: 0,
                orig_row_start: plan.orig_row_start,
                orig_row_end: plan.orig_row_end,
                child_ptr: plan.child_ptr,
                child_end: plan.child_end,
                v_start,
                tau_start,
            });
            continue;
        }

        // Assemble dense column-major frontal matrix `front_buf` (`m_c × width_c`).
        front_buf.clear();
        front_buf.resize(m_c * width_c, T::ZERO);

        for (local_r, row_idx) in (plan.orig_row_start..plan.orig_row_end).enumerate() {
            let start = symbolic.in_ptrs[row_idx];
            let end = symbolic.in_ptrs[row_idx + 1];

            for p in start..end {
                let v = vals[symbolic.in_src_offsets[p]];

                if v != T::ZERO {
                    let lc = symbolic.in_local_cols[p];
                    front_buf[lc * m_c + local_r] = v;
                }
            }
        }

        let mut row_off = n_orig;

        for &child in &symbolic.front_children[plan.child_ptr..plan.child_end] {
            let cr = child_contrib_rows[child];

            if cr == 0 {
                continue;
            }

            let c_plan = &symbolic.fronts[child];
            let c_tc = c_plan.width - c_plan.pivot_cols;
            let c_off = child_contrib_offset[child];
            let map_ptr = c_plan.parent_col_map_ptr;

            for k in 0..c_tc {
                let dst_col = symbolic.child_to_parent_col[map_ptr + k];
                let src = &contrib_pool[c_off + k * cr..c_off + (k + 1) * cr];
                front_buf[dst_col * m_c + row_off..dst_col * m_c + row_off + cr]
                    .copy_from_slice(src);
            }

            row_off += cr;
        }

        // Eliminate pivot columns `0..w_c` using blocked Compact-WY Householder reflections.
        let mut r_cur = 0usize;
        factor_front_columns(
            front_buf,
            m_c,
            width_c,
            0,
            w_c,
            &mut r_cur,
            Some(&col_tols[plan.col_start..plan.col_start + w_c]),
            Some(&mut out.pivot_rows[plan.col_start..plan.col_start + w_c]),
            &mut out.v_data,
            &mut out.tau,
            wy_t,
            wy_y,
            wy_w,
            wy_w2,
            gemm_scratch,
        )?;

        let r_piv_end = r_cur;

        // Extract sparse upper-triangular `R` rows `plan.col_start..plan.col_start + w_c`.
        let f_cols = &symbolic.front_cols[plan.col_ptr..plan.col_ptr + width_c];

        for k in 0..w_c {
            let pr = out.pivot_rows[plan.col_start + k];

            if pr != NONE {
                total_rank += 1;
                let diag_val = front_buf[k * m_c + pr];
                out.r_cols.push(f_cols[k]);
                out.r_vals.push(diag_val);

                for c in (k + 1)..width_c {
                    let v = front_buf[c * m_c + pr];

                    if v != T::ZERO {
                        out.r_cols.push(f_cols[c]);
                        out.r_vals.push(v);
                    }
                }
            }

            out.r_ptrs.push(out.r_vals.len());
        }

        // Compress (if tall) and emit the contribution block for `plan.parent_front`.
        let rem = m_c - r_piv_end;
        let contrib_rows = if plan.parent_front != NONE && t_c > 0 && rem > 0 {
            if rem > t_c {
                factor_front_columns(
                    front_buf,
                    m_c,
                    width_c,
                    w_c,
                    width_c,
                    &mut r_cur,
                    None,
                    None,
                    &mut out.v_data,
                    &mut out.tau,
                    wy_t,
                    wy_y,
                    wy_w,
                    wy_w2,
                    gemm_scratch,
                )?;
                r_cur - r_piv_end
            } else {
                rem
            }
        } else {
            0
        };

        let num_reflectors = r_cur;

        if contrib_rows > 0 {
            let off = contrib_pool.len();

            for k in 0..t_c {
                let col_idx = w_c + k;
                let slice =
                    &front_buf[col_idx * m_c + r_piv_end..col_idx * m_c + r_piv_end + contrib_rows];
                contrib_pool.extend_from_slice(slice);
            }

            child_contrib_offset[f] = off;
            child_contrib_rows[f] = contrib_rows;
        }

        out.front_metas.push(FrontFactorMeta {
            col_start: plan.col_start,
            pivot_cols: w_c,
            m_c,
            r_piv_end,
            num_reflectors,
            contrib_rows,
            orig_row_start: plan.orig_row_start,
            orig_row_end: plan.orig_row_end,
            child_ptr: plan.child_ptr,
            child_end: plan.child_end,
            v_start,
            tau_start,
        });
    }

    out.rank = total_rank;

    if total_rank < n && !options.allow_rank_deficient {
        return Err(SolveError::rank_deficient(total_rank, n));
    }

    Ok(())
}

impl<T: KernelScalar> SparseQr<T> {
    fn empty() -> Self {
        Self {
            rows: 0,
            cols: 0,
            rank: 0,
            rank_tolerance: T::Real::ZERO,
            col_perm: Vec::new(),
            unperm_swaps: Vec::new(),
            r_ptrs: vec![0],
            r_cols: Vec::new(),
            r_vals: Vec::new(),
            sorted_active_rows: Vec::new(),
            front_metas: Vec::new(),
            front_orig_rows: Vec::new(),
            front_children: Vec::new(),
            pivot_rows: Vec::new(),
            v_data: Vec::new(),
            tau: Vec::new(),
        }
    }

    /// Factor a real or complex CSR or CSC matrix requiring full column rank.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Householder reflection overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn new<I: SparseIndex>(a: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic(a, &sym)
    }

    /// Alias for [`Self::new`], factoring a real or complex CSR or CSC matrix.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`Self::new`].
    pub fn factor<I: SparseIndex>(a: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::new(a)
    }

    /// Factor `a` using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if
    /// `a` contains a non-finite entry, [`SolveError::OutOfRange`] on numerical overflow, or
    /// [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`] if `a` lacks full column
    /// rank and `!options.allow_rank_deficient`.
    pub fn factor_with_options<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        options: SparseQrOptions,
    ) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic_options(a, &sym, options)
    }

    /// Factor `a` allowing rank-deficient matrices so callers can inspect [`Self::rank`],
    /// [`Self::is_full_rank`], and [`Self::r_factor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, or [`SolveError::OutOfRange`]
    /// on numerical overflow.
    pub fn factor_rank_revealing<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::factor_with_options(a, SparseQrOptions::rank_revealing())
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis (skipping COLAMD and
    /// elimination-tree symbolic analysis).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<Self, SolveError> {
        Self::factor_with_symbolic_options(a, symbolic, SparseQrOptions::default())
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis and explicit
    /// [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_options<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<Self, SolveError> {
        let mut qr = Self::empty();
        qr.refactor_with_options(a, symbolic, options)?;
        Ok(qr)
    }

    /// Factor `a` using `exec` to execute independent column-elimination-tree front subtrees in
    /// parallel when `exec.lanes() > 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `a.nrows() < a.ncols()`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_executor<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic_executor(a, &sym, SparseQrOptions::default(), exec)
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis, explicit [`SparseQrOptions`],
    /// and a parallel [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is invalid, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn factor_with_symbolic_executor<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let mut qr = Self::empty();
        qr.refactor_with_executor(a, symbolic, options, exec)?;
        Ok(qr)
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic`, requiring full column rank.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Householder reflection overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn refactor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<(), SolveError> {
        self.refactor_with_options(a, symbolic, SparseQrOptions::default())
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic` using explicit [`SparseQrOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.rank_tolerance` is invalid,
    /// [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does not match
    /// `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] on numerical overflow, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank and
    /// `!options.allow_rank_deficient`.
    pub fn refactor_with_options<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
    ) -> Result<(), SolveError> {
        self.refactor_with_executor(a, symbolic, options, Executor::Seq)
    }

    /// Recompute numeric frontal reflectors and flat CSR `R` in place for a matrix matching
    /// `symbolic` using explicit [`SparseQrOptions`] and a parallel [`Executor`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `options.rank_tolerance` is invalid, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `a` does not match `symbolic`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`]
    /// on numerical overflow, or [`SolveError::Numeric`] wrapping [`NumericError::RankDeficient`]
    /// if `a` lacks full column rank and `!options.allow_rank_deficient`.
    pub fn refactor_with_executor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
        options: SparseQrOptions,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let mut front_buf = Vec::new();
        let mut contrib_pool = Vec::new();
        let mut child_contrib_offset = Vec::new();
        let mut child_contrib_rows = Vec::new();
        let mut col_scale = Vec::new();
        let mut col_tols = Vec::new();
        let mut wy_t = Vec::new();
        let mut wy_y = Vec::new();
        let mut wy_w = Vec::new();
        let mut wy_w2 = Vec::new();
        let mut gemm_scratch = MemBuffer::new(StackReq::EMPTY);

        factor_qr_into(
            a,
            symbolic,
            options,
            exec,
            self,
            &mut front_buf,
            &mut contrib_pool,
            &mut child_contrib_offset,
            &mut child_contrib_rows,
            &mut col_scale,
            &mut col_tols,
            &mut wy_t,
            &mut wy_y,
            &mut wy_w,
            &mut wy_w2,
            &mut gemm_scratch,
        )
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Detected numerical column rank (`<= ncols()`).
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Returns `true` if all `ncols()` columns are numerically independent (`rank() == ncols()`).
    #[inline]
    pub fn is_full_rank(&self) -> bool {
        self.rank == self.cols
    }

    /// Representative rank tolerance used during factorization (either the explicit
    /// `SparseQrOptions::rank_tolerance` or `EPSILON * nonzero_rows * max_abs_entry`).
    #[inline]
    pub fn rank_tolerance(&self) -> T::Real {
        self.rank_tolerance
    }

    /// Number of stored nonzeros in the flat CSR upper-triangular factor `R`.
    #[inline]
    pub fn r_nnz(&self) -> usize {
        self.r_vals.len()
    }

    /// Number of stored elementary Householder reflections across all fronts.
    #[inline]
    pub fn num_rotations(&self) -> usize {
        self.tau.len()
    }

    /// Number of stored elementary Householder reflections across all fronts.
    #[inline]
    pub fn num_reflectors(&self) -> usize {
        self.tau.len()
    }

    /// COLAMD + etree-postorder column permutation (`col_perm[k]` is the original column at
    /// ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Extract the upper-triangular `ncols × ncols` CSR factor `R` in COLAMD-ordered column
    /// coordinates, satisfying `R^H R = P^T A^H A P` where `P` is defined by [`Self::col_perm`].
    pub fn r_factor(&self) -> CompressedMat<T, usize> {
        let pattern = CompressedPattern::from_validated(
            Major::Row,
            self.cols,
            self.cols,
            self.r_ptrs.clone(),
            self.r_cols.clone(),
        );
        CompressedMat::from_pattern_and_values(pattern, self.r_vals.clone())
            .expect("internal R factor matches validated pattern")
    }
}
