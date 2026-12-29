//! Staged static/mutable sparse LU factorization via exact Schur-complement reduction.
//!
//! Partitions an `n × n` sparse matrix `A` into a static (invariant) index subset `S` and a
//! mutable subset `M`:
//!
//! ```text
//! P A P^T = [ A_SS  A_SM ]
//!           [ A_MS  A_MM ]
//! ```
//!
//! - **Stage 1 ([`StagedLuWorkspace::factor_static`])**: factors `A_SS` once (optionally with a
//!   pinned pivot prefix) and caches the sparse Schur complement contribution
//!   `-ΔS = -A_MS * A_SS^{-1} * A_SM` onto the mutable suffix `M`.
//! - **Stage 2 ([`StagedLuWorkspace::factor_mutable`])**: updates only `S = A_MM - ΔS` (dimension
//!   `|M| × |M|`) and refactors it using a pattern-locked [`SparseLuWorkspace`] with **zero heap
//!   allocations** on warm iterations.
//! - **Stage 3 ([`StagedSparseLu`])**: solves `op(A) * X = B` (`NoTrans`, `Trans`, `ConjTrans`)
//!   exactly via block forward/backward elimination using the cached `A_SS` and `S` factors.
use std::sync::Arc;

use super::{
    LuOptions, NumericLuOptions, RefactorStatus, SparseLu, SparseLuWorkspace, SymbolicLu,
    SymbolicLuOptions,
};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::coo::Coo;
use crate::index::SparseIndex;
use crate::spmv::spmv;
use gemmstone_core::{
    Accum, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, KernelScalar,
    LANE_ALIGN, MatrixViewMut, MemBuffer, MemStack, Scratch, SolveError, StackReq, StructureError,
    VectorView, VectorViewMut,
};

/// Immutable symbolic partition separating static (invariant) and mutable indices for
/// [`StagedLuWorkspace`].
///
/// Cloneable in O(1) (`Arc`-backed) and shareable across scalar types (`f64`, `Complex<f64>`, etc.)
/// and concurrent worker lanes.
#[derive(Clone, Debug)]
pub struct StagedLuPlan<I: SparseIndex = usize> {
    coordinates: CompressedPattern<I>,
    n: usize,
    n_static: usize,
    n_mutable: usize,
    static_indices: Arc<[usize]>,
    mutable_indices: Arc<[usize]>,
    ss_symbolic: SymbolicLu<I>,
    ss_src_indices: Arc<[usize]>,
    sm_pattern: CompressedPattern<I>,
    sm_src_indices: Arc<[usize]>,
    active_sm_cols: Arc<[usize]>,
    ms_pattern: CompressedPattern<I>,
    ms_src_indices: Arc<[usize]>,
    mm_pattern: CompressedPattern<I>,
    mm_src_indices: Arc<[usize]>,
    symbolic_options: SymbolicLuOptions,
}

impl<I: SparseIndex> StagedLuPlan<I> {
    /// Analyze a square CSC or CSR pattern partitioned by `mutable_mask` (`false` = static prefix
    /// factored once, `true` = mutable suffix refactored on every update).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square,
    /// [`SolveError::DimensionMismatch`] if `mutable_mask.len() != pattern.nrows()`, or
    /// [`SolveError`] if submatrix conversion or symbolic analysis fails.
    pub fn analyze(
        pattern: &CompressedPattern<I>,
        mutable_mask: &[bool],
        options: SymbolicLuOptions,
    ) -> Result<Self, SolveError> {
        Self::analyze_with_pinned(pattern, mutable_mask, &[], options)
    }

    /// Analyze a square CSC or CSR pattern with a static/mutable partition and optional
    /// `pinned_pivots` (`(orig_row, orig_col)` pairs belonging to the static subset `S`,
    /// eliminated first in caller order inside `A_SS`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square,
    /// [`SolveError::DimensionMismatch`] if `mutable_mask.len() != pattern.nrows()`,
    /// [`SolveError::InvalidOption`] if any `(row, col)` in `pinned_pivots` is out of bounds,
    /// belongs to the mutable subset, duplicates an index, or is structurally absent from `A_SS`,
    /// or [`SolveError`] if submatrix conversion or index representation fails.
    pub fn analyze_with_pinned(
        pattern: &CompressedPattern<I>,
        mutable_mask: &[bool],
        pinned_pivots: &[(usize, usize)],
        options: SymbolicLuOptions,
    ) -> Result<Self, SolveError> {
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = pattern.nrows();
        if mutable_mask.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (mutable_mask.len(), 1),
            });
        }

        let mut static_indices = Vec::new();
        let mut mutable_indices = Vec::new();
        let mut local_pos = vec![0usize; n];
        for (i, &is_mut) in mutable_mask.iter().enumerate() {
            if is_mut {
                local_pos[i] = mutable_indices.len();
                mutable_indices.push(i);
            } else {
                local_pos[i] = static_indices.len();
                static_indices.push(i);
            }
        }
        let n_static = static_indices.len();
        let n_mutable = mutable_indices.len();

        let mut local_pinned = Vec::with_capacity(pinned_pivots.len());
        for &(r, c) in pinned_pivots {
            if r >= n || c >= n || mutable_mask[r] || mutable_mask[c] {
                return Err(SolveError::InvalidOption {
                    name: "pinned_pivots",
                    requirement: "in-bounds static (non-mutable) (row, col) pairs",
                });
            }
            local_pinned.push((local_pos[r], local_pos[c]));
        }

        // Convert to CSC coordinates once while retaining exact source offsets into `pattern`.
        let (csc_pat, csc_to_orig) = pattern.to_major_with_perm(Major::Col)?;
        let ptrs = csc_pat.ptrs();
        let indices = csc_pat.indices();

        let build_sub_csc = |sub_rows: usize,
                             sub_cols: usize,
                             col_orig_list: &[usize],
                             want_row_mut: bool|
         -> Result<(CompressedPattern<I>, Vec<usize>), StructureError> {
            let mut sub_ptrs = Vec::with_capacity(sub_cols + 1);
            let mut sub_indices = Vec::new();
            let mut src_map = Vec::new();
            sub_ptrs.push(I::zero());
            for &orig_c in col_orig_list {
                let p0 = ptrs[orig_c].to_usize();
                let p1 = ptrs[orig_c + 1].to_usize();
                // Collect entries in column `orig_c` targeting the chosen row subset, then sort
                // by local row index so the resulting CSC lane is strictly sorted.
                let col_start = sub_indices.len();
                for pos in p0..p1 {
                    let orig_r = indices[pos].to_usize();
                    if mutable_mask[orig_r] == want_row_mut {
                        let lr = I::try_from_usize(local_pos[orig_r])
                            .ok_or(StructureError::IndexOverflow)?;
                        let orig_offset = csc_to_orig.as_ref().map_or(pos, |m| m[pos]);
                        sub_indices.push(lr);
                        src_map.push(orig_offset);
                    }
                }
                // `local_pos` is monotonically increasing within both the static and mutable
                // subsets because we scanned `0..n` in ascending order, so `sub_indices[col_start..]`
                // is already strictly ascending!
                debug_assert!(sub_indices[col_start..].windows(2).all(|w| w[0] < w[1]));
                sub_ptrs.push(
                    I::try_from_usize(sub_indices.len()).ok_or(StructureError::IndexOverflow)?,
                );
            }
            let pat =
                CompressedPattern::new(Major::Col, sub_rows, sub_cols, sub_ptrs, sub_indices)?;
            Ok((pat, src_map))
        };

        let (ss_pattern, ss_src_indices) =
            build_sub_csc(n_static, n_static, &static_indices, false)?;
        let (sm_pattern, sm_src_indices) =
            build_sub_csc(n_static, n_mutable, &mutable_indices, false)?;
        let (ms_pattern, ms_src_indices) =
            build_sub_csc(n_mutable, n_static, &static_indices, true)?;
        let (mm_pattern, mm_src_indices) =
            build_sub_csc(n_mutable, n_mutable, &mutable_indices, true)?;

        let active_sm_cols: Vec<usize> = (0..n_mutable)
            .filter(|&j| !sm_pattern.lane_indices(j).is_empty())
            .collect();

        let ss_symbolic = if local_pinned.is_empty() {
            SymbolicLu::with_options(&ss_pattern, options)?
        } else {
            SymbolicLu::with_pinned_pivots(&ss_pattern, &local_pinned, options)?
        };

        Ok(Self {
            coordinates: pattern.clone(),
            n,
            n_static,
            n_mutable,
            static_indices: static_indices.into(),
            mutable_indices: mutable_indices.into(),
            ss_symbolic,
            ss_src_indices: ss_src_indices.into(),
            sm_pattern,
            sm_src_indices: sm_src_indices.into(),
            active_sm_cols: active_sm_cols.into(),
            ms_pattern,
            ms_src_indices: ms_src_indices.into(),
            mm_pattern,
            mm_src_indices: mm_src_indices.into(),
            symbolic_options: options,
        })
    }

    /// Original square pattern bound to this staged plan.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.coordinates
    }

    /// Total order `n = static_dim() + mutable_dim()`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of static (invariant) rows/columns eliminated in Stage 1.
    #[inline]
    pub fn static_dim(&self) -> usize {
        self.n_static
    }

    /// Number of mutable rows/columns retained in the Stage 2 Schur complement.
    #[inline]
    pub fn mutable_dim(&self) -> usize {
        self.n_mutable
    }

    /// Original indices belonging to the static prefix `S`.
    #[inline]
    pub fn static_indices(&self) -> &[usize] {
        &self.static_indices
    }

    /// Original indices belonging to the mutable suffix `M`.
    #[inline]
    pub fn mutable_indices(&self) -> &[usize] {
        &self.mutable_indices
    }

    /// Symbolic LU plan for the static submatrix `A_SS`.
    #[inline]
    pub fn static_symbolic(&self) -> &SymbolicLu<I> {
        &self.ss_symbolic
    }

    /// Number of nonzero coupling columns in `A_SM` requiring a static solve during Stage 1.
    #[inline]
    pub fn active_coupling_cols(&self) -> usize {
        self.active_sm_cols.len()
    }

    /// Construct a fresh [`StagedLuWorkspace`] sharing this immutable plan.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn workspace<T: KernelScalar>(
        &self,
        options: NumericLuOptions,
    ) -> Result<StagedLuWorkspace<T, I>, SolveError> {
        StagedLuWorkspace::from_plan(self.clone(), options)
    }
}

/// Completed two-stage sparse LU factorization supporting exact `NoTrans`, `Trans`, and
/// `ConjTrans` solves with **zero heap allocations**.
pub struct StagedSparseLu<T: KernelScalar, I: SparseIndex = usize> {
    plan: StagedLuPlan<I>,
    ss_ws: SparseLuWorkspace<T, I>,
    a_sm: CompressedMat<T, I>,
    a_ms: CompressedMat<T, I>,
    schur_ws: Option<SparseLuWorkspace<T, I>>,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for StagedSparseLu<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedSparseLu")
            .field("nrows", &self.plan.n)
            .field("static_dim", &self.plan.n_static)
            .field("mutable_dim", &self.plan.n_mutable)
            .finish()
    }
}

impl<T: KernelScalar, I: SparseIndex> StagedSparseLu<T, I> {
    /// Immutable staged symbolic partition.
    #[inline]
    pub fn plan(&self) -> &StagedLuPlan<I> {
        &self.plan
    }

    /// Order of the factored system.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.plan.n
    }

    /// Borrow the static prefix `A_SS` sparse LU factor (if `static_dim() > 0`).
    #[inline]
    pub fn static_factor(&self) -> Option<&SparseLu<T, I>> {
        (self.plan.n_static > 0)
            .then(|| self.ss_ws.current())
            .flatten()
    }

    /// Borrow the reduced Schur complement `S = A_MM - A_MS A_SS^{-1} A_SM` factor
    /// (if `mutable_dim() > 0`).
    #[inline]
    pub fn schur_factor(&self) -> Option<&SparseLu<T, I>> {
        self.schur_ws.as_ref().and_then(SparseLuWorkspace::current)
    }

    /// Refactor status of the most recent mutable Schur complement update.
    #[inline]
    pub fn schur_status(&self) -> Option<RefactorStatus> {
        self.schur_factor().and_then(SparseLu::status)
    }

    /// Scratch memory required for [`Self::solve_in_place`] / [`Self::solve_vec_in_place`].
    pub fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let ns = self.plan.n_static;
        let nm = self.plan.n_mutable;
        let ys = if ns > 0 {
            StackReq::new_aligned::<T>(ns, LANE_ALIGN)
        } else {
            StackReq::EMPTY
        };
        let bm = if nm > 0 {
            StackReq::new_aligned::<T>(nm, LANE_ALIGN)
        } else {
            StackReq::EMPTY
        };
        let tmp_s = if ns > 0 && nm > 0 {
            StackReq::new_aligned::<T>(ns, LANE_ALIGN)
        } else {
            StackReq::EMPTY
        };
        let ss_req = if ns > 0 {
            self.plan.ss_symbolic.solve_scratch_req::<T>(1, exec)
        } else {
            StackReq::EMPTY
        };
        let schur_req = self.schur_ws.as_ref().map_or(StackReq::EMPTY, |w| {
            w.symbolic().solve_scratch_req::<T>(1, exec)
        });
        ys.and(bm).and(tmp_s).and(ss_req.or(schur_req))
    }

    /// Solve `op(A) * X = B` in place with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors
    /// are invalid, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_scratch_req`], [`SolveError::NonFinite`] if `rhs` is non-finite, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve `op(A) * x = b` in place with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors are
    /// invalid, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_scratch_req`], [`SolveError::NonFinite`] if `rhs` is non-finite, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs.into_matrix(), mode, exec, scratch.into())
    }

    /// Solve a block of right-hand sides (`A * X = rhs`), allocating output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve(
        &self,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve(self, rhs)
    }

    /// Solve `op(A) * X = rhs` reusing existing static and Schur factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_trans(
        &self,
        mode: ConjTrans,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve the adjoint system `Aᴴ * X = rhs` reusing existing static and Schur factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_conj_trans(
        &self,
        rhs: crate::MatrixView<'_, T>,
    ) -> Result<gemmstone_matrix::Mat<T>, SolveError> {
        self.solve_trans(ConjTrans::ConjTrans, rhs)
    }

    /// Solve `A * x = rhs` for a single vector, allocating output and scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_vec(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        gemmstone_matrix::solve::solve_vec(self, rhs)
    }

    /// Solve `op(A) * x = rhs` for a single vector reusing existing static and Schur factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_vec_trans(
        &self,
        mode: ConjTrans,
        rhs: VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
    }

    /// Solve the adjoint vector system `Aᴴ * x = rhs` reusing existing static and Schur factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()`,
    /// [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_vec_conj_trans(
        &self,
        rhs: VectorView<'_, T>,
    ) -> Result<gemmstone_matrix::Col<T>, SolveError> {
        self.solve_vec_trans(ConjTrans::ConjTrans, rhs)
    }

    /// Solve `A * x = b` on a contiguous slice with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors are
    /// invalid, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_scratch_req`], [`SolveError::NonFinite`] if `rhs` is non-finite, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_slice_in_place<'s>(
        &self,
        rhs: &mut [T],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_slice_trans_in_place(rhs, ConjTrans::NoTrans, exec, scratch)
    }

    /// Solve `op(A) * x = b` on a contiguous slice with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.len() != self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors are
    /// invalid, [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_scratch_req`], [`SolveError::NonFinite`] if `rhs` is non-finite, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_slice_trans_in_place<'s>(
        &self,
        rhs: &mut [T],
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_in_place(VectorViewMut::from_slice(rhs), mode, exec, scratch)
    }

    /// Solve `A * x = rhs` into `x` using a temporary growable buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` length does not match
    /// `self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_into(&self, rhs: &[T], x: &mut [T]) -> Result<(), SolveError> {
        gemmstone_core::SolveWorkspace::growable(Executor::Seq).solve_into(self, rhs, x)
    }

    /// Solve `op(A) * x = rhs` into `x` using a temporary growable buffer.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `x` length does not match
    /// `self.nrows()`, [`SolveError::InvalidFactorization`] if internal factors are invalid,
    /// [`SolveError::NonFinite`] if `rhs` is non-finite, or [`SolveError::OutOfRange`] on
    /// numeric overflow.
    pub fn solve_trans_into(
        &self,
        mode: ConjTrans,
        rhs: &[T],
        x: &mut [T],
    ) -> Result<(), SolveError> {
        let n = self.nrows();

        if rhs.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        x.copy_from_slice(rhs);
        let mut buf = MemBuffer::new(self.solve_scratch_req(Executor::Seq));
        self.solve_slice_trans_in_place(x, mode, Executor::Seq, &mut buf)
    }
}

impl<T: KernelScalar, I: SparseIndex> Factorization<T> for StagedSparseLu<T, I> {
    fn dim(&self) -> usize {
        self.plan.n
    }

    fn solve_scratch_req(&self, _nrhs: usize, exec: Executor<'_>) -> StackReq {
        StagedSparseLu::solve_scratch_req(self, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.plan.n;
        let (m, nrhs) = rhs.shape();
        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        let ns = self.plan.n_static;
        let nm = self.plan.n_mutable;
        let ss_lu = if ns > 0 {
            Some(
                self.ss_ws
                    .current()
                    .ok_or(SolveError::InvalidFactorization)?,
            )
        } else {
            None
        };
        let schur_lu = if nm > 0 {
            Some(
                self.schur_ws
                    .as_ref()
                    .and_then(SparseLuWorkspace::current)
                    .ok_or(SolveError::InvalidFactorization)?,
            )
        } else {
            None
        };

        let stack = scratch.try_as_stack(StagedSparseLu::solve_scratch_req(self, exec))?;
        let (mut y_s, stack) = if ns > 0 {
            stack.make_aligned_with::<T>(ns, LANE_ALIGN, |_| T::ZERO)
        } else {
            stack.make_aligned_with::<T>(0, LANE_ALIGN, |_| T::ZERO)
        };
        let (mut b_m, stack) = if nm > 0 {
            stack.make_aligned_with::<T>(nm, LANE_ALIGN, |_| T::ZERO)
        } else {
            stack.make_aligned_with::<T>(0, LANE_ALIGN, |_| T::ZERO)
        };
        let (mut tmp_s, sub_stack) = if ns > 0 && nm > 0 {
            stack.make_aligned_with::<T>(ns, LANE_ALIGN, |_| T::ZERO)
        } else {
            stack.make_aligned_with::<T>(0, LANE_ALIGN, |_| T::ZERO)
        };

        for col in 0..nrhs {
            exec.check_cancelled()?;
            for i in 0..n {
                if !rhs[(i, col)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }

            for (loc, &orig) in self.plan.static_indices.iter().enumerate() {
                y_s[loc] = rhs[(orig, col)];
            }
            for (loc, &orig) in self.plan.mutable_indices.iter().enumerate() {
                b_m[loc] = rhs[(orig, col)];
            }

            match mode {
                ConjTrans::NoTrans => {
                    if let Some(lu_ss) = ss_lu {
                        lu_ss.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut y_s),
                            ConjTrans::NoTrans,
                            exec,
                            &mut *sub_stack,
                        )?;
                    }
                    if let Some(lu_s) = schur_lu {
                        if ns > 0 {
                            spmv(
                                self.a_ms.as_view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&y_s),
                                VectorViewMut::from_slice(&mut b_m),
                                Accum::Add,
                                -T::ONE,
                            )?;
                        }
                        lu_s.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut b_m),
                            ConjTrans::NoTrans,
                            exec,
                            &mut *sub_stack,
                        )?;
                    }
                    if let Some(lu_ss) = ss_lu
                        && nm > 0
                    {
                        spmv(
                            self.a_sm.as_view(),
                            ConjTrans::NoTrans,
                            VectorView::from_slice(&b_m),
                            VectorViewMut::from_slice(&mut tmp_s),
                            Accum::Replace,
                            T::ONE,
                        )?;
                        lu_ss.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut tmp_s),
                            ConjTrans::NoTrans,
                            exec,
                            &mut *sub_stack,
                        )?;
                        for (ys, &ts) in y_s.iter_mut().zip(tmp_s.iter()) {
                            let v = *ys - ts;
                            if !v.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            *ys = v;
                        }
                    }
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    if let Some(lu_ss) = ss_lu {
                        lu_ss.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut y_s),
                            mode,
                            exec,
                            &mut *sub_stack,
                        )?;
                    }
                    if let Some(lu_s) = schur_lu {
                        if ns > 0 {
                            spmv(
                                self.a_sm.as_view(),
                                mode,
                                VectorView::from_slice(&y_s),
                                VectorViewMut::from_slice(&mut b_m),
                                Accum::Add,
                                -T::ONE,
                            )?;
                        }
                        lu_s.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut b_m),
                            mode,
                            exec,
                            &mut *sub_stack,
                        )?;
                    }
                    if let Some(lu_ss) = ss_lu
                        && nm > 0
                    {
                        spmv(
                            self.a_ms.as_view(),
                            mode,
                            VectorView::from_slice(&b_m),
                            VectorViewMut::from_slice(&mut tmp_s),
                            Accum::Replace,
                            T::ONE,
                        )?;
                        lu_ss.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut tmp_s),
                            mode,
                            exec,
                            &mut *sub_stack,
                        )?;
                        for (ys, &ts) in y_s.iter_mut().zip(tmp_s.iter()) {
                            let v = *ys - ts;
                            if !v.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                            *ys = v;
                        }
                    }
                }
            }

            for (loc, &orig) in self.plan.static_indices.iter().enumerate() {
                rhs[(orig, col)] = y_s[loc];
            }
            for (loc, &orig) in self.plan.mutable_indices.iter().enumerate() {
                rhs[(orig, col)] = b_m[loc];
            }
        }
        Ok(())
    }
}

/// Reusable two-stage static/mutable sparse LU workspace.
///
/// Factor the invariant static prefix once via [`Self::factor_static`] (or [`Self::factor_full`]),
/// then call [`Self::factor_mutable`] (or [`Self::factor`]) on each mutable iteration to update
/// and refactor only the reduced Schur complement `S = A_MM - ΔS` with **zero heap allocations**.
pub struct StagedLuWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    inner: StagedSparseLu<T, I>,
    a_ss_mat: CompressedMat<T, I>,
    schur_mat: Option<CompressedMat<T, I>>,
    schur_base: Vec<T>,
    mm_to_schur: Vec<usize>,
    numeric_opts: NumericLuOptions,
    static_valid: bool,
    mutable_valid: bool,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for StagedLuWorkspace<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedLuWorkspace")
            .field("nrows", &self.inner.plan.n)
            .field("static_dim", &self.inner.plan.n_static)
            .field("mutable_dim", &self.inner.plan.n_mutable)
            .field("static_valid", &self.static_valid)
            .field("mutable_valid", &self.mutable_valid)
            .finish()
    }
}

impl<T: KernelScalar, I: SparseIndex> StagedLuWorkspace<T, I> {
    /// Analyze a square CSC or CSR pattern partitioned by `mutable_mask` into a reusable staged
    /// workspace.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.numeric` is invalid,
    /// [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError::DimensionMismatch`] if
    /// `mutable_mask.len() != pattern.nrows()`, or [`SolveError`] if symbolic analysis fails.
    pub fn analyze(
        pattern: &CompressedPattern<I>,
        mutable_mask: &[bool],
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        options.numeric.validate()?;
        let plan = StagedLuPlan::analyze(pattern, mutable_mask, options.symbolic)?;
        Self::from_plan(plan, options.numeric)
    }

    /// Analyze a square CSC or CSR pattern with a static/mutable partition and optional static
    /// `pinned_pivots`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.numeric` or `pinned_pivots` is invalid,
    /// [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError::DimensionMismatch`] if
    /// `mutable_mask.len() != pattern.nrows()`, or [`SolveError`] if symbolic analysis fails.
    pub fn analyze_with_pinned(
        pattern: &CompressedPattern<I>,
        mutable_mask: &[bool],
        pinned_pivots: &[(usize, usize)],
        options: LuOptions,
    ) -> Result<Self, SolveError> {
        options.numeric.validate()?;
        let plan = StagedLuPlan::analyze_with_pinned(
            pattern,
            mutable_mask,
            pinned_pivots,
            options.symbolic,
        )?;
        Self::from_plan(plan, options.numeric)
    }

    /// Construct a fresh workspace from an existing [`StagedLuPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn from_plan(plan: StagedLuPlan<I>, options: NumericLuOptions) -> Result<Self, SolveError> {
        options.validate()?;
        let ss_ws = SparseLuWorkspace::from_symbolic(plan.ss_symbolic.clone(), options)?;
        let a_ss_mat = CompressedMat::zeros_with_pattern(plan.ss_symbolic.pattern().clone());
        let a_sm = CompressedMat::zeros_with_pattern(plan.sm_pattern.clone());
        let a_ms = CompressedMat::zeros_with_pattern(plan.ms_pattern.clone());
        Ok(Self {
            inner: StagedSparseLu {
                plan,
                ss_ws,
                a_sm,
                a_ms,
                schur_ws: None,
            },
            a_ss_mat,
            schur_mat: None,
            schur_base: Vec::new(),
            mm_to_schur: Vec::new(),
            numeric_opts: options,
            static_valid: false,
            mutable_valid: false,
        })
    }

    /// Immutable symbolic partition bound to this workspace.
    #[inline]
    pub fn plan(&self) -> &StagedLuPlan<I> {
        &self.inner.plan
    }

    /// Whether the Stage 1 static factor and cached Schur complement `-ΔS` are currently valid.
    #[inline]
    pub fn is_static_valid(&self) -> bool {
        self.static_valid
    }

    /// Mark the cached static prefix and Schur complement invalid so the next [`Self::factor`]
    /// rebuilds both Stage 1 and Stage 2.
    #[inline]
    pub fn invalidate_static(&mut self) {
        self.static_valid = false;
        self.mutable_valid = false;
    }

    /// Borrow the completed two-stage factor, if both Stage 1 and Stage 2 succeeded and remain valid.
    #[inline]
    pub fn current(&self) -> Option<&StagedSparseLu<T, I>> {
        (self.static_valid && self.mutable_valid).then_some(&self.inner)
    }

    /// Scratch requirement for [`Self::factor_mutable`] and [`StagedSparseLu::solve_in_place`]
    /// once Stage 1 ([`Self::factor_static`]) has run.
    pub fn mutable_factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let schur_req = self
            .inner
            .schur_ws
            .as_ref()
            .map_or(StackReq::EMPTY, |ws| ws.factor_scratch_req(exec));
        schur_req.or(self.inner.solve_scratch_req(exec))
    }

    /// Stage 1: Factor the invariant prefix `A_SS` and precompute the sparse Schur complement
    /// contribution `-ΔS = -A_MS * A_SS^{-1} * A_SM`.
    ///
    /// Call whenever static entries (`A_SS`, `A_SM`, or `A_MS`) change.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if execution is cancelled, `view` does not match the analyzed
    /// pattern, any static or coupling entry is non-finite, fixed scratch is insufficient, `A_SS`
    /// is singular or overflows during Schur complement assembly, or Schur pattern construction
    /// fails.
    pub fn factor_static<'c>(
        &mut self,
        view: CompressedView<'_, T, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<(), SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        view.check_pattern(self.inner.plan.pattern())?;
        self.static_valid = false;
        self.mutable_valid = false;

        let vals = view.values();
        let ns = self.inner.plan.n_static;
        let nm = self.inner.plan.n_mutable;

        // Gather `A_SS`, `A_SM`, and `A_MS` entries directly from `view`.
        for (dst, &src) in self
            .a_ss_mat
            .values_mut()
            .iter_mut()
            .zip(self.inner.plan.ss_src_indices.iter())
        {
            let v = vals[src];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            *dst = v;
        }
        for (dst, &src) in self
            .inner
            .a_sm
            .values_mut()
            .iter_mut()
            .zip(self.inner.plan.sm_src_indices.iter())
        {
            let v = vals[src];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            *dst = v;
        }
        for (dst, &src) in self
            .inner
            .a_ms
            .values_mut()
            .iter_mut()
            .zip(self.inner.plan.ms_src_indices.iter())
        {
            let v = vals[src];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            *dst = v;
        }

        // Factor `A_SS` when `ns > 0`.
        if ns > 0 {
            self.inner
                .ss_ws
                .factor(self.a_ss_mat.as_view(), (exec, scratch.reborrow()))?;
        }

        if nm == 0 {
            self.inner.schur_ws = None;
            self.schur_mat = None;
            self.schur_base.clear();
            self.mm_to_schur.clear();
            self.static_valid = true;
            return Ok(());
        }

        // Assemble sparse `-ΔS = -A_MS * A_SS^{-1} * A_SM` merged with `A_MM`'s sparsity pattern.
        let mut coo =
            Coo::<T, I>::with_capacity(nm, nm, self.inner.plan.mm_pattern.nnz().saturating_mul(2));
        // Reserve every structural slot of `A_MM` with value 0 so the merged pattern always
        // contains `A_MM` as a subset.
        for (r, c, _) in self.inner.plan.mm_pattern.iter_coords() {
            coo.try_push(r, c, T::ZERO)?;
        }

        if ns > 0 && !self.inner.plan.active_sm_cols.is_empty() {
            let lu_ss = self
                .inner
                .ss_ws
                .current()
                .ok_or(SolveError::InvalidFactorization)?;
            let mut w = vec![T::ZERO; ns];
            let mut v = vec![T::ZERO; nm];
            let mut solve_buf = MemBuffer::new(
                self.inner
                    .plan
                    .ss_symbolic
                    .solve_scratch_req::<T>(1, Executor::Seq),
            );

            for &col_m in self.inner.plan.active_sm_cols.iter() {
                exec.check_cancelled()?;
                w.fill(T::ZERO);
                let (rows_sm, vals_sm) = self.inner.a_sm.as_view().lane(col_m);
                for (&r_i, &val) in rows_sm.iter().zip(vals_sm.iter()) {
                    w[r_i.to_usize()] = val;
                }
                lu_ss.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut w),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    MemStack::new(&mut solve_buf),
                )?;
                spmv(
                    self.inner.a_ms.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&w),
                    VectorViewMut::from_slice(&mut v),
                    Accum::Replace,
                    T::ONE,
                )?;
                for (row_m, &val) in v.iter().enumerate() {
                    if !val.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    if val != T::ZERO {
                        coo.try_push(row_m, col_m, -val)?;
                    }
                }
            }
        }

        let (merged_mat, _) = coo.compile_csc()?;
        let merged_pat = merged_mat.pattern();

        // Build direct `mm_to_schur` offset map once for O(nnz(A_MM)) zero-alloc mutable updates.
        self.mm_to_schur.clear();
        self.mm_to_schur.reserve(self.inner.plan.mm_pattern.nnz());
        for (r, c, _) in self.inner.plan.mm_pattern.iter_coords() {
            let offset = merged_pat
                .find_offset(c, r)
                .ok_or(StructureError::PatternMismatch)?;
            self.mm_to_schur.push(offset);
        }

        // Cache `-ΔS` base values and reuse existing `schur_ws` if the Schur sparsity pattern
        // did not change across static updates!
        self.schur_base
            .clone_from_slice_or_resize(merged_mat.values());
        let reuse_ws = self
            .inner
            .schur_ws
            .as_ref()
            .is_some_and(|ws| ws.symbolic().pattern() == merged_pat);
        if !reuse_ws {
            let sym = SymbolicLu::with_options(merged_pat, self.inner.plan.symbolic_options)?;
            self.inner.schur_ws = Some(SparseLuWorkspace::from_symbolic(sym, self.numeric_opts)?);
        }
        self.schur_mat = Some(merged_mat);
        self.static_valid = true;
        Ok(())
    }

    /// Stage 2: Update only the mutable submatrix `A_MM` onto the cached static Schur complement
    /// `-ΔS` and refactor the reduced `|M| × |M|` system with **zero heap allocations** once warm.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if [`Self::factor_static`] has not succeeded
    /// (or was invalidated via [`Self::invalidate_static`]), [`SolveError::Cancelled`] if
    /// cancelled, [`SolveError`] if `view` does not match the analyzed pattern, any mutable entry
    /// is non-finite or overflows when added to `-ΔS`, fixed scratch is insufficient, or the
    /// reduced Schur complement is singular.
    pub fn factor_mutable<'a, 'c>(
        &'a mut self,
        view: CompressedView<'_, T, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a StagedSparseLu<T, I>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        exec.check_cancelled()?;
        if !self.static_valid {
            return Err(SolveError::InvalidFactorization);
        }
        view.check_pattern(self.inner.plan.pattern())?;
        self.factor_mutable_values(view.values(), exec, scratch)
    }

    /// Pattern-locked Stage 2 update accepting a flat value slice aligned with
    /// `self.plan().pattern()`, skipping redundant CSC pattern validation on warm Newton steps.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidFactorization`] if Stage 1 has not run,
    /// [`SolveError::Cancelled`] if cancelled, [`SolveError::Structure`] if
    /// `values.len() != self.plan().pattern().nnz()`, [`SolveError::NonFinite`] or
    /// [`SolveError::OutOfRange`] on invalid mutable entries, or [`SolveError`] if refactoring
    /// the reduced Schur complement fails.
    pub fn factor_mutable_slots<'a, 'c>(
        &'a mut self,
        values: &[T],
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a StagedSparseLu<T, I>, SolveError> {
        let ExecContext { exec, scratch } = ctx.into();
        exec.check_cancelled()?;
        if !self.static_valid {
            return Err(SolveError::InvalidFactorization);
        }
        if values.len() != self.inner.plan.pattern().nnz() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: self.inner.plan.pattern().nnz(),
                values_len: values.len(),
            }
            .into());
        }
        self.factor_mutable_values(values, exec, scratch)
    }

    fn factor_mutable_values<'a, 'c>(
        &'a mut self,
        vals: &[T],
        exec: Executor<'_>,
        scratch: Scratch<'c>,
    ) -> Result<&'a StagedSparseLu<T, I>, SolveError> {
        self.mutable_valid = false;

        if self.inner.plan.n_mutable == 0 {
            self.mutable_valid = true;
            return Ok(&self.inner);
        }

        let schur_mat = self
            .schur_mat
            .as_mut()
            .ok_or(SolveError::InvalidFactorization)?;
        let dst = schur_mat.values_mut();
        dst.copy_from_slice(&self.schur_base);
        for (&schur_off, &src) in self
            .mm_to_schur
            .iter()
            .zip(self.inner.plan.mm_src_indices.iter())
        {
            let v = vals[src];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            dst[schur_off] += v;
            if !dst[schur_off].is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }

        let schur_ws = self
            .inner
            .schur_ws
            .as_mut()
            .ok_or(SolveError::InvalidFactorization)?;
        schur_ws.factor(schur_mat.as_view(), (exec, scratch))?;
        self.mutable_valid = true;
        Ok(&self.inner)
    }

    /// Run both Stage 1 ([`Self::factor_static`]) and Stage 2 ([`Self::factor_mutable`]).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] under any failure condition of [`Self::factor_static`] or
    /// [`Self::factor_mutable`].
    pub fn factor_full<'a, 'c>(
        &'a mut self,
        view: CompressedView<'_, T, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a StagedSparseLu<T, I>, SolveError> {
        let mut ctx = ctx.into();
        self.factor_static(view, ctx.reborrow())?;
        self.factor_mutable(view, ctx)
    }

    /// Factor `view`, reusing the cached Stage 1 static factor & Schur complement when valid,
    /// or computing both Stage 1 and Stage 2 on the first call / after [`Self::invalidate_static`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] under any failure condition of [`Self::factor_static`] (when static
    /// factors are not yet valid) or [`Self::factor_mutable`].
    pub fn factor<'a, 'c>(
        &'a mut self,
        view: CompressedView<'_, T, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a StagedSparseLu<T, I>, SolveError> {
        let mut ctx = ctx.into();
        if !self.static_valid {
            self.factor_static(view, ctx.reborrow())?;
        }
        self.factor_mutable(view, ctx)
    }
}

impl<T: KernelScalar, I: SparseIndex> DirectWorkspace for StagedLuWorkspace<T, I> {
    type Scalar = T;
    type Input<'a> = CompressedView<'a, T, I>;
    type Factor = StagedSparseLu<T, I>;

    fn factor_with_context(
        &mut self,
        input: CompressedView<'_, T, I>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

trait VecCloneSlice<T> {
    fn clone_from_slice_or_resize(&mut self, src: &[T]);
}

impl<T: Copy> VecCloneSlice<T> for Vec<T> {
    #[inline]
    fn clone_from_slice_or_resize(&mut self, src: &[T]) {
        self.clear();
        self.extend_from_slice(src);
    }
}
