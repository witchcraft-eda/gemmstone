//! Symbolic analysis, supernodal metadata, and scratch sizing for sparse complex-symmetric
//! `LDLᵀ` factorization.

use std::sync::Arc;

use crate::compressed::{CompressedPattern, Major};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::lu::ordering::{amd_order_raw, nested_dissection_order_raw, rcm_order_raw};
use crate::order::{MultilevelNdOptions, multilevel_nested_dissection_order_raw};
use gemmstone_core::{
    Complex, Executor, KernelReal, LANE_ALIGN, MemStack, OpSide, Scratch, SolveError, StackReq,
    StructureError,
};
use gemmstone_kernels::{gemm_scratch_req, trsm_scratch_req};

#[cfg(doc)]
use super::SparseComplexSymmetricLdlt;
use super::etree::{
    amalgamate_supernodes, build_supernodal_symbolic, compute_permuted_etree_postorder, ereach_row,
    partitioned_amd_order,
};
use super::{ComplexSymmetricOptions, NONE, SUPERNODAL_SOLVE_RHS_BLK};

/// Minimum matrix dimension for automatic supernodal dispatch.
const MIN_SUPERNODAL_DIM: usize = 16;
/// Minimum average supernode width for automatic supernodal dispatch.
const MIN_SUPERNODAL_AVG_WIDTH: f64 = 2.5;

/// Static binary fork-join task node over contiguous post-ordered supernode ranges.
#[derive(Clone, Copy, Debug)]
pub(super) enum SnodeTask {
    Seq {
        s_start: usize,
        s_end: usize,
    },
    Fork {
        left: usize,
        right: usize,
        s_start: usize,
        s_mid: usize,
        s_sep: usize,
        s_end: usize,
    },
}

/// Precomputed static fork-join schedule for parallel supernodal factorization.
#[derive(Clone, Debug)]
pub(super) struct SnodeParallelPlan {
    pub(super) nodes: Vec<SnodeTask>,
}

impl SnodeParallelPlan {
    #[inline]
    pub(super) fn has_parallelism(&self) -> bool {
        matches!(self.nodes.first(), Some(SnodeTask::Fork { .. }))
    }
}

/// Pre-resolved source entry mapping `B[row, col] = B[col, row] = A[perm[row], perm[col]]`
/// (`row <= col`) directly to `mat.values()[src_offset]` without conjugation.
#[derive(Clone, Copy, Debug)]
pub(super) struct PermutedSymEntry<I: SparseIndex> {
    pub(super) row: I,
    pub(super) src_offset: usize,
    pub(super) mirror_offset: usize,
}

/// Pre-resolved lower-triangle input scatter entry mapping `mat.values()` directly into a
/// supernode's dense lower-triangle column-major panel buffer without conjugation.
#[derive(Clone, Copy, Debug)]
pub(super) struct LowerPanelEntry {
    pub(super) panel_offset: usize,
    pub(super) src_offset: usize,
    pub(super) mirror_offset: usize,
}

/// Precomputed descendant-to-ancestor update descriptor for left-looking supernodal factorization.
#[derive(Clone, Copy, Debug)]
pub(super) struct SupernodeUpdate {
    pub(super) src_snode: usize,
    pub(super) p_start: usize,
    pub(super) p_end: usize,
}

/// Precomputed supernodal symbolic representation storing only lower-triangle panels.
#[derive(Clone, Debug)]
pub(super) struct SupernodalSymbolic {
    pub(super) col_ptrs: Vec<usize>,
    pub(super) row_ptrs: Vec<usize>,
    pub(super) rows: Vec<usize>,
    pub(super) val_ptrs: Vec<usize>,
    pub(super) lower_ptrs: Vec<usize>,
    pub(super) lower_entries: Vec<LowerPanelEntry>,
    pub(super) upd_ptrs: Vec<usize>,
    pub(super) upd_entries: Vec<SupernodeUpdate>,
    pub(super) max_width: usize,
    pub(super) max_panel_rows: usize,
    pub(super) max_offdiag_rows: usize,
    pub(super) max_upd_cols: usize,
    pub(super) max_upd_elems: usize,
    pub(super) max_upd_a1_elems: usize,
    pub(super) snode_plan: SnodeParallelPlan,
}

impl SupernodalSymbolic {
    #[inline]
    pub(super) fn num_supernodes(&self) -> usize {
        self.col_ptrs.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn total_panel_len(&self) -> usize {
        self.val_ptrs.last().copied().unwrap_or(0)
    }
}

/// Persistent symbolic factorization for sparse complex-symmetric (`A = Aᵀ`) `LDLᵀ`.
///
/// Captures the fill-reducing symmetric permutation, elimination tree, exact strict-lower CSC
/// pattern of `L`, amalgamated supernode metadata, and pre-resolved input value gather maps so
/// repeated numeric factorizations and AC frequency-sweep refactorizations perform zero symbolic
/// rebuild.
#[derive(Clone, Debug)]
pub struct SymbolicComplexSymmetric<I: SparseIndex = usize> {
    pub(super) plan: Arc<()>,
    pub(super) mirrors: Arc<[(usize, usize)]>,
    pub(super) n: usize,
    pub(super) nnz: usize,
    pub(super) major: Major,
    pub(super) pattern: CompressedPattern<I>,
    pub(super) ordering: Ordering,
    pub(super) perm: Arc<[usize]>,
    pub(super) inv_perm: Arc<[usize]>,
    pub(super) etree: Arc<[usize]>,
    pub(super) b_col_ptrs: Arc<[usize]>,
    pub(super) b_entries: Arc<[PermutedSymEntry<I>]>,
    pub(super) l_col_ptrs: Arc<[usize]>,
    pub(super) l_row_indices: Arc<[I]>,
    pub(super) num_supernodes: usize,
    pub(super) max_supernode_width: usize,
    pub(super) avg_supernode_width: f64,
    pub(super) use_supernodal: bool,
    pub(super) supernodal: Option<Arc<SupernodalSymbolic>>,
}

impl<I: SparseIndex> SymbolicComplexSymmetric<I> {
    /// Analyze a square symmetric CSC or CSR pattern using [`ComplexSymmetricOptions::default()`].
    ///
    /// Accepts either a full symmetric pattern or a single-triangle (lower-only or upper-only)
    /// pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square, [`SolveError::NotHermitian`]
    /// if a mixed-triangle pattern is structurally asymmetric, or [`SolveError::Structure`]
    /// wrapping [`StructureError::IndexOverflow`] if factor index counts overflow `I`.
    pub fn new(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze(
            pattern,
            ComplexSymmetricOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
    }

    /// Scratch memory required for [`Self::analyze`].
    #[inline]
    pub fn analyze_scratch_req(_n: usize, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Analyze a square symmetric CSC or CSR pattern using `options`.
    ///
    /// Accepts both full symmetric patterns (storing both triangles) and single-triangle
    /// (lower-triangle-only or upper-triangle-only) patterns. Structurally asymmetric
    /// mixed-triangle patterns are rejected with [`SolveError::NotHermitian`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` is invalid, [`SolveError::NonSquare`] if `pattern` is not square,
    /// [`SolveError::NotHermitian`] if a mixed-triangle pattern is structurally asymmetric, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] on index overflow.
    pub fn analyze<'s>(
        pattern: &CompressedPattern<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        _scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }

        let major = pattern.major();
        let n = pattern.nrows();
        let ptrs = pattern.ptrs();
        let indices = pattern.indices();
        let nnz = indices.len();

        let ordering = match options.ordering {
            Ordering::Colamd | Ordering::Markowitz => Ordering::Amd,
            other => other,
        };

        if n == 0 {
            return Ok(Self {
                plan: Arc::new(()),
                mirrors: Vec::new().into(),
                n: 0,
                nnz: 0,
                major,
                pattern: pattern.clone(),
                ordering,
                perm: Vec::new().into(),
                inv_perm: Vec::new().into(),
                etree: Vec::new().into(),
                b_col_ptrs: vec![0].into(),
                b_entries: Vec::new().into(),
                l_col_ptrs: vec![0].into(),
                l_row_indices: Vec::new().into(),
                num_supernodes: 0,
                max_supernode_width: 0,
                avg_supernode_width: 0.0,
                use_supernodal: false,
                supernodal: None,
            });
        }

        // Identify structurally present vs omitted diagonals so missing-diagonal constraint rows
        // are ordered behind primal rows when using fill-reducing orderings.
        let mut is_primal = vec![false; n];
        let mut primal_count = 0usize;

        for (lane, slot) in is_primal.iter_mut().enumerate() {
            if lane.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            let target = I::try_from_usize(lane).ok_or(StructureError::IndexOverflow)?;

            if indices[start..end].binary_search(&target).is_ok() {
                *slot = true;
                primal_count += 1;
            }
        }

        let mut perm = match ordering {
            Ordering::Natural => (0..n).collect::<Vec<usize>>(),
            Ordering::Amd | Ordering::Colamd | Ordering::Markowitz => {
                if primal_count == n || primal_count == 0 {
                    amd_order_raw(n, ptrs, indices)
                } else {
                    partitioned_amd_order(n, ptrs, indices, &is_primal)
                }
            }
            Ordering::Rcm => {
                let raw = rcm_order_raw(n, ptrs, indices);

                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
            Ordering::NestedDissection => {
                let raw = nested_dissection_order_raw(n, ptrs, indices);

                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
            Ordering::MultilevelNd => {
                let raw = multilevel_nested_dissection_order_raw(
                    n,
                    ptrs,
                    indices,
                    MultilevelNdOptions::default(),
                    exec,
                );

                if primal_count == n || primal_count == 0 {
                    raw
                } else {
                    let mut p: Vec<usize> = raw.iter().copied().filter(|&v| is_primal[v]).collect();
                    p.extend(raw.into_iter().filter(|&v| !is_primal[v]));
                    p
                }
            }
        };

        // Post-order the elimination tree for AMD and Nested Dissection so every subtree of `L`
        // occupies contiguous columns, maximizing supernode amalgamation and cache locality.
        if matches!(
            ordering,
            Ordering::Amd | Ordering::NestedDissection | Ordering::MultilevelNd
        ) && (primal_count == n || primal_count == 0)
            && n > 2
        {
            let post = compute_permuted_etree_postorder(n, ptrs, indices, &perm);
            let old_perm = perm;
            perm = post.into_iter().map(|p| old_perm[p]).collect();
        }

        let mut inv_perm = vec![0usize; n];

        for (k, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = k;
        }

        // Build permuted symmetric upper-triangle gather structure `B[i, k] = A[perm[i], perm[k]]`
        // (`i <= k`) with no conjugation flags (complex-symmetric: `A[r, c] == A[c, r]`).
        let mut strict_upper_nnz = 0usize;
        let mut strict_lower_nnz = 0usize;
        let mut col_lists: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];

        for lane in 0..n {
            if lane.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();

            for (offset, &index) in indices[start..end].iter().enumerate() {
                let pos = start + offset;
                let minor = index.to_usize();
                let (orig_r, orig_c) = match major {
                    Major::Col => (minor, lane),
                    Major::Row => (lane, minor),
                };

                if orig_r < orig_c {
                    strict_upper_nnz += 1;
                } else if orig_r > orig_c {
                    strict_lower_nnz += 1;
                }

                let pi = inv_perm[orig_r];
                let pk = inv_perm[orig_c];

                if pi <= pk {
                    col_lists[pk].push((pi, pos));
                } else {
                    col_lists[pi].push((pk, pos));
                }
            }
        }

        if strict_upper_nnz > 0 && strict_lower_nnz > 0 && strict_upper_nnz != strict_lower_nnz {
            return Err(SolveError::NotHermitian);
        }

        let mut mirrors = Vec::new();
        let mut b_col_ptrs = Vec::with_capacity(n + 1);
        let mut b_entries: Vec<PermutedSymEntry<I>> = Vec::new();
        b_col_ptrs.push(0);

        for col_items in &mut col_lists {
            col_items.sort_unstable_by_key(|&(row, pos)| (row, pos));
            let mut last_entry: Option<(usize, usize, usize)> = None;

            for &(row, src_offset) in col_items.iter() {
                if let Some((prev_row, prev_offset, b_idx)) = last_entry
                    && row == prev_row
                {
                    mirrors.push((prev_offset, src_offset));
                    b_entries[b_idx].mirror_offset = src_offset;
                    continue;
                }

                let b_idx = b_entries.len();
                last_entry = Some((row, src_offset, b_idx));
                let row_i = I::try_from_usize(row).ok_or(StructureError::IndexOverflow)?;
                b_entries.push(PermutedSymEntry {
                    row: row_i,
                    src_offset,
                    mirror_offset: NONE,
                });
            }

            b_col_ptrs.push(b_entries.len());
        }

        let pattern_valid = strict_upper_nnz == 0
            || strict_lower_nnz == 0
            || (mirrors.len() == strict_upper_nnz && strict_upper_nnz == strict_lower_nnz);

        if !pattern_valid {
            return Err(SolveError::NotHermitian);
        }

        // Compute elimination tree `etree` and exact lower-triangle column counts of `L`.
        let mut etree = vec![NONE; n];
        let mut flag = vec![NONE; n];
        let mut l_col_counts = vec![0usize; n];

        for k in 0..n {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            flag[k] = k;

            for entry in &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]] {
                let mut i = entry.row.to_usize();

                while i < k && flag[i] != k {
                    if etree[i] == NONE {
                        etree[i] = k;
                    }

                    l_col_counts[i] += 1;
                    flag[i] = k;
                    i = etree[i];
                }
            }
        }

        let mut l_col_ptrs = Vec::with_capacity(n + 1);
        l_col_ptrs.push(0);
        let mut total_l_nnz = 0usize;

        for &cnt in &l_col_counts {
            total_l_nnz = total_l_nnz
                .checked_add(cnt)
                .ok_or(StructureError::IndexOverflow)?;
            l_col_ptrs.push(total_l_nnz);
        }

        // Populate strictly-ascending CSC row indices of strict-lower `L`.
        let mut l_row_indices = vec![I::zero(); total_l_nnz];
        let mut cursor = l_col_ptrs[..n].to_vec();
        let mut reach_tmp = vec![0usize; n];
        let mut s_stack = vec![0usize; n];
        flag.fill(NONE);

        for k in 0..n {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let k_idx = I::try_from_usize(k).ok_or(StructureError::IndexOverflow)?;
            let top = ereach_row(
                k,
                &b_entries[b_col_ptrs[k]..b_col_ptrs[k + 1]],
                &etree,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            for &j in &s_stack[top..n] {
                let dst = cursor[j];
                l_row_indices[dst] = k_idx;
                cursor[j] = dst + 1;
            }
        }

        debug_assert_eq!(cursor, l_col_ptrs[1..]);

        // Amalgamate supernodes over the elimination tree and build lower-panel metadata when
        // enabled and justified by front density.
        let (snode_col_ptrs, max_supernode_width) = amalgamate_supernodes(n, &etree, &l_col_ptrs);
        let num_supernodes = snode_col_ptrs.len().saturating_sub(1);
        let avg_supernode_width = if num_supernodes > 0 {
            (n as f64) / (num_supernodes as f64)
        } else {
            0.0
        };

        let use_supernodal = options.use_supernodal
            && n >= MIN_SUPERNODAL_DIM
            && avg_supernode_width >= MIN_SUPERNODAL_AVG_WIDTH;

        let supernodal = if use_supernodal {
            Some(Arc::new(build_supernodal_symbolic(
                n,
                &etree,
                &b_col_ptrs,
                &b_entries,
                &l_col_ptrs,
                &l_row_indices,
                snode_col_ptrs,
                max_supernode_width,
            )?))
        } else {
            None
        };

        Ok(Self {
            plan: Arc::new(()),
            mirrors: mirrors.into(),
            n,
            nnz,
            major,
            pattern: pattern.clone(),
            ordering,
            perm: perm.into(),
            inv_perm: inv_perm.into(),
            etree: etree.into(),
            b_col_ptrs: b_col_ptrs.into(),
            b_entries: b_entries.into(),
            l_col_ptrs: l_col_ptrs.into(),
            l_row_indices: l_row_indices.into(),
            num_supernodes,
            max_supernode_width,
            avg_supernode_width,
            use_supernodal,
            supernodal,
        })
    }

    /// Order `n` of the square matrix.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored structural nonzeros in the analyzed input pattern.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Number of strict lower-triangular nonzeros in the static factor `L` (excluding the unit
    /// diagonal).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.l_row_indices.len()
    }

    /// Number of amalgamated supernodes over the elimination tree (`0` when `dim() == 0`).
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.num_supernodes
    }

    /// Average number of columns per amalgamated supernode (`0.0` when `dim() == 0`).
    #[inline]
    pub fn avg_supernode_width(&self) -> f64 {
        self.avg_supernode_width
    }

    /// Width of the widest amalgamated supernode (`0` when `dim() == 0`).
    #[inline]
    pub fn max_supernode_width(&self) -> usize {
        self.max_supernode_width
    }

    /// Whether the symbolic analysis prepared dense BLAS-3 supernode panels.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.use_supernodal && self.supernodal.is_some()
    }

    /// Effective fill-reducing ordering used during analysis.
    #[inline]
    pub fn ordering(&self) -> Ordering {
        self.ordering
    }

    /// Underlying analyzed sparsity pattern.
    #[inline]
    pub fn pattern(&self) -> &CompressedPattern<I> {
        &self.pattern
    }

    /// Symmetric fill-reducing permutation (`perm()[k]` is the original vertex at step `k`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse symmetric permutation (`inv_perm()[orig]` is the eliminated step `k`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// Elimination tree parent array (`usize::MAX` denotes a root).
    #[inline]
    pub fn etree_raw(&self) -> &[usize] {
        &self.etree
    }

    /// CSC column pointers (`len == dim() + 1`) of strict lower-triangular `L`.
    #[inline]
    pub fn l_col_ptrs(&self) -> &[usize] {
        &self.l_col_ptrs
    }

    /// CSC row indices of strict lower-triangular `L`.
    #[inline]
    pub fn l_row_indices(&self) -> &[I] {
        &self.l_row_indices
    }

    /// Total dense lower-panel storage elements across all supernodes (`0` when simplicial).
    #[inline]
    pub fn supernode_panel_len(&self) -> usize {
        self.supernodal
            .as_deref()
            .map_or(0, SupernodalSymbolic::total_panel_len)
    }

    #[inline]
    pub(super) fn supernodal_data(&self) -> Option<&SupernodalSymbolic> {
        if self.use_supernodal {
            self.supernodal.as_deref()
        } else {
            None
        }
    }

    fn snode_kernel_scratch_req<R: KernelReal>(
        sn: &SupernodalSymbolic,
        exec: Executor<'_>,
    ) -> StackReq {
        let gemm_req =
            gemm_scratch_req::<Complex<R>>(sn.max_panel_rows, sn.max_width, sn.max_upd_cols, exec);
        let trsm_req =
            trsm_scratch_req::<Complex<R>>(OpSide::Right, sn.max_offdiag_rows, sn.max_width, exec);

        gemm_req.or(trsm_req)
    }

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::factor`] and
    /// [`SparseComplexSymmetricLdlt::refactor`].
    pub fn factor_scratch_req<R: KernelReal>(&self, exec: Executor<'_>) -> StackReq {
        if self.n == 0 {
            return StackReq::EMPTY;
        }

        let y_req = StackReq::new_aligned::<Complex<R>>(self.n, LANE_ALIGN);
        let scale_req = StackReq::new_aligned::<R>(self.n, LANE_ALIGN);
        let idx_req = StackReq::new::<usize>(self.n);
        let simp_req = y_req
            .and(scale_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req)
            .and(idx_req);

        let Some(sn) = self.supernodal_data() else {
            return simp_req;
        };

        let rel_map_req = StackReq::new::<usize>(sn.max_panel_rows);
        let upd_req = StackReq::new_aligned::<Complex<R>>(sn.max_upd_elems, LANE_ALIGN);
        let a1_scaled_req = StackReq::new_aligned::<Complex<R>>(sn.max_upd_a1_elems, LANE_ALIGN);

        let kernel_seq = Self::snode_kernel_scratch_req::<R>(sn, Executor::Seq);
        let per_lane = rel_map_req.and(upd_req).and(a1_scaled_req).and(kernel_seq);

        let body = if exec.lanes() > 1 {
            let kernel_par = Self::snode_kernel_scratch_req::<R>(sn, exec);
            let sep_req = rel_map_req.and(upd_req).and(a1_scaled_req).and(kernel_par);
            exec.fission_scratch_req(per_lane).or(sep_req)
        } else {
            per_lane
        };

        scale_req.and(body).or(simp_req)
    }

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::refactor`].
    #[inline]
    pub fn refactor_scratch_req<R: KernelReal>(&self, exec: Executor<'_>) -> StackReq {
        self.factor_scratch_req::<R>(exec)
    }

    pub(super) fn supernodal_solve_tile_scratch_req<R: KernelReal>(
        n: usize,
        sn: &SupernodalSymbolic,
        bcols: usize,
    ) -> StackReq {
        let work_req = StackReq::new_aligned::<Complex<R>>(n.saturating_mul(bcols), LANE_ALIGN);
        let tmp_req = StackReq::new_aligned::<Complex<R>>(
            sn.max_offdiag_rows.saturating_mul(bcols),
            LANE_ALIGN,
        );
        let trsm_req =
            trsm_scratch_req::<Complex<R>>(OpSide::Left, sn.max_width, bcols, Executor::Seq);
        let gemm_req = if bcols > 1 {
            gemm_scratch_req::<Complex<R>>(sn.max_offdiag_rows, sn.max_width, bcols, Executor::Seq)
                .or(gemm_scratch_req::<Complex<R>>(
                    sn.max_width,
                    sn.max_offdiag_rows,
                    bcols,
                    Executor::Seq,
                ))
        } else {
            StackReq::EMPTY
        };

        work_req.and(tmp_req).and(trsm_req.or(gemm_req))
    }

    /// Transient scratch memory required by [`SparseComplexSymmetricLdlt::solve_in_place`] and
    /// [`SparseComplexSymmetricLdlt::solve_vec_in_place`].
    pub fn solve_scratch_req<R: KernelReal>(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        if self.n == 0 || nrhs == 0 {
            return StackReq::EMPTY;
        }

        let lanes = if nrhs > 1 {
            exec.lanes().clamp(1, 8)
        } else {
            1
        };
        let blk = nrhs.min(16 * lanes);
        let simp_req = StackReq::new_aligned::<Complex<R>>(self.n.saturating_mul(blk), LANE_ALIGN);

        let Some(sn) = self.supernodal_data() else {
            return simp_req;
        };

        let bcols = nrhs.min(SUPERNODAL_SOLVE_RHS_BLK);
        let per_lane = Self::supernodal_solve_tile_scratch_req::<R>(self.n, sn, bcols);

        let snode_req = if exec.lanes() > 1 && nrhs > SUPERNODAL_SOLVE_RHS_BLK {
            exec.fission_scratch_req(per_lane)
        } else {
            per_lane
        };

        snode_req.or(simp_req)
    }
}
