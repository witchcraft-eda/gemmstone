//! Sparse-RHS triangular solves (`L x = b`, `U x = b`, and transposes/adjoints).
#![forbid(unsafe_code)]

use super::{
    NONE, SparseRhsResult, SparseRhsWorkspace, apply_conj, dfs_reach_tri_cached, dfs_reach_tri_csc,
};
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::equilibrate::checked_div_field;
use gemmstone_core::{Arithmetic, ConjTrans, Diag, KernelScalar, Side, SolveError, StructureError};

fn solve_sparse_rhs_triangular<'w, T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    rhs_indices: &[usize],
    rhs_values: &[T],
    work: &'w mut SparseRhsWorkspace<T>,
) -> Result<SparseRhsResult<'w, T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if rhs_indices.len() != rhs_values.len() {
        return Err(SolveError::DimensionMismatch {
            expected: (rhs_indices.len(), 1),
            actual: (rhs_values.len(), 1),
        });
    }

    let n = mat.nrows();
    work.ensure_dim(n, 0);
    work.out_indices.clear();
    work.out_values.clear();
    work.seeds.clear();

    if n == 0 || rhs_indices.is_empty() {
        return Ok(SparseRhsResult {
            indices: &work.out_indices,
            values: &work.out_values,
            visited_cols: 0,
        });
    }

    for (&idx, &val) in rhs_indices.iter().zip(rhs_values.iter()) {
        if idx >= n {
            // Clear any already-scattered entries before returning error.
            for &s in &work.seeds {
                work.x[s] = T::ZERO;
            }
            return Err(StructureError::IndexOutOfBounds {
                index: idx,
                bound: n,
            }
            .into());
        }

        if !val.is_finite() {
            for &s in &work.seeds {
                work.x[s] = T::ZERO;
            }
            return Err(SolveError::NonFinite);
        }

        if val != T::ZERO {
            if work.x[idx] == T::ZERO {
                work.seeds.push(idx);
            }
            work.x[idx] += val;
        }
    }

    if work.seeds.is_empty() {
        return Ok(SparseRhsResult {
            indices: &work.out_indices,
            values: &work.out_values,
            visited_cols: 0,
        });
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    let eff_mat = match trans {
        ConjTrans::NoTrans => mat,
        ConjTrans::Trans | ConjTrans::ConjTrans => mat.transpose(),
    };
    let eff_side = match (side, trans) {
        (Side::Lower, ConjTrans::NoTrans)
        | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Lower,
        (Side::Upper, ConjTrans::NoTrans)
        | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Upper,
    };

    let tag = work.next_mark_tag(n);

    if eff_mat.major() == Major::Col {
        let ptrs = eff_mat.ptrs();
        let indices = eff_mat.indices();
        let values = eff_mat.values();

        let top = dfs_reach_tri_csc(
            n,
            ptrs,
            indices,
            eff_side,
            &work.seeds,
            &mut work.mark,
            tag,
            &mut work.dfs_stack,
            &mut work.dfs_ptr,
            &mut work.reach,
        );

        let solve_res: Result<(), SolveError> = (|| {
            for pos in top..n {
                let j = work.reach[pos];
                let cs = ptrs[j].to_usize();
                let ce = ptrs[j + 1].to_usize();
                let col_idx = &indices[cs..ce];
                let col_val = &values[cs..ce];

                let xj = match diag {
                    Diag::Unit => {
                        let v = work.x[j];
                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        v
                    }
                    Diag::NonUnit => {
                        let diag_pos = col_idx.partition_point(|r| r.to_usize() < j);

                        if diag_pos >= col_idx.len() || col_idx[diag_pos].to_usize() != j {
                            return Err(SolveError::singular(j));
                        }

                        let d_raw = col_val[diag_pos];
                        if !d_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let d = apply_conj(d_raw, conj);
                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }

                        checked_div_field(work.x[j], d)?
                    }
                };

                work.x[j] = T::ZERO;

                if xj != T::ZERO {
                    work.out_indices.push(j);
                    work.out_values.push(xj);

                    let neg_xj = -xj;
                    let (start, end) = match eff_side {
                        Side::Lower => (
                            col_idx.partition_point(|r| r.to_usize() <= j),
                            col_idx.len(),
                        ),
                        Side::Upper => (0, col_idx.partition_point(|r| r.to_usize() < j)),
                    };

                    for (&r_i, &v_raw) in col_idx[start..end].iter().zip(&col_val[start..end]) {
                        if !v_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let i = r_i.to_usize();
                        let v = apply_conj(v_raw, conj);
                        work.x[i] = Arithmetic::mul_add(v, neg_xj, work.x[i]);
                    }
                }
            }

            Ok(())
        })();

        if let Err(err) = solve_res {
            for &j in &work.reach[top..n] {
                work.x[j] = T::ZERO;
            }
            return Err(err);
        }

        return Ok(SparseRhsResult {
            indices: &work.out_indices,
            values: &work.out_values,
            visited_cols: n - top,
        });
    }

    // `eff_mat` is row-major (e.g., CSC with Trans/ConjTrans or CSR with NoTrans):
    // build/reuse cached CSC transpose adjacency pointing into `eff_mat.values()`.
    work.ensure_tri_transpose(
        n,
        eff_mat.nnz(),
        eff_mat.pattern_hash(),
        eff_mat.ptrs(),
        eff_mat.indices(),
    );

    let values = eff_mat.values();
    let top = dfs_reach_tri_cached(
        n,
        &work.tri_trans_cache.ptrs,
        &work.tri_trans_cache.indices,
        eff_side,
        &work.seeds,
        &mut work.mark,
        tag,
        &mut work.dfs_stack,
        &mut work.dfs_ptr,
        &mut work.reach,
    );

    let solve_res: Result<(), SolveError> = (|| {
        for pos in top..n {
            let j = work.reach[pos];

            let xj = match diag {
                Diag::Unit => {
                    let v = work.x[j];
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    v
                }
                Diag::NonUnit => {
                    let diag_off = work.tri_trans_cache.diag_offsets[j];

                    if diag_off == NONE {
                        return Err(SolveError::singular(j));
                    }

                    let d_raw = values[diag_off];
                    if !d_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let d = apply_conj(d_raw, conj);
                    if d == T::ZERO {
                        return Err(SolveError::singular(j));
                    }

                    checked_div_field(work.x[j], d)?
                }
            };

            work.x[j] = T::ZERO;

            if xj != T::ZERO {
                work.out_indices.push(j);
                work.out_values.push(xj);

                let cs = work.tri_trans_cache.ptrs[j];
                let ce = work.tri_trans_cache.ptrs[j + 1];
                let col_idx = &work.tri_trans_cache.indices[cs..ce];
                let col_offs = &work.tri_trans_cache.val_offsets[cs..ce];

                let (start, end) = match eff_side {
                    Side::Lower => (col_idx.partition_point(|&r| r <= j), col_idx.len()),
                    Side::Upper => (0, col_idx.partition_point(|&r| r < j)),
                };

                let neg_xj = -xj;

                for (&i, &v_off) in col_idx[start..end].iter().zip(&col_offs[start..end]) {
                    let v_raw = values[v_off];

                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let v = apply_conj(v_raw, conj);
                    work.x[i] = Arithmetic::mul_add(v, neg_xj, work.x[i]);
                }
            }
        }

        Ok(())
    })();

    if let Err(err) = solve_res {
        for &j in &work.reach[top..n] {
            work.x[j] = T::ZERO;
        }
        return Err(err);
    }

    Ok(SparseRhsResult {
        indices: &work.out_indices,
        values: &work.out_values,
        visited_cols: n - top,
    })
}

/// Solve a sparse lower-triangular system `op(L) x = b` where `b` is sparse (`rhs_indices`,
/// `rhs_values`), traversing **only** `reach(b)` via non-recursive Gilbert–Peierls DFS
/// topological post-order with caller-owned `work` (**zero warm-loop heap allocations**).
///
/// Supports `NoTrans`, `Trans`, and `ConjTrans` across real (`f32`, `f64`) and complex
/// (`Complex32`, `Complex64`) scalars.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `l` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs_indices.len() != rhs_values.len()`, [`SolveError::Structure`] if any RHS index is
/// `>= l.nrows()`, [`SolveError::NonFinite`] if an RHS or accessed matrix entry is non-finite,
/// [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero, or
/// [`SolveError::OutOfRange`] on arithmetic overflow.
pub fn solve_sparse_rhs_lower<'w, T: KernelScalar, I: SparseIndex>(
    l: CompressedView<'_, T, I>,
    diag: Diag,
    trans: ConjTrans,
    rhs_indices: &[usize],
    rhs_values: &[T],
    work: &'w mut SparseRhsWorkspace<T>,
) -> Result<SparseRhsResult<'w, T>, SolveError> {
    solve_sparse_rhs_triangular(l, Side::Lower, diag, trans, rhs_indices, rhs_values, work)
}

/// Solve a sparse upper-triangular system `op(U) x = b` where `b` is sparse (`rhs_indices`,
/// `rhs_values`), traversing **only** `reach(b)` via non-recursive Gilbert–Peierls DFS
/// topological post-order with caller-owned `work` (**zero warm-loop heap allocations**).
///
/// Supports `NoTrans`, `Trans`, and `ConjTrans` across real (`f32`, `f64`) and complex
/// (`Complex32`, `Complex64`) scalars.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `u` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs_indices.len() != rhs_values.len()`, [`SolveError::Structure`] if any RHS index is
/// `>= u.nrows()`, [`SolveError::NonFinite`] if an RHS or accessed matrix entry is non-finite,
/// [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero, or
/// [`SolveError::OutOfRange`] on arithmetic overflow.
pub fn solve_sparse_rhs_upper<'w, T: KernelScalar, I: SparseIndex>(
    u: CompressedView<'_, T, I>,
    diag: Diag,
    trans: ConjTrans,
    rhs_indices: &[usize],
    rhs_values: &[T],
    work: &'w mut SparseRhsWorkspace<T>,
) -> Result<SparseRhsResult<'w, T>, SolveError> {
    solve_sparse_rhs_triangular(u, Side::Upper, diag, trans, rhs_indices, rhs_values, work)
}
