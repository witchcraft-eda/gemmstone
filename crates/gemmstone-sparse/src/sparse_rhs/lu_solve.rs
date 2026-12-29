//! Sparse-RHS full sparse LU solves (single-block and multi-block BTF, normal & adjoint).
#![forbid(unsafe_code)]

use super::{NONE, SparseRhsResult, SparseRhsWorkspace, apply_conj, dfs_reach, div_diag_cached};
use crate::index::SparseIndex;
use crate::lu::SparseLu;
use crate::lu::numeric::BlockNumeric;
use crate::lu::symbolic::BlockSymbolic;
use gemmstone_core::{Arithmetic, ConjTrans, KernelScalar, SolveError, StructureError};

#[inline]
fn heap_push_block(heap: &mut Vec<usize>, val: usize, max_heap: bool) {
    heap.push(val);
    let mut idx = heap.len() - 1;

    while idx > 0 {
        let parent = (idx - 1) >> 1;
        let better = if max_heap {
            heap[idx] > heap[parent]
        } else {
            heap[idx] < heap[parent]
        };

        if better {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn heap_pop_block(heap: &mut Vec<usize>, max_heap: bool) -> Option<usize> {
    if heap.is_empty() {
        return None;
    }

    let top = heap[0];
    let last = heap.pop().unwrap_or(top);

    if !heap.is_empty() {
        heap[0] = last;
        let len = heap.len();
        let mut idx = 0usize;

        loop {
            let left = 2 * idx + 1;

            if left >= len {
                break;
            }

            let right = left + 1;
            let mut best = left;

            if right < len {
                let right_better = if max_heap {
                    heap[right] > heap[left]
                } else {
                    heap[right] < heap[left]
                };

                if right_better {
                    best = right;
                }
            }

            let child_better = if max_heap {
                heap[best] > heap[idx]
            } else {
                heap[best] < heap[idx]
            };

            if child_better {
                heap.swap(idx, best);
                idx = best;
            } else {
                break;
            }
        }
    }

    Some(top)
}

/// Solve `op(A) x = b` directly against a factored [`SparseLu`] where `b` is sparse
/// (`rhs_indices`, `rhs_values`), traversing **only** the elimination-tree / factor DAG reachable
/// nodes `reach(b)` across single-block or multi-block BTF factors with caller-owned `work`
/// (**zero warm-loop heap allocations**).
///
/// Supports `NoTrans`, `Trans`, and `ConjTrans` (adjoint solves) across `f32`, `f64`,
/// `Complex32`, and `Complex64`.
///
/// # Errors
///
/// Returns [`SolveError::InvalidFactorization`] if `lu` is invalid,
/// [`SolveError::DimensionMismatch`] if `rhs_indices.len() != rhs_values.len()`,
/// [`SolveError::Structure`] if any RHS index is `>= lu.nrows()`, [`SolveError::NonFinite`] if
/// any RHS value is non-finite, or [`SolveError::OutOfRange`] on arithmetic overflow.
pub fn solve_sparse_rhs_lu<'w, T: KernelScalar, I: SparseIndex>(
    lu: &SparseLu<T, I>,
    trans: ConjTrans,
    rhs_indices: &[usize],
    rhs_values: &[T],
    work: &'w mut SparseRhsWorkspace<T>,
) -> Result<SparseRhsResult<'w, T>, SolveError> {
    let sym = lu.symbolic();
    let num = lu.numeric();
    num.check_factors(sym)?;

    if rhs_indices.len() != rhs_values.len() {
        return Err(SolveError::DimensionMismatch {
            expected: (rhs_indices.len(), 1),
            actual: (rhs_values.len(), 1),
        });
    }

    let n = sym.nrows();
    let num_blocks = sym.num_blocks();
    let need_trans = !matches!(trans, ConjTrans::NoTrans);

    work.ensure_dim(n, num_blocks);
    work.ensure_lu_cache(lu, need_trans);
    work.out_indices.clear();
    work.out_values.clear();
    work.seeds.clear();
    work.active_blocks.clear();

    if n == 0 || rhs_indices.is_empty() {
        return Ok(SparseRhsResult {
            indices: &work.out_indices,
            values: &work.out_values,
            visited_cols: 0,
        });
    }

    // Validate all RHS indices and finiteness up front before touching workspace accumulators.
    for (&idx, &val) in rhs_indices.iter().zip(rhs_values.iter()) {
        if idx >= n {
            return Err(StructureError::IndexOutOfBounds {
                index: idx,
                bound: n,
            }
            .into());
        }

        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    let col_perm = sym.col_perm();
    let inv_col_perm = sym.inv_col_perm();
    let sym_row_perm = sym.row_perm();

    let row_tag = work.next_row_tag(n);

    // Seed global BTF intrusive per-block lists.
    match trans {
        ConjTrans::NoTrans => {
            for (&orig_r, &val) in rhs_indices.iter().zip(rhs_values.iter()) {
                if val == T::ZERO {
                    continue;
                }

                let ord_r = work.lu_cache.inv_sym_row_perm[orig_r];

                if work.row_mark[ord_r] != row_tag {
                    work.row_mark[ord_r] = row_tag;
                    work.x_global[ord_r] = val;
                    let b = work.lu_cache.block_of[ord_r];

                    if work.block_head[b] == NONE {
                        heap_push_block(&mut work.active_blocks, b, true);
                    }

                    work.next_in_block[ord_r] = work.block_head[b];
                    work.block_head[b] = ord_r;
                } else {
                    work.x_global[ord_r] += val;
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            for (&orig_c, &val) in rhs_indices.iter().zip(rhs_values.iter()) {
                if val == T::ZERO {
                    continue;
                }

                let ord_c = inv_col_perm[orig_c].to_usize();

                if work.row_mark[ord_c] != row_tag {
                    work.row_mark[ord_c] = row_tag;
                    work.x_global[ord_c] = val;
                    let b = work.lu_cache.block_of[ord_c];

                    if work.block_head[b] == NONE {
                        heap_push_block(&mut work.active_blocks, b, false);
                    }

                    work.next_in_block[ord_c] = work.block_head[b];
                    work.block_head[b] = ord_c;
                } else {
                    work.x_global[ord_c] += val;
                }
            }
        }
    }

    let mut visited_cols = 0usize;

    match trans {
        ConjTrans::NoTrans => {
            while let Some(b) = heap_pop_block(&mut work.active_blocks, true) {
                let head = work.block_head[b];
                work.block_head[b] = NONE;

                match (&sym.blocks[b], &num.blocks[b]) {
                    (
                        BlockSymbolic::Singleton { offset, .. },
                        BlockNumeric::Singleton { diag, inv_diag },
                    ) => {
                        let k = *offset;
                        let rhs_k = work.x_global[k];
                        work.x_global[k] = T::ZERO;

                        if rhs_k == T::ZERO {
                            continue;
                        }

                        visited_cols += 1;
                        let xk = match div_diag_cached(rhs_k, *diag, *inv_diag) {
                            Ok(v) => v,
                            Err(e) => {
                                clear_active_global(work);
                                return Err(e);
                            }
                        };

                        if xk != T::ZERO {
                            work.out_indices.push(col_perm[k].to_usize());
                            work.out_values.push(xk);

                            let neg_xk = -xk;
                            let os = sym.off_ptrs[k];
                            let oe = sym.off_ptrs[k + 1];

                            for (&row_idx, &ov) in
                                sym.off_rows[os..oe].iter().zip(&num.off_values[os..oe])
                            {
                                let r = row_idx.to_usize();
                                let upd = Arithmetic::mul_add(ov, neg_xk, T::ZERO);

                                if work.row_mark[r] != row_tag {
                                    work.row_mark[r] = row_tag;
                                    work.x_global[r] = upd;
                                    let rb = work.lu_cache.block_of[r];

                                    if work.block_head[rb] == NONE {
                                        heap_push_block(&mut work.active_blocks, rb, true);
                                    }

                                    work.next_in_block[r] = work.block_head[rb];
                                    work.block_head[rb] = r;
                                } else {
                                    work.x_global[r] += upd;
                                }
                            }
                        }
                    }
                    (BlockSymbolic::Block { offset, size, .. }, BlockNumeric::Factor(bf)) => {
                        let offset = *offset;
                        let bs = *size;
                        work.seeds.clear();

                        let mut cur = head;
                        while cur != NONE {
                            let next = work.next_in_block[cur];
                            let val = work.x_global[cur];
                            work.x_global[cur] = T::ZERO;

                            if val != T::ZERO {
                                let local_r = cur - offset;
                                let piv_r = if bf.inv_row_perm.len() == bs {
                                    bf.inv_row_perm[local_r]
                                } else {
                                    bf.row_perm.iter().position(|&r| r == local_r).unwrap_or(0)
                                };
                                work.x[piv_r] = val;
                                work.seeds.push(piv_r);
                            }

                            cur = next;
                        }

                        if work.seeds.is_empty() {
                            continue;
                        }

                        // Step 1: DFS reach on L (unit lower CSC) and forward solve.
                        let tag_l = work.next_mark_tag(bs);
                        let top_l = dfs_reach(
                            bs,
                            &bf.l_ptrs,
                            &bf.l_indices,
                            &work.seeds,
                            &mut work.mark,
                            tag_l,
                            &mut work.dfs_stack,
                            &mut work.dfs_ptr,
                            &mut work.reach,
                        );

                        work.reach_l.clear();
                        work.reach_l.extend_from_slice(&work.reach[top_l..bs]);

                        for &j in &work.reach_l {
                            let yj = work.x[j];

                            if yj == T::ZERO {
                                continue;
                            }

                            let neg_yj = -yj;
                            let ls = bf.l_ptrs[j];
                            let le = bf.l_ptrs[j + 1];

                            for (&idx, &lv) in bf.l_indices[ls..le].iter().zip(&bf.l_values[ls..le])
                            {
                                let i = idx.to_usize();
                                work.x[i] = Arithmetic::mul_add(lv, neg_yj, work.x[i]);
                            }
                        }

                        // Step 2: DFS reach on U (upper CSC) seeded from `reach_l`, and backward solve.
                        let tag_u = work.next_mark_tag(bs);
                        let top_u = dfs_reach(
                            bs,
                            &bf.u_ptrs,
                            &bf.u_indices,
                            &work.reach_l,
                            &mut work.mark,
                            tag_u,
                            &mut work.dfs_stack,
                            &mut work.dfs_ptr,
                            &mut work.reach,
                        );

                        visited_cols += bs - top_u;

                        for pos in top_u..bs {
                            let j = work.reach[pos];
                            let zj =
                                match div_diag_cached(work.x[j], bf.u_diag[j], bf.u_inv_diag[j]) {
                                    Ok(v) => v,
                                    Err(e) => {
                                        for &r in &work.reach[top_u..bs] {
                                            work.x[r] = T::ZERO;
                                        }
                                        clear_active_global(work);
                                        return Err(e);
                                    }
                                };

                            work.x[j] = T::ZERO;

                            if zj != T::ZERO {
                                let ord_c = offset + j;
                                work.out_indices.push(col_perm[ord_c].to_usize());
                                work.out_values.push(zj);

                                let neg_zj = -zj;
                                let us = bf.u_ptrs[j];
                                let ue = bf.u_ptrs[j + 1];

                                for (&idx, &uv) in
                                    bf.u_indices[us..ue].iter().zip(&bf.u_values[us..ue])
                                {
                                    let i = idx.to_usize();
                                    work.x[i] = Arithmetic::mul_add(uv, neg_zj, work.x[i]);
                                }

                                // Scatter into strictly earlier BTF blocks via `off`.
                                let os = sym.off_ptrs[ord_c];
                                let oe = sym.off_ptrs[ord_c + 1];

                                for (&row_idx, &ov) in
                                    sym.off_rows[os..oe].iter().zip(&num.off_values[os..oe])
                                {
                                    let r = row_idx.to_usize();
                                    let upd = Arithmetic::mul_add(ov, neg_zj, T::ZERO);

                                    if work.row_mark[r] != row_tag {
                                        work.row_mark[r] = row_tag;
                                        work.x_global[r] = upd;
                                        let rb = work.lu_cache.block_of[r];

                                        if work.block_head[rb] == NONE {
                                            heap_push_block(&mut work.active_blocks, rb, true);
                                        }

                                        work.next_in_block[r] = work.block_head[rb];
                                        work.block_head[rb] = r;
                                    } else {
                                        work.x_global[r] += upd;
                                    }
                                }
                            }
                        }
                    }
                    _ => return Err(SolveError::InvalidFactorization),
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            while let Some(b) = heap_pop_block(&mut work.active_blocks, false) {
                let head = work.block_head[b];
                work.block_head[b] = NONE;

                match (&sym.blocks[b], &num.blocks[b]) {
                    (
                        BlockSymbolic::Singleton { offset, .. },
                        BlockNumeric::Singleton { diag, inv_diag },
                    ) => {
                        let k = *offset;
                        let rhs_k = work.x_global[k];
                        work.x_global[k] = T::ZERO;

                        if rhs_k == T::ZERO {
                            continue;
                        }

                        visited_cols += 1;
                        let d_op = apply_conj(*diag, conj);
                        let inv_op = apply_conj(*inv_diag, conj);
                        let xk = match div_diag_cached(rhs_k, d_op, inv_op) {
                            Ok(v) => v,
                            Err(e) => {
                                clear_active_global(work);
                                return Err(e);
                            }
                        };

                        if xk != T::ZERO {
                            work.out_indices.push(sym_row_perm[k]);
                            work.out_values.push(xk);

                            let neg_xk = -xk;
                            let os = work.lu_cache.off_t_ptrs[k];
                            let oe = work.lu_cache.off_t_ptrs[k + 1];

                            for pos in os..oe {
                                let dst_k = work.lu_cache.off_t_cols[pos];
                                let ov = apply_conj(
                                    num.off_values[work.lu_cache.off_t_val_offsets[pos]],
                                    conj,
                                );
                                let upd = Arithmetic::mul_add(ov, neg_xk, T::ZERO);

                                if work.row_mark[dst_k] != row_tag {
                                    work.row_mark[dst_k] = row_tag;
                                    work.x_global[dst_k] = upd;
                                    let rb = work.lu_cache.block_of[dst_k];

                                    if work.block_head[rb] == NONE {
                                        heap_push_block(&mut work.active_blocks, rb, false);
                                    }

                                    work.next_in_block[dst_k] = work.block_head[rb];
                                    work.block_head[rb] = dst_k;
                                } else {
                                    work.x_global[dst_k] += upd;
                                }
                            }
                        }
                    }
                    (BlockSymbolic::Block { offset, size, .. }, BlockNumeric::Factor(bf)) => {
                        let offset = *offset;
                        let bs = *size;
                        work.seeds.clear();

                        let mut cur = head;
                        while cur != NONE {
                            let next = work.next_in_block[cur];
                            let val = work.x_global[cur];
                            work.x_global[cur] = T::ZERO;

                            if val != T::ZERO {
                                let local_c = cur - offset;
                                work.x[local_c] = val;
                                work.seeds.push(local_c);
                            }

                            cur = next;
                        }

                        if work.seeds.is_empty() {
                            continue;
                        }

                        // Step 1: DFS reach on `U^T` (lower triangular) and forward solve `op(U) y = rhs`.
                        let tag_u = work.next_mark_tag(bs);
                        let top_u = {
                            let Some(bt) = work.lu_cache.blocks[b].as_ref() else {
                                return Err(SolveError::InvalidFactorization);
                            };
                            dfs_reach(
                                bs,
                                &bt.u_t_ptrs,
                                &bt.u_t_cols,
                                &work.seeds,
                                &mut work.mark,
                                tag_u,
                                &mut work.dfs_stack,
                                &mut work.dfs_ptr,
                                &mut work.reach,
                            )
                        };

                        work.reach_l.clear();
                        work.reach_l.extend_from_slice(&work.reach[top_u..bs]);

                        for &j in &work.reach_l {
                            let d_op = apply_conj(bf.u_diag[j], conj);
                            let inv_op = apply_conj(bf.u_inv_diag[j], conj);
                            let yj = match div_diag_cached(work.x[j], d_op, inv_op) {
                                Ok(v) => v,
                                Err(e) => {
                                    for &r in &work.reach_l {
                                        work.x[r] = T::ZERO;
                                    }
                                    clear_active_global(work);
                                    return Err(e);
                                }
                            };
                            work.x[j] = yj;

                            if yj == T::ZERO {
                                continue;
                            }

                            let neg_yj = -yj;
                            let Some(bt) = work.lu_cache.blocks[b].as_ref() else {
                                return Err(SolveError::InvalidFactorization);
                            };
                            let us = bt.u_t_ptrs[j];
                            let ue = bt.u_t_ptrs[j + 1];

                            for (&k_col, &v_off) in
                                bt.u_t_cols[us..ue].iter().zip(&bt.u_t_val_offsets[us..ue])
                            {
                                let uv = apply_conj(bf.u_values[v_off], conj);
                                work.x[k_col] = Arithmetic::mul_add(uv, neg_yj, work.x[k_col]);
                            }
                        }

                        // Step 2: DFS reach on `L^T` (unit upper triangular) seeded from `reach_l`,
                        // and backward solve `op(L) w = y`.
                        let tag_l = work.next_mark_tag(bs);
                        let top_l = {
                            let Some(bt) = work.lu_cache.blocks[b].as_ref() else {
                                return Err(SolveError::InvalidFactorization);
                            };
                            dfs_reach(
                                bs,
                                &bt.l_t_ptrs,
                                &bt.l_t_cols,
                                &work.reach_l,
                                &mut work.mark,
                                tag_l,
                                &mut work.dfs_stack,
                                &mut work.dfs_ptr,
                                &mut work.reach,
                            )
                        };

                        visited_cols += bs - top_l;

                        for pos in top_l..bs {
                            let j = work.reach[pos];
                            let wj = work.x[j];
                            work.x[j] = T::ZERO;

                            if !wj.is_finite() {
                                for &r in &work.reach[top_l..bs] {
                                    work.x[r] = T::ZERO;
                                }
                                clear_active_global(work);
                                return Err(SolveError::OutOfRange);
                            }

                            if wj != T::ZERO {
                                let neg_wj = -wj;
                                {
                                    let Some(bt) = work.lu_cache.blocks[b].as_ref() else {
                                        return Err(SolveError::InvalidFactorization);
                                    };
                                    let ls = bt.l_t_ptrs[j];
                                    let le = bt.l_t_ptrs[j + 1];

                                    for (&k_col, &v_off) in
                                        bt.l_t_cols[ls..le].iter().zip(&bt.l_t_val_offsets[ls..le])
                                    {
                                        let lv = apply_conj(bf.l_values[v_off], conj);
                                        work.x[k_col] =
                                            Arithmetic::mul_add(lv, neg_wj, work.x[k_col]);
                                    }
                                }

                                let ord_r = offset + bf.row_perm[j];
                                work.out_indices.push(sym_row_perm[ord_r]);
                                work.out_values.push(wj);

                                // Scatter into strictly later BTF blocks via `off^T`.
                                let os = work.lu_cache.off_t_ptrs[ord_r];
                                let oe = work.lu_cache.off_t_ptrs[ord_r + 1];

                                for off_pos in os..oe {
                                    let dst_k = work.lu_cache.off_t_cols[off_pos];
                                    let ov = apply_conj(
                                        num.off_values[work.lu_cache.off_t_val_offsets[off_pos]],
                                        conj,
                                    );
                                    let upd = Arithmetic::mul_add(ov, neg_wj, T::ZERO);

                                    if work.row_mark[dst_k] != row_tag {
                                        work.row_mark[dst_k] = row_tag;
                                        work.x_global[dst_k] = upd;
                                        let rb = work.lu_cache.block_of[dst_k];

                                        if work.block_head[rb] == NONE {
                                            heap_push_block(&mut work.active_blocks, rb, false);
                                        }

                                        work.next_in_block[dst_k] = work.block_head[rb];
                                        work.block_head[rb] = dst_k;
                                    } else {
                                        work.x_global[dst_k] += upd;
                                    }
                                }
                            }
                        }
                    }
                    _ => return Err(SolveError::InvalidFactorization),
                }
            }
        }
    }

    Ok(SparseRhsResult {
        indices: &work.out_indices,
        values: &work.out_values,
        visited_cols,
    })
}

fn clear_active_global<T: KernelScalar>(work: &mut SparseRhsWorkspace<T>) {
    for &b in &work.active_blocks {
        let mut cur = work.block_head[b];
        work.block_head[b] = NONE;

        while cur != NONE {
            let next = work.next_in_block[cur];
            work.x_global[cur] = T::ZERO;
            cur = next;
        }
    }

    work.active_blocks.clear();
}
