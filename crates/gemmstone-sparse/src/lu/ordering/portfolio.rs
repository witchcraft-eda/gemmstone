//! Parallel circuit ordering portfolio racing `(AMD, AMF, Incomplete-ND + CAMD)` on `cauldrun`
//! threads and selecting the exact minimum-predicted-fill ordering with deterministic
//! tie-breaking (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

use super::amd_order_raw;
use super::camd::{amf_order_raw, incomplete_nd_camd_order_raw};
use crate::{CompressedPattern, SolveError, SparseIndex};
use gemmstone_core::{Executor, MemStack};

const NONE: usize = usize::MAX;

/// Default recursion depth used by the `Incomplete-ND + CAMD` candidate in the portfolio.
const DEFAULT_INCOMPLETE_ND_DEPTH: usize = 3;

/// Ordering candidate evaluated by [`select_best_circuit_ordering`] and
/// [`select_best_circuit_ordering_with_executor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CircuitOrderingKind {
    /// Approximate Minimum Degree (`AMD`) on `A + A^T`.
    Amd = 0,
    /// Approximate Minimum Fill (`AMF`) on `A + A^T`.
    Amf = 1,
    /// Incomplete Multilevel Nested Dissection followed by global Group-Constrained AMD (`CAMD`).
    IncompleteNdCamd = 2,
}

/// Winner and per-candidate fill telemetry returned by [`select_best_circuit_ordering`] and
/// [`select_best_circuit_ordering_with_executor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitOrderingResult {
    /// Winning ordering strategy minimizing `(predicted_nnz_l, predicted_flops, kind)`.
    pub kind: CircuitOrderingKind,
    /// Winning fill-reducing permutation (`perm[k]` = original index eliminated at step `k`).
    pub perm: Vec<usize>,
    /// Exact symbolic lower-triangle nonzero count (including diagonal) of `P (A + A^T) P^T`.
    pub predicted_nnz_l: usize,
    /// Exact symmetric fill-flop metric `sum_j (col_count[j])^2` for `perm`.
    pub predicted_flops: u64,
    /// Predicted lower-triangle nonzero count for every candidate in canonical order
    /// `[Amd, Amf, IncompleteNdCamd]`.
    pub candidates: [(CircuitOrderingKind, usize); 3],
}

/// Race `(AMD, AMF, Incomplete-ND + CAMD)` and return the minimum-predicted-fill circuit
/// ordering with deterministic tie-breaking (`Amd < Amf < IncompleteNdCamd`).
///
/// Uses [`Executor::Seq`]. To race all three candidates in parallel across `cauldrun` worker
/// threads, pass a thread-pool executor to [`select_best_circuit_ordering_with_executor`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn select_best_circuit_ordering<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<CircuitOrderingResult, SolveError> {
    select_best_circuit_ordering_with_executor(pattern, Executor::Seq)
}

/// Race `(AMD, AMF, Incomplete-ND + CAMD)` in parallel on `exec` (`cauldrun` threads) and
/// return the minimum-predicted-fill circuit ordering with bit-identical deterministic
/// tie-breaking across any thread count.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, or [`SolveError::NonSquare`]
/// if `pattern` is not square.
pub fn select_best_circuit_ordering_with_executor<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    exec: Executor<'_>,
) -> Result<CircuitOrderingResult, SolveError> {
    exec.check_cancelled()?;

    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();
    let ptrs = pattern.ptrs();
    let indices = pattern.indices();

    if n <= 2 {
        let perm: Vec<usize> = (0..n).collect();
        let (nnz_l, flops) = predict_symmetric_fill(n, ptrs, indices, &perm);

        return Ok(CircuitOrderingResult {
            kind: CircuitOrderingKind::Amd,
            perm,
            predicted_nnz_l: nnz_l,
            predicted_flops: flops,
            candidates: [
                (CircuitOrderingKind::Amd, nnz_l),
                (CircuitOrderingKind::Amf, nnz_l),
                (CircuitOrderingKind::IncompleteNdCamd, nnz_l),
            ],
        });
    }

    // Race all three candidates concurrently across `cauldrun` threads via nested `Executor::join`.
    let mut empty = [];
    let (cand_amd, (cand_amf, cand_nd_camd)) = exec.join(
        MemStack::new(&mut empty),
        |_, _| {
            let p = amd_order_raw(n, ptrs, indices);
            let (nnz_l, flops) = predict_symmetric_fill(n, ptrs, indices, &p);
            (p, nnz_l, flops)
        },
        |re, _| {
            let mut empty_r = [];
            re.join(
                MemStack::new(&mut empty_r),
                |_, _| {
                    let p = amf_order_raw(n, ptrs, indices);
                    let (nnz_l, flops) = predict_symmetric_fill(n, ptrs, indices, &p);
                    (p, nnz_l, flops)
                },
                |_, _| {
                    let p =
                        incomplete_nd_camd_order_raw(n, ptrs, indices, DEFAULT_INCOMPLETE_ND_DEPTH);
                    let (nnz_l, flops) = predict_symmetric_fill(n, ptrs, indices, &p);
                    (p, nnz_l, flops)
                },
            )
        },
    );

    exec.check_cancelled()?;

    let candidates = [
        (CircuitOrderingKind::Amd, cand_amd.1),
        (CircuitOrderingKind::Amf, cand_amf.1),
        (CircuitOrderingKind::IncompleteNdCamd, cand_nd_camd.1),
    ];

    let all = [
        (CircuitOrderingKind::Amd, cand_amd),
        (CircuitOrderingKind::Amf, cand_amf),
        (CircuitOrderingKind::IncompleteNdCamd, cand_nd_camd),
    ];

    let mut best_idx = 0usize;
    let mut best_key = (all[0].1.1, all[0].1.2, all[0].0 as usize);

    for (idx, &(kind, (_, nnz_l, flops))) in all.iter().enumerate().skip(1) {
        let key = (nnz_l, flops, kind as usize);

        if key < best_key {
            best_key = key;
            best_idx = idx;
        }
    }

    let (kind, (perm, predicted_nnz_l, predicted_flops)) = match best_idx {
        0 => all.into_iter().next(),
        1 => all.into_iter().nth(1),
        _ => all.into_iter().nth(2),
    }
    .ok_or(SolveError::InvalidFactorization)?;

    Ok(CircuitOrderingResult {
        kind,
        perm,
        predicted_nnz_l,
        predicted_flops,
        candidates,
    })
}

/// Compute the exact symbolic lower-triangle Cholesky fill count (including diagonal) and
/// flop metric `sum_j (col_count[j])^2` of `P (A + A^T) P^T` in `O(nnz * alpha(n))` time
/// using Liu's elimination tree and the Gilbert–Ng–Peyton column-count algorithm.
pub(crate) fn predict_symmetric_fill<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    perm: &[usize],
) -> (usize, u64) {
    if n == 0 {
        return (0, 0);
    }

    let mut inv_perm = vec![0usize; n];

    for (k, &orig) in perm.iter().enumerate() {
        inv_perm[orig] = k;
    }

    // 1. Build upper-triangle CSR/CSC of `B = P (A + A^T) P^T` (rows `i < j` per column `j`).
    let mut upper_counts = vec![0usize; n];

    for orig_c in 0..n {
        let c = inv_perm[orig_c];
        let s = ptrs[orig_c].to_usize();
        let e = ptrs[orig_c + 1].to_usize();

        for &orig_r_i in &indices[s..e] {
            let orig_r = orig_r_i.to_usize();

            if orig_r >= n {
                continue;
            }

            let r = inv_perm[orig_r];

            if r < c {
                upper_counts[c] += 1;
            } else if r > c {
                upper_counts[r] += 1;
            }
        }
    }

    let mut upper_ptrs = vec![0usize; n + 1];

    for j in 0..n {
        upper_ptrs[j + 1] = upper_ptrs[j] + upper_counts[j];
    }

    let mut cursor = upper_ptrs[..n].to_vec();
    let mut upper_rows = vec![0usize; upper_ptrs[n]];

    for orig_c in 0..n {
        let c = inv_perm[orig_c];
        let s = ptrs[orig_c].to_usize();
        let e = ptrs[orig_c + 1].to_usize();

        for &orig_r_i in &indices[s..e] {
            let orig_r = orig_r_i.to_usize();

            if orig_r >= n {
                continue;
            }

            let r = inv_perm[orig_r];

            if r < c {
                upper_rows[cursor[c]] = r;
                cursor[c] += 1;
            } else if r > c {
                upper_rows[cursor[r]] = c;
                cursor[r] += 1;
            }
        }
    }

    // Deduplicate each column's upper rows.
    let mut col_end = vec![0usize; n];

    for j in 0..n {
        let s = upper_ptrs[j];
        let e = upper_ptrs[j + 1];

        if e <= s {
            col_end[j] = s;
            continue;
        }

        let slice = &mut upper_rows[s..e];
        slice.sort_unstable();
        let mut w = 1usize;

        for r in 1..slice.len() {
            if slice[r] != slice[w - 1] {
                slice[w] = slice[r];
                w += 1;
            }
        }

        col_end[j] = s + w;
    }

    // 2. Build elimination tree `parent[0..n]` via Liu's path-compressed algorithm.
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];

    for j in 0..n {
        for &i in &upper_rows[upper_ptrs[j]..col_end[j]] {
            let mut r = i;

            while r != NONE && r < j {
                let next = ancestor[r];
                ancestor[r] = j;

                if next == NONE {
                    parent[r] = j;
                    break;
                }

                r = next;
            }
        }
    }

    // 3. Build strict-lower adjacency of `B` (`row > col`) and compute exact column counts
    //    via the Gilbert–Ng–Peyton skeleton-graph algorithm (`O(nnz * alpha(n))`).
    let mut lower_counts = vec![0usize; n];

    for j in 0..n {
        for &i in &upper_rows[upper_ptrs[j]..col_end[j]] {
            lower_counts[i] += 1;
        }
    }

    let mut lower_ptrs = vec![0usize; n + 1];

    for i in 0..n {
        lower_ptrs[i + 1] = lower_ptrs[i] + lower_counts[i];
    }

    let mut lower_cursor = lower_ptrs[..n].to_vec();
    let mut lower_rows = vec![0usize; lower_ptrs[n]];

    for j in 0..n {
        for &i in &upper_rows[upper_ptrs[j]..col_end[j]] {
            lower_rows[lower_cursor[i]] = j;
            lower_cursor[i] += 1;
        }
    }

    let strict_lower_counts = crate::cholesky::symbolic::compute_l_col_counts_gnp(
        n,
        &parent,
        false,
        &lower_ptrs,
        &lower_rows,
    );

    let mut total_nnz = 0usize;
    let mut total_flops = 0u64;

    for &strict_cnt in &strict_lower_counts {
        let cnt = strict_cnt.saturating_add(1);
        total_nnz = total_nnz.saturating_add(cnt);
        let cf = cnt as u64;
        total_flops = total_flops.saturating_add(cf.saturating_mul(cf));
    }

    (total_nnz, total_flops)
}
