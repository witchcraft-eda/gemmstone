//! Partitioned AMD ordering for primal/dual saddle-point sparsity patterns.

use super::NONE;
use crate::index::SparseIndex;
use crate::lu::ordering::amd_order_raw;

/// Partitioned AMD ordering placing nonzero-diagonal primal variables first (via `amd_order_raw`)
/// and zero-diagonal saddle-point / KKT constraint variables second in topological fill-in
/// dependency tiers so multi-tier coupled constraints receive Schur fill-in before elimination.
pub(super) fn partitioned_amd_order<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    is_primal: &[bool],
) -> Vec<usize> {
    // Build symmetrized, duplicate-free, self-loop-free adjacency lists of `A + A^T`.
    let mut deg = vec![0usize; n];
    for u in 0..n {
        for &v_i in &indices[ptrs[u].to_usize()..ptrs[u + 1].to_usize()] {
            let v = v_i.to_usize();
            if v != u {
                deg[u] += 1;
                deg[v] += 1;
            }
        }
    }
    let mut sym_ptrs = vec![0usize; n + 1];
    for u in 0..n {
        sym_ptrs[u + 1] = sym_ptrs[u] + deg[u];
    }
    let mut sym_adj = vec![0usize; sym_ptrs[n]];
    let mut cur = sym_ptrs[..n].to_vec();
    for u in 0..n {
        for &v_i in &indices[ptrs[u].to_usize()..ptrs[u + 1].to_usize()] {
            let v = v_i.to_usize();
            if v != u {
                sym_adj[cur[u]] = v;
                cur[u] += 1;
                sym_adj[cur[v]] = u;
                cur[v] += 1;
            }
        }
    }
    let mut adj_end = vec![0usize; n];
    for u in 0..n {
        let s = sym_ptrs[u];
        let e = sym_ptrs[u + 1];
        sym_adj[s..e].sort_unstable();
        let mut write = s;
        let mut prev = NONE;
        for idx in s..e {
            let v = sym_adj[idx];
            if v != prev {
                sym_adj[write] = v;
                write += 1;
                prev = v;
            }
        }
        adj_end[u] = write;
    }

    let mut local_id = vec![0usize; n];
    let mut tier_of = vec![0usize; n];
    let mut tier_tag = 0usize;

    let mut order_tier = |nodes: &[usize], eliminated: &[bool]| -> Vec<usize> {
        let m = nodes.len();
        if m <= 1 {
            return nodes.to_vec();
        }
        if m == 2 {
            let u0 = nodes[0];
            let u1 = nodes[1];
            let rem_deg = |u: usize| -> usize {
                sym_adj[sym_ptrs[u]..adj_end[u]]
                    .iter()
                    .filter(|&&w| !eliminated[w])
                    .count()
            };
            if rem_deg(u1) < rem_deg(u0) {
                return vec![u1, u0];
            }
            return vec![u0, u1];
        }
        tier_tag += 1;
        let tag = tier_tag;
        for (i, &u) in nodes.iter().enumerate() {
            tier_of[u] = tag;
            local_id[u] = i;
        }
        let mut sub_ptrs = Vec::with_capacity(m + 1);
        let mut sub_idx = Vec::new();
        sub_ptrs.push(0usize);
        for &orig_u in nodes {
            for &orig_v in &sym_adj[sym_ptrs[orig_u]..adj_end[orig_u]] {
                if tier_of[orig_v] == tag {
                    sub_idx.push(local_id[orig_v]);
                }
            }
            sub_ptrs.push(sub_idx.len());
        }
        let local_perm = amd_order_raw(m, &sub_ptrs, &sub_idx);
        local_perm.into_iter().map(|lp| nodes[lp]).collect()
    };

    let mut primal = Vec::new();
    let mut queued = vec![false; n];
    let mut eliminated = vec![false; n];
    for (v, &p) in is_primal.iter().enumerate() {
        if p {
            primal.push(v);
            queued[v] = true;
        }
    }

    let mut out = Vec::with_capacity(n);
    let ordered_primal = order_tier(&primal, &eliminated);
    for &v in &ordered_primal {
        eliminated[v] = true;
    }
    out.extend_from_slice(&ordered_primal);
    let mut frontier = ordered_primal;

    // Repeatedly advance across dual tiers connected to already-eliminated vertices so every
    // dual constraint receives Schur-complement diagonal fill-in prior to its elimination step.
    while !frontier.is_empty() && out.len() < n {
        let mut next_tier = Vec::new();
        for &u in &frontier {
            for &v in &sym_adj[sym_ptrs[u]..adj_end[u]] {
                if !queued[v] {
                    queued[v] = true;
                    next_tier.push(v);
                }
            }
        }
        if next_tier.is_empty() {
            break;
        }
        next_tier.sort_unstable();
        let ordered_tier = order_tier(&next_tier, &eliminated);
        for &v in &ordered_tier {
            eliminated[v] = true;
        }
        out.extend_from_slice(&ordered_tier);
        frontier = ordered_tier;
    }

    if out.len() < n {
        let rem: Vec<usize> = (0..n).filter(|&v| !queued[v]).collect();
        let ordered_rem = order_tier(&rem, &eliminated);
        out.extend_from_slice(&ordered_rem);
    }

    debug_assert_eq!(out.len(), n);
    out
}
