//! Group-constrained Approximate Minimum Degree (`CAMD`), Approximate Minimum Fill (`AMF`),
//! and incomplete multilevel nested dissection + `CAMD` circuit orderings
//! (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

use super::{DegreeBuckets, FlatArena, NONE, dense_threshold};
use crate::order::{MultilevelNdOptions, multilevel_nd_group_constraints_raw};
use crate::{CompressedPattern, SolveError, SparseIndex};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Group-Constrained Approximate Minimum Degree (`CAMD`) ordering on the symmetrized graph
/// `A + A^T`, respecting caller-supplied elimination-group priorities `constraints`.
///
/// Every vertex `v` is assigned to group `constraints[v]`. The returned permutation `perm`
/// (`perm[k]` = original vertex eliminated at step `k`) strictly obeys
/// `constraints[perm[i]] <= constraints[perm[j]]` for all `i < j`, while tracking quotient-graph
/// fill edges across all future groups so separator-adjacent leaf vertices do not prematurely
/// trigger separator clique fill-in.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square, or
/// [`SolveError::DimensionMismatch`] if `constraints.len() != pattern.nrows()`.
pub fn camd_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    constraints: &[usize],
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();

    if constraints.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (constraints.len(), 1),
        });
    }

    Ok(camd_order_raw(
        n,
        pattern.ptrs(),
        pattern.indices(),
        constraints,
    ))
}

/// Approximate Minimum Fill (`AMF`) ordering on the symmetrized graph `A + A^T`.
///
/// Uses the quotient-graph supervariable representation to select at each step the supervariable
/// minimizing approximate newly created fill edges `d(d - 1)/2 - clique_bound`, breaking ties
/// deterministically by external degree and vertex index.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn amf_order<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    Ok(amf_order_raw(
        pattern.nrows(),
        pattern.ptrs(),
        pattern.indices(),
    ))
}

/// Incomplete multilevel nested dissection followed by global group-constrained AMD (`CAMD`).
///
/// Runs multilevel vertex-separator nested dissection down to `max_depth` bisection levels to
/// build hierarchical leaf-before-separator group constraints, then orders the full graph in one
/// global [`camd_order`] pass so leaf eliminations remain aware of all separator couplings.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn incomplete_nd_camd_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    max_depth: usize,
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    Ok(incomplete_nd_camd_order_raw(
        pattern.nrows(),
        pattern.ptrs(),
        pattern.indices(),
        max_depth,
    ))
}

pub(crate) fn incomplete_nd_camd_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    max_depth: usize,
) -> Vec<usize> {
    if n <= 2 {
        return (0..n).collect();
    }

    let min_leaf = (n / 8).clamp(32, 256);
    let constraints = multilevel_nd_group_constraints_raw(
        n,
        ptrs,
        indices,
        max_depth,
        min_leaf,
        MultilevelNdOptions::default(),
    );

    camd_order_raw(n, ptrs, indices, &constraints)
}

/// Build deduplicated, self-loop-free symmetrized adjacency of `A + A^T` in flat CSR arrays
/// `(adj_start, adj_len, adj_data)` and identify dense hubs (`deg > dense_threshold(n)`).
fn build_sym_adj<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<bool>) {
    let mut raw_deg = vec![0usize; n];

    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();

        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();

            if r < n && r != c {
                raw_deg[c] += 1;
                raw_deg[r] += 1;
            }
        }
    }

    let mut adj_start = vec![0usize; n];
    let mut total_raw = 0usize;

    for v in 0..n {
        adj_start[v] = total_raw;
        total_raw += raw_deg[v];
    }

    let mut adj_data = vec![0usize; total_raw];
    let mut adj_len = adj_start.clone();

    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();

        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();

            if r < n && r != c {
                adj_data[adj_len[c]] = r;
                adj_len[c] += 1;

                adj_data[adj_len[r]] = c;
                adj_len[r] += 1;
            }
        }
    }

    let dense_thresh = dense_threshold(n);
    let mut is_dense = vec![false; n];

    for v in 0..n {
        let s = adj_start[v];
        let e = adj_len[v];

        if e <= s {
            adj_len[v] = 0;
            continue;
        }

        let slice = &mut adj_data[s..e];
        slice.sort_unstable();
        let mut write = 1usize;

        for read in 1..slice.len() {
            if slice[read] != slice[write - 1] {
                slice[write] = slice[read];
                write += 1;
            }
        }

        adj_len[v] = write;

        if write > dense_thresh {
            is_dense[v] = true;
        }
    }

    // Strip dense hubs from sparse adjacency slices so quotient-graph updates stay O(nnz).
    let any_dense = is_dense.iter().any(|&d| d);

    if any_dense {
        for v in 0..n {
            if is_dense[v] {
                adj_len[v] = 0;
            } else {
                let s = adj_start[v];
                let l = adj_len[v];
                let mut write = 0usize;

                for idx in 0..l {
                    let u = adj_data[s + idx];

                    if !is_dense[u] {
                        adj_data[s + write] = u;
                        write += 1;
                    }
                }

                adj_len[v] = write;
            }
        }
    }

    (adj_start, adj_len, adj_data, is_dense)
}

/// Compress arbitrary `constraints[0..n]` into contiguous group ranks `0..num_groups`.
fn compress_groups(constraints: &[usize]) -> (Vec<usize>, usize) {
    let n = constraints.len();

    if n == 0 {
        return (Vec::new(), 0);
    }

    let mut uniq = constraints.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let num_groups = uniq.len();

    let mut rank = Vec::with_capacity(n);

    for &c in constraints {
        let pos = uniq.partition_point(|&v| v < c);
        rank.push(pos);
    }

    (rank, num_groups)
}

pub(crate) fn camd_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    constraints: &[usize],
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![0];
    }

    let (group_of, num_groups) = compress_groups(constraints);
    let (adj_start, mut adj_len, mut adj_data, is_dense) = build_sym_adj(n, ptrs, indices);

    // Partition vertices into per-group sparse lists and per-group dense-hub lists.
    let mut group_sparse: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut group_dense: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
    let mut sparse_edges = 0usize;

    for v in 0..n {
        let g = group_of[v];

        if is_dense[v] {
            group_dense[g].push(v);
        } else {
            group_sparse[g].push(v);
            sparse_edges += adj_len[v];
        }
    }

    let mut alive = vec![false; n];
    let mut nv = vec![0usize; n];
    let mut cur_deg = vec![0usize; n];
    let mut member_next = vec![NONE; n];
    let mut member_tail: Vec<usize> = (0..n).collect();
    let mut init_caps = vec![0usize; 2 * n];
    let mut sparse_total = 0usize;

    for v in 0..n {
        if !is_dense[v] {
            alive[v] = true;
            nv[v] = 1;
            let d = adj_len[v];
            cur_deg[v] = d;
            sparse_total += 1;

            if d > 0 {
                init_caps[v] = 4;
            }
        }
    }

    let extra_arena_words = sparse_edges.saturating_add(4 * n).max(64);
    let mut arena = FlatArena::with_capacities(&init_caps, extra_arena_words);

    let mut elem_alive = vec![false; n];
    let mut elem_total_weight = vec![0usize; n];
    let mut elem_weight = vec![0usize; n];
    let mut elem_mark = vec![0usize; n];
    let mut var_mark = vec![0usize; n];
    let mut ext_deg_base = vec![0usize; n];

    let hash_cap = n.next_power_of_two();
    let hash_mask = hash_cap - 1;
    let mut var_hash = vec![0usize; n];
    let mut hash_head = vec![NONE; hash_cap];
    let mut hash_next = vec![NONE; n];

    let mut var_stamp = 0usize;
    let mut elem_stamp = 0usize;

    let mut buckets = DegreeBuckets::new(n);
    let mut le: Vec<usize> = Vec::with_capacity(n);
    let mut perm = Vec::with_capacity(n);
    let mut sparse_emitted = 0usize;

    for cur_group in 0..num_groups {
        // Activate all still-alive sparse representatives belonging to `cur_group` with their
        // up-to-date quotient-graph approximate external degree (including edges into future groups).
        for &v in &group_sparse[cur_group] {
            if alive[v] {
                buckets.insert(v, cur_deg[v]);
            }
        }

        while let Some(p) = buckets.pop_min() {
            if !alive[p] {
                continue;
            }

            alive[p] = false;
            nv[p] = 0;

            let mut member = p;

            while member != NONE {
                perm.push(member);
                sparse_emitted += 1;
                member = member_next[member];
            }

            // Build new element `L_p` across ALL live neighbors in `cur_group..num_groups`.
            var_stamp += 1;
            let cur_stamp = var_stamp;
            le.clear();

            let ps = adj_start[p];
            let pl = adj_len[p];

            for idx in 0..pl {
                let u = adj_data[ps + idx];

                if alive[u] && var_mark[u] != cur_stamp {
                    var_mark[u] = cur_stamp;
                    le.push(u);
                }
            }

            adj_len[p] = 0;

            let ep_start = arena.start[p];
            let ep_len = arena.len[p];

            for idx in 0..ep_len {
                let e_old = arena.data[ep_start + idx];

                if !elem_alive[e_old] {
                    continue;
                }

                elem_alive[e_old] = false;
                let ev_slot = n + e_old;
                let ev_start = arena.start[ev_slot];
                let ev_len = arena.len[ev_slot];

                for j in 0..ev_len {
                    let u = arena.data[ev_start + j];

                    if alive[u] && var_mark[u] != cur_stamp {
                        var_mark[u] = cur_stamp;
                        le.push(u);
                    }
                }

                arena.clear_list(ev_slot);
            }

            arena.clear_list(p);

            if le.is_empty() {
                continue;
            }

            let mut le_weight = 0usize;

            for &u in &le {
                le_weight += nv[u];
            }

            // Compute external element weights `|L_e \ L_p|` for every live element adjacent to `le`.
            elem_stamp += 1;
            let cur_estamp = elem_stamp;

            for &u in &le {
                let u_w = nv[u];
                let es = arena.start[u];
                let el = arena.len[u];
                let mut write = 0usize;

                for idx in 0..el {
                    let e_id = arena.data[es + idx];

                    if elem_alive[e_id] {
                        arena.data[es + write] = e_id;
                        write += 1;

                        if elem_mark[e_id] != cur_estamp {
                            elem_mark[e_id] = cur_estamp;
                            elem_weight[e_id] = elem_total_weight[e_id];
                        }

                        elem_weight[e_id] = elem_weight[e_id].saturating_sub(u_w);
                    }
                }

                arena.len[u] = write;
            }

            // Prune absorbed edges/elements on each `u in le` and hash `(group_of[u], adj, elems)`
            // so supervariable amalgamation NEVER merges vertices across different constraint groups.
            for &u in &le {
                let us = adj_start[u];
                let ul = adj_len[u];
                let mut write = 0usize;
                let mut base_deg = 0usize;
                let mut h = group_of[u].wrapping_mul(0x517C_C1B7);

                for idx in 0..ul {
                    let w = adj_data[us + idx];

                    if alive[w] && var_mark[w] != cur_stamp {
                        adj_data[us + write] = w;
                        write += 1;
                        base_deg += nv[w];
                        h = h.wrapping_add(w.wrapping_mul(0x9E37_79B9));
                    }
                }

                adj_len[u] = write;

                let es = arena.start[u];
                let el = arena.len[u];
                let mut e_write = 0usize;

                for idx in 0..el {
                    let e_id = arena.data[es + idx];
                    let ew = elem_weight[e_id];

                    if ew > 0 {
                        arena.data[es + e_write] = e_id;
                        e_write += 1;
                        base_deg = base_deg.saturating_add(ew);
                        h = h.wrapping_add((e_id + 1).wrapping_mul(0x85EB_CA6B));
                    }
                }

                arena.len[u] = e_write;
                ext_deg_base[u] = base_deg;

                let bh = h & hash_mask;
                var_hash[u] = bh;
                hash_next[u] = hash_head[bh];
                hash_head[bh] = u;
            }

            // Group-respecting supervariable amalgamation.
            for &seed in &le {
                let bh = var_hash[seed];
                let first = hash_head[bh];

                if first == NONE {
                    continue;
                }

                hash_head[bh] = NONE;
                let mut u = first;

                while u != NONE {
                    let mut prev = u;
                    let mut v = hash_next[u];

                    while v != NONE {
                        let next_v = hash_next[v];
                        let same_group = group_of[u] == group_of[v];
                        let same_adj = adj_len[u] == adj_len[v]
                            && adj_data[adj_start[u]..adj_start[u] + adj_len[u]]
                                == adj_data[adj_start[v]..adj_start[v] + adj_len[v]];
                        let same_elems =
                            arena.len[u] == arena.len[v] && arena.slice(u) == arena.slice(v);

                        if same_group && same_adj && same_elems {
                            nv[u] += nv[v];
                            nv[v] = 0;
                            alive[v] = false;
                            let tail_u = member_tail[u];
                            member_next[tail_u] = v;
                            member_tail[u] = member_tail[v];

                            if group_of[v] == cur_group {
                                buckets.remove(v);
                            }

                            adj_len[v] = 0;
                            arena.clear_list(v);
                            hash_next[prev] = next_v;
                        } else {
                            prev = v;
                        }

                        v = next_v;
                    }

                    u = hash_next[u];
                }
            }

            le.retain(|&u| alive[u]);

            let rem_weight = sparse_total.saturating_sub(sparse_emitted);

            if le.len() == 1 {
                let u = le[0];
                let new_deg = ext_deg_base[u].min(rem_weight.saturating_sub(nv[u]));
                cur_deg[u] = new_deg;

                if group_of[u] == cur_group {
                    buckets.update(u, new_deg);
                }
            } else {
                elem_alive[p] = true;
                elem_total_weight[p] = le_weight;
                arena.set_from_slice(n + p, &le);

                for &u in &le {
                    let ext_deg = ext_deg_base[u].saturating_add(le_weight.saturating_sub(nv[u]));
                    arena.push(u, p);
                    let new_deg = ext_deg.min(rem_weight.saturating_sub(nv[u]));
                    cur_deg[u] = new_deg;

                    if group_of[u] == cur_group {
                        buckets.update(u, new_deg);
                    }
                }
            }
        }

        // Safety net for any remaining alive sparse representatives in `cur_group`.
        for &v in &group_sparse[cur_group] {
            if alive[v] {
                alive[v] = false;
                let mut member = v;

                while member != NONE {
                    perm.push(member);
                    sparse_emitted += 1;
                    member = member_next[member];
                }
            }
        }

        // Defer dense hubs belonging to `cur_group` strictly to the end of `cur_group` so
        // constraint monotonicity is never violated.
        perm.extend_from_slice(&group_dense[cur_group]);
    }

    debug_assert_eq!(perm.len(), n);
    perm
}

/// Compute Approximate Minimum Fill (`AMF`) fill score: upper bound on new fill edges formed
/// when eliminating supervariable `u` with approximate external degree `ext_deg`, subtracting the
/// largest already-present clique element incident to `u`.
#[inline]
fn amf_fill_score(ext_deg: usize, max_clique: usize) -> u64 {
    let d = ext_deg as u64;
    let total_pairs = d.saturating_mul(d.saturating_sub(1)) / 2;
    let c = max_clique.min(ext_deg) as u64;
    let existing_pairs = c.saturating_mul(c.saturating_sub(1)) / 2;
    total_pairs.saturating_sub(existing_pairs)
}

pub(crate) fn amf_order_raw<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    if n <= 2 {
        return (0..n).collect();
    }

    let (adj_start, mut adj_len, mut adj_data, is_dense) = build_sym_adj(n, ptrs, indices);

    let mut alive = vec![false; n];
    let mut dense_nodes = Vec::new();
    let mut nv = vec![0usize; n];
    let mut member_next = vec![NONE; n];
    let mut member_tail: Vec<usize> = (0..n).collect();
    let mut init_caps = vec![0usize; 2 * n];
    let mut sparse_total = 0usize;
    let mut sparse_edges = 0usize;

    let mut ver = vec![0u32; n];
    let mut heap: BinaryHeap<Reverse<(u64, usize, usize, u32)>> = BinaryHeap::with_capacity(n * 2);

    for v in 0..n {
        if is_dense[v] {
            dense_nodes.push(v);
        } else {
            alive[v] = true;
            nv[v] = 1;
            let d = adj_len[v];
            sparse_total += 1;
            sparse_edges += d;

            if d > 0 {
                init_caps[v] = 4;
            }

            let score = amf_fill_score(d, 0);
            heap.push(Reverse((score, d, v, 0)));
        }
    }

    let extra_arena_words = sparse_edges.saturating_add(4 * n).max(64);
    let mut arena = FlatArena::with_capacities(&init_caps, extra_arena_words);

    let mut elem_alive = vec![false; n];
    let mut elem_total_weight = vec![0usize; n];
    let mut elem_weight = vec![0usize; n];
    let mut elem_mark = vec![0usize; n];
    let mut var_mark = vec![0usize; n];
    let mut ext_deg_base = vec![0usize; n];
    let mut max_clique_base = vec![0usize; n];

    let hash_cap = n.next_power_of_two();
    let hash_mask = hash_cap - 1;
    let mut var_hash = vec![0usize; n];
    let mut hash_head = vec![NONE; hash_cap];
    let mut hash_next = vec![NONE; n];

    let mut var_stamp = 0usize;
    let mut elem_stamp = 0usize;
    let mut le: Vec<usize> = Vec::with_capacity(n);
    let mut perm = Vec::with_capacity(n);

    while perm.len() < sparse_total {
        let p = loop {
            let Some(Reverse((_, _, cand, cand_ver))) = heap.pop() else {
                break NONE;
            };

            if alive[cand] && ver[cand] == cand_ver {
                break cand;
            }
        };

        if p == NONE {
            break;
        }

        alive[p] = false;
        nv[p] = 0;

        let mut member = p;

        while member != NONE {
            perm.push(member);
            member = member_next[member];
        }

        var_stamp += 1;
        let cur_stamp = var_stamp;
        le.clear();

        let ps = adj_start[p];
        let pl = adj_len[p];

        for idx in 0..pl {
            let u = adj_data[ps + idx];

            if alive[u] && var_mark[u] != cur_stamp {
                var_mark[u] = cur_stamp;
                le.push(u);
            }
        }

        adj_len[p] = 0;

        let ep_start = arena.start[p];
        let ep_len = arena.len[p];

        for idx in 0..ep_len {
            let e_old = arena.data[ep_start + idx];

            if !elem_alive[e_old] {
                continue;
            }

            elem_alive[e_old] = false;
            let ev_slot = n + e_old;
            let ev_start = arena.start[ev_slot];
            let ev_len = arena.len[ev_slot];

            for j in 0..ev_len {
                let u = arena.data[ev_start + j];

                if alive[u] && var_mark[u] != cur_stamp {
                    var_mark[u] = cur_stamp;
                    le.push(u);
                }
            }

            arena.clear_list(ev_slot);
        }

        arena.clear_list(p);

        if le.is_empty() {
            continue;
        }

        let mut le_weight = 0usize;

        for &u in &le {
            le_weight += nv[u];
        }

        elem_stamp += 1;
        let cur_estamp = elem_stamp;

        for &u in &le {
            let u_w = nv[u];
            let es = arena.start[u];
            let el = arena.len[u];
            let mut write = 0usize;

            for idx in 0..el {
                let e_id = arena.data[es + idx];

                if elem_alive[e_id] {
                    arena.data[es + write] = e_id;
                    write += 1;

                    if elem_mark[e_id] != cur_estamp {
                        elem_mark[e_id] = cur_estamp;
                        elem_weight[e_id] = elem_total_weight[e_id];
                    }

                    elem_weight[e_id] = elem_weight[e_id].saturating_sub(u_w);
                }
            }

            arena.len[u] = write;
        }

        for &u in &le {
            let us = adj_start[u];
            let ul = adj_len[u];
            let mut write = 0usize;
            let mut base_deg = 0usize;
            let mut h = 0usize;

            for idx in 0..ul {
                let w = adj_data[us + idx];

                if alive[w] && var_mark[w] != cur_stamp {
                    adj_data[us + write] = w;
                    write += 1;
                    base_deg += nv[w];
                    h = h.wrapping_add(w.wrapping_mul(0x9E37_79B9));
                }
            }

            adj_len[u] = write;

            let es = arena.start[u];
            let el = arena.len[u];
            let mut e_write = 0usize;
            let mut max_cliq = 0usize;

            for idx in 0..el {
                let e_id = arena.data[es + idx];
                let ew = elem_weight[e_id];

                if ew > 0 {
                    arena.data[es + e_write] = e_id;
                    e_write += 1;
                    base_deg = base_deg.saturating_add(ew);
                    let cliq = elem_total_weight[e_id].saturating_sub(nv[u]);

                    if cliq > max_cliq {
                        max_cliq = cliq;
                    }

                    h = h.wrapping_add((e_id + 1).wrapping_mul(0x85EB_CA6B));
                }
            }

            arena.len[u] = e_write;
            ext_deg_base[u] = base_deg;
            max_clique_base[u] = max_cliq;

            let bh = h & hash_mask;
            var_hash[u] = bh;
            hash_next[u] = hash_head[bh];
            hash_head[bh] = u;
        }

        // Supervariable amalgamation.
        for &seed in &le {
            let bh = var_hash[seed];
            let first = hash_head[bh];

            if first == NONE {
                continue;
            }

            hash_head[bh] = NONE;
            let mut u = first;

            while u != NONE {
                let mut prev = u;
                let mut v = hash_next[u];

                while v != NONE {
                    let next_v = hash_next[v];
                    let same_adj = adj_len[u] == adj_len[v]
                        && adj_data[adj_start[u]..adj_start[u] + adj_len[u]]
                            == adj_data[adj_start[v]..adj_start[v] + adj_len[v]];
                    let same_elems =
                        arena.len[u] == arena.len[v] && arena.slice(u) == arena.slice(v);

                    if same_adj && same_elems {
                        nv[u] += nv[v];
                        nv[v] = 0;
                        alive[v] = false;
                        let tail_u = member_tail[u];
                        member_next[tail_u] = v;
                        member_tail[u] = member_tail[v];
                        adj_len[v] = 0;
                        arena.clear_list(v);
                        hash_next[prev] = next_v;
                    } else {
                        prev = v;
                    }

                    v = next_v;
                }

                u = hash_next[u];
            }
        }

        le.retain(|&u| alive[u]);

        let rem_weight = sparse_total.saturating_sub(perm.len());

        if le.len() == 1 {
            let u = le[0];
            let new_deg = ext_deg_base[u].min(rem_weight.saturating_sub(nv[u]));
            let score = amf_fill_score(new_deg, max_clique_base[u]);
            ver[u] = ver[u].wrapping_add(1);
            heap.push(Reverse((score, new_deg, u, ver[u])));
        } else {
            elem_alive[p] = true;
            elem_total_weight[p] = le_weight;
            arena.set_from_slice(n + p, &le);

            for &u in &le {
                let ext_deg = ext_deg_base[u].saturating_add(le_weight.saturating_sub(nv[u]));
                arena.push(u, p);
                let new_deg = ext_deg.min(rem_weight.saturating_sub(nv[u]));
                let cliq = max_clique_base[u].max(le_weight.saturating_sub(nv[u]));
                let score = amf_fill_score(new_deg, cliq);
                ver[u] = ver[u].wrapping_add(1);
                heap.push(Reverse((score, new_deg, u, ver[u])));
            }
        }
    }

    for (v, &is_alive) in alive.iter().enumerate() {
        if is_alive {
            let mut member = v;

            while member != NONE {
                perm.push(member);
                member = member_next[member];
            }
        }
    }

    perm.extend(dense_nodes);
    debug_assert_eq!(perm.len(), n);
    perm
}
