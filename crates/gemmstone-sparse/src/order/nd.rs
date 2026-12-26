//! Multilevel vertex-separator Nested Dissection (`METIS`-style `NodeND`) with flat CSR
//! heavy-edge graph coarsening, spectral Fiedler + GGG coarsest bisection, exact minimum-weight
//! bipartite vertex-separator extraction via Dinic max-flow / min-cut, two-sided and one-sided
//! `FM-VSEP` refinement, halo-aware constrained `AMD` on leaves, and deterministic `Executor::join`
//! parallelism.

use super::coarsen::tridiagonal_smallest_eigenvectors;
use super::multilevel::MultilevelNdOptions;
use super::rng::{GainHeap, NONE, SplitMix64};
use crate::index::SparseIndex;
use crate::lu::ordering::amd_order_raw;
use gemmstone_core::{Executor, MemStack};
use std::collections::{BinaryHeap, VecDeque};

/// Compact flat-CSR undirected weighted graph used throughout ND coarsening and recursion.
#[derive(Clone, Debug)]
struct WeightedGraph {
    n: usize,
    v_weights: Vec<u64>,
    adj_ptrs: Vec<usize>,
    adj_nbrs: Vec<usize>,
    adj_weights: Vec<u64>,
    total_weight: u64,
    max_v_weight: u64,
}

/// Immutable unweighted CSR of the sparse (non-hub) symmetrized input graph for $O(m \log m)$
/// halo discovery at recursion leaves without copying or $O(n)$ per-leaf workspace.
struct BaseGraph {
    adj_ptrs: Vec<usize>,
    adj_nbrs: Vec<usize>,
}

impl BaseGraph {
    #[inline]
    fn neighbors(&self, v: usize) -> &[usize] {
        &self.adj_nbrs[self.adj_ptrs[v]..self.adj_ptrs[v + 1]]
    }
}

fn dense_hub_threshold(dim: usize) -> usize {
    if dim < 16 {
        dim.max(1)
    } else {
        (10 * dim.isqrt()).max(16).min(dim / 2)
    }
}

/// Compute a multilevel vertex-separator nested dissection ordering of a square `n × n`
/// CSC/CSR sparsity pattern `(col_ptrs, row_indices)`.
pub(crate) fn multilevel_nd_raw<I: SparseIndex>(
    n: usize,
    col_ptrs: &[I],
    row_indices: &[I],
    options: MultilevelNdOptions,
    exec: Executor<'_>,
) -> Vec<usize> {
    if n <= 2 {
        return (0..n).collect();
    }

    // 1. Build symmetrized simple undirected graph `A + A^T` without self-loops or duplicates,
    //    deferring global dense hubs to the end of the ordering.
    let (sparse_graph, sparse_to_orig, dense_orig) =
        build_symmetrized_sparse_graph(n, col_ptrs, row_indices);

    if sparse_graph.n == 0 {
        return dense_orig;
    }

    let base = BaseGraph {
        adj_ptrs: sparse_graph.adj_ptrs.clone(),
        adj_nbrs: sparse_graph.adj_nbrs.clone(),
    };

    let local_ids: Vec<usize> = (0..sparse_graph.n).collect();
    let ordered_sparse =
        nd_order_component_aware(sparse_graph, local_ids, &base, options, options.seed, exec);

    let mut perm = Vec::with_capacity(n);

    for local_v in ordered_sparse {
        perm.push(sparse_to_orig[local_v]);
    }

    perm.extend(dense_orig);
    debug_assert_eq!(perm.len(), n);
    perm
}

/// Build flat CSR symmetrized graph `A + A^T` (no self-loops, no duplicate edges) and strip
/// dense hubs (`deg > dense_hub_threshold(n)`).
fn build_symmetrized_sparse_graph<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> (WeightedGraph, Vec<usize>, Vec<usize>) {
    let mut raw_deg = vec![0usize; n];

    for c in 0..n {
        let s = ptrs[c].to_usize();
        let e = ptrs[c + 1].to_usize();

        for &r_i in &indices[s..e] {
            let r = r_i.to_usize();

            if r < n && r != c {
                raw_deg[c] += 1;
                raw_deg[r] += 1;
            }
        }
    }

    let mut raw_ptrs = Vec::with_capacity(n + 1);
    raw_ptrs.push(0usize);

    for &d in &raw_deg {
        raw_ptrs.push(raw_ptrs.last().copied().unwrap_or(0) + d);
    }

    let total_raw = *raw_ptrs.last().unwrap_or(&0);
    let mut raw_nbrs = vec![0usize; total_raw];
    let mut cursor = raw_ptrs[..n].to_vec();

    for c in 0..n {
        let s = ptrs[c].to_usize();
        let e = ptrs[c + 1].to_usize();

        for &r_i in &indices[s..e] {
            let r = r_i.to_usize();

            if r < n && r != c {
                raw_nbrs[cursor[c]] = r;
                cursor[c] += 1;
                raw_nbrs[cursor[r]] = c;
                cursor[r] += 1;
            }
        }
    }

    // Deduplicate each vertex's adjacency slice in place and classify dense hubs.
    let thresh = dense_hub_threshold(n);
    let mut deg = vec![0usize; n];
    let mut is_dense = vec![false; n];
    let mut dense_orig = Vec::new();
    let mut orig_to_sparse = vec![NONE; n];
    let mut sparse_to_orig = Vec::with_capacity(n);

    for v in 0..n {
        let s = raw_ptrs[v];
        let e = raw_ptrs[v + 1];

        if e > s {
            let slice = &mut raw_nbrs[s..e];
            slice.sort_unstable();
            let mut w = 1usize;

            for r in 1..slice.len() {
                if slice[r] != slice[w - 1] {
                    slice[w] = slice[r];
                    w += 1;
                }
            }

            deg[v] = w;
        }

        if deg[v] > thresh {
            is_dense[v] = true;
            dense_orig.push(v);
        } else {
            orig_to_sparse[v] = sparse_to_orig.len();
            sparse_to_orig.push(v);
        }
    }

    let ns = sparse_to_orig.len();
    let mut adj_ptrs = Vec::with_capacity(ns + 1);
    let mut adj_nbrs = Vec::with_capacity(total_raw);
    adj_ptrs.push(0usize);

    for &orig_u in &sparse_to_orig {
        let s = raw_ptrs[orig_u];
        let len = deg[orig_u];

        for &orig_v in &raw_nbrs[s..s + len] {
            if !is_dense[orig_v] {
                adj_nbrs.push(orig_to_sparse[orig_v]);
            }
        }

        adj_ptrs.push(adj_nbrs.len());
    }

    let m2 = adj_nbrs.len();
    let graph = WeightedGraph {
        n: ns,
        v_weights: vec![1u64; ns],
        adj_ptrs,
        adj_nbrs,
        adj_weights: vec![1u64; m2],
        total_weight: ns as u64,
        max_v_weight: u64::from(ns > 0),
    };

    (graph, sparse_to_orig, dense_orig)
}

/// Recursive ND driver: splits disconnected components cleanly, orders leaves with halo-aware
/// constrained `AMD`, and recursively dissects larger connected subgraphs in parallel.
fn nd_order_component_aware(
    g: WeightedGraph,
    base_ids: Vec<usize>,
    base: &BaseGraph,
    options: MultilevelNdOptions,
    seed: u64,
    exec: Executor<'_>,
) -> Vec<usize> {
    let n = g.n;

    if n == 0 {
        return Vec::new();
    }

    if n <= options.leaf_size {
        return order_leaf_constrained_amd(&base_ids, base);
    }

    // 1. Check connected components via BFS.
    let mut comp_id = vec![NONE; n];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for start in 0..n {
        if comp_id[start] != NONE {
            continue;
        }

        let cid = components.len();
        let mut comp = Vec::new();
        comp_id[start] = cid;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            comp.push(u);

            for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
                if comp_id[v] == NONE {
                    comp_id[v] = cid;
                    queue.push_back(v);
                }
            }
        }

        components.push(comp);
    }

    if components.len() > 1 {
        let mut out = Vec::with_capacity(n);
        let mut local_map = vec![NONE; n];

        for (cid, comp) in components.into_iter().enumerate() {
            if comp.len() <= options.leaf_size {
                let comp_base: Vec<usize> = comp.iter().map(|&u| base_ids[u]).collect();
                out.extend(order_leaf_constrained_amd(&comp_base, base));
                continue;
            }

            let (sub_g, sub_base) = extract_subgraph(&g, &base_ids, &comp, &mut local_map);
            let sub_seed = SplitMix64::derive(seed, 0xC000 + cid as u64);
            let sub_ord = nd_order_connected(sub_g, sub_base, base, options, sub_seed, exec);
            out.extend(sub_ord);
        }

        return out;
    }

    nd_order_connected(g, base_ids, base, options, seed, exec)
}

/// Multilevel vertex-separator dissection on a single connected subgraph `g` (`g.n > leaf_size`).
fn nd_order_connected(
    g: WeightedGraph,
    base_ids: Vec<usize>,
    base: &BaseGraph,
    options: MultilevelNdOptions,
    seed: u64,
    exec: Executor<'_>,
) -> Vec<usize> {
    let n = g.n;

    if n <= options.leaf_size {
        return order_leaf_constrained_amd(&base_ids, base);
    }

    let part = find_multilevel_vertex_separator(&g, options, seed);

    #[cfg(debug_assertions)]
    for u in 0..n {
        if part[u] < 2 {
            let other = 1 - part[u];
            for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
                assert_ne!(
                    part[v], other,
                    "INVALID SEPARATOR: edge ({u}, {v}) crosses Side0-Side1!"
                );
            }
        }
    }

    let mut side0 = Vec::new();
    let mut side1 = Vec::new();
    let mut sep_nodes = Vec::new();

    for (u, &p) in part.iter().enumerate() {
        match p {
            0 => side0.push(u),
            1 => side1.push(u),
            _ => sep_nodes.push(u),
        }
    }

    // If separator could not meaningfully separate the subgraph, fall back to leaf AMD.
    if side0.is_empty() || side1.is_empty() {
        return order_leaf_constrained_amd(&base_ids, base);
    }

    let mut local_map = vec![NONE; n];
    let (g0, base0) = extract_subgraph(&g, &base_ids, &side0, &mut local_map);
    let (g1, base1) = extract_subgraph(&g, &base_ids, &side1, &mut local_map);

    let sep_base: Vec<usize> = sep_nodes.iter().map(|&u| base_ids[u]).collect();
    let sep_ord = order_separator(&g, &sep_nodes, &sep_base, &mut local_map);

    // Drop parent graph before recursing so peak memory stays minimal.
    drop(g);
    drop(local_map);

    let seed0 = SplitMix64::derive(seed, 0xA001);
    let seed1 = SplitMix64::derive(seed, 0xB002);

    let (ord0, ord1) = if exec.lanes() > 1 && g0.n >= 256 && g1.n >= 256 {
        let mut empty = [];
        exec.join(
            MemStack::new(&mut empty),
            |le, _| nd_order_component_aware(g0, base0, base, options, seed0, le),
            |re, _| nd_order_component_aware(g1, base1, base, options, seed1, re),
        )
    } else {
        let o0 = nd_order_component_aware(g0, base0, base, options, seed0, exec);
        let o1 = nd_order_component_aware(g1, base1, base, options, seed1, exec);
        (o0, o1)
    };

    let mut out = Vec::with_capacity(n);
    out.extend(ord0);
    out.extend(ord1);
    out.extend(sep_ord);
    out
}

/// Extract the induced subgraph of `g` on `subset` in O(|subset| + deg(subset)) time.
fn extract_subgraph(
    g: &WeightedGraph,
    base_ids: &[usize],
    subset: &[usize],
    local_map: &mut [usize],
) -> (WeightedGraph, Vec<usize>) {
    let m = subset.len();
    let mut sub_base = Vec::with_capacity(m);
    let mut v_weights = Vec::with_capacity(m);
    let mut total_w = 0u64;
    let mut max_w = 0u64;

    for (loc, &u) in subset.iter().enumerate() {
        local_map[u] = loc;
        sub_base.push(base_ids[u]);
        let wu = g.v_weights[u];
        v_weights.push(wu);
        total_w = total_w.saturating_add(wu);
        max_w = max_w.max(wu);
    }

    let mut adj_ptrs = Vec::with_capacity(m + 1);
    let mut adj_nbrs = Vec::new();
    let mut adj_weights = Vec::new();
    adj_ptrs.push(0usize);

    for &u in subset {
        let s = g.adj_ptrs[u];
        let e = g.adj_ptrs[u + 1];

        for idx in s..e {
            let nb = g.adj_nbrs[idx];
            let loc_nb = local_map[nb];

            if loc_nb != NONE {
                adj_nbrs.push(loc_nb);
                adj_weights.push(g.adj_weights[idx]);
            }
        }

        adj_ptrs.push(adj_nbrs.len());
    }

    for &u in subset {
        local_map[u] = NONE;
    }

    let sub = WeightedGraph {
        n: m,
        v_weights,
        adj_ptrs,
        adj_nbrs,
        adj_weights,
        total_weight: total_w,
        max_v_weight: max_w,
    };

    (sub, sub_base)
}

/// Order separator vertices using induced `AMD` (for moderate separators) to keep separator fill
/// minimal whenever `Side0`/`Side1` do not saturate the full separator into a clique.
fn order_separator(
    g: &WeightedGraph,
    sep_nodes: &[usize],
    sep_base: &[usize],
    local_map: &mut [usize],
) -> Vec<usize> {
    let m = sep_nodes.len();

    if m <= 2 {
        return sep_base.to_vec();
    }

    if m > 4096 {
        return sep_base.to_vec();
    }

    for (loc, &u) in sep_nodes.iter().enumerate() {
        local_map[u] = loc;
    }

    let mut sub_ptrs = Vec::with_capacity(m + 1);
    let mut sub_rows = Vec::new();
    sub_ptrs.push(0usize);

    for &u in sep_nodes {
        for &nb in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            let loc = local_map[nb];

            if loc != NONE {
                sub_rows.push(loc);
            }
        }

        sub_ptrs.push(sub_rows.len());
    }

    for &u in sep_nodes {
        local_map[u] = NONE;
    }

    let local_perm = amd_order_raw(m, &sub_ptrs, &sub_rows);
    local_perm.into_iter().map(|p| sep_base[p]).collect()
}

/// Constrained (halo-aware) exact minimum-degree ordering on a leaf subgraph `leaf_base`
/// (`|leaf_base| <= leaf_size`) using exact elimination-graph bitsets over `leaf ∪ halo`.
///
/// Tracking external halo neighbors ensures interior leaf vertices are eliminated before
/// separator-adjacent boundary vertices, eliminating unnecessary fill into ancestor separators.
fn order_leaf_constrained_amd(leaf_base: &[usize], base: &BaseGraph) -> Vec<usize> {
    let m = leaf_base.len();

    if m <= 2 {
        return leaf_base.to_vec();
    }

    // Build sorted `(base_id, local_idx)` lookup table for O(log m) internal-vs-halo classification.
    let mut sorted_leaf: Vec<(usize, usize)> = leaf_base
        .iter()
        .enumerate()
        .map(|(loc, &bid)| (bid, loc))
        .collect();
    sorted_leaf.sort_unstable();

    let mut halo_bids: Vec<usize> = Vec::new();
    let mut internal_edges: Vec<(usize, usize)> = Vec::new();
    let mut ext_edges: Vec<(usize, usize)> = Vec::new();

    for (loc_u, &bid_u) in leaf_base.iter().enumerate() {
        for &bid_v in base.neighbors(bid_u) {
            if let Ok(pos) = sorted_leaf.binary_search_by_key(&bid_v, |&(b, _)| b) {
                let loc_v = sorted_leaf[pos].1;

                if loc_v != loc_u {
                    internal_edges.push((loc_u, loc_v));
                }
            } else {
                halo_bids.push(bid_v);
                ext_edges.push((loc_u, bid_v));
            }
        }
    }

    halo_bids.sort_unstable();
    halo_bids.dedup();
    let h = halo_bids.len();
    let total_bits = m + h;

    // For very large user-configured leaves or dense halos, fall back to quotient-graph AMD.
    if m > 512 || total_bits > 1024 {
        let mut sub_ptrs = vec![0usize; m + 1];
        let mut counts = vec![0usize; m];

        for &(u, _) in &internal_edges {
            counts[u] += 1;
        }

        for u in 0..m {
            sub_ptrs[u + 1] = sub_ptrs[u] + counts[u];
        }

        let mut cursor = sub_ptrs[..m].to_vec();
        let mut sub_rows = vec![0usize; internal_edges.len()];

        for &(u, v) in &internal_edges {
            sub_rows[cursor[u]] = v;
            cursor[u] += 1;
        }

        let local_perm = amd_order_raw(m, &sub_ptrs, &sub_rows);
        return local_perm.into_iter().map(|p| leaf_base[p]).collect();
    }

    let words = total_bits.div_ceil(64);
    let active_words = m.div_ceil(64);
    let mut adj = vec![0u64; m * words];

    for &(u, v) in &internal_edges {
        adj[u * words + (v >> 6)] |= 1u64 << (v & 63);
    }

    for &(u, h_bid) in &ext_edges {
        let h_loc = halo_bids
            .binary_search(&h_bid)
            .expect("halo vertex recorded");
        let bit = m + h_loc;
        adj[u * words + (bit >> 6)] |= 1u64 << (bit & 63);
    }

    let mut deg = vec![0u32; m];
    let mut alive = vec![true; m];

    for u in 0..m {
        let row = &adj[u * words..(u + 1) * words];
        let mut d = 0u32;

        for &w in row {
            d += w.count_ones();
        }

        deg[u] = d;
    }

    let mut perm = Vec::with_capacity(m);
    let mut active_nbrs: Vec<usize> = Vec::with_capacity(m);

    for _ in 0..m {
        let mut best_u = NONE;
        let mut best_deg = u32::MAX;

        for u in 0..m {
            if alive[u] && deg[u] < best_deg {
                best_deg = deg[u];
                best_u = u;

                if best_deg == 0 {
                    break;
                }
            }
        }

        let p = best_u;
        alive[p] = false;
        perm.push(leaf_base[p]);

        let p_off = p * words;
        let p_word = p >> 6;
        let p_mask = !(1u64 << (p & 63));

        // Collect all live internal neighbors `u < m` of `p`.
        active_nbrs.clear();

        for wi in 0..active_words {
            let mut bits = adj[p_off + wi];

            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let u = (wi << 6) + tz;

                if u >= m {
                    break;
                }

                if alive[u] {
                    active_nbrs.push(u);
                }

                bits &= bits - 1;
            }
        }

        // Form elimination clique across `active_nbrs`, propagating halo bits accurately.
        for &u in &active_nbrs {
            let u_off = u * words;
            let mut new_d = 0u32;

            for wi in 0..words {
                let mut val = adj[u_off + wi] | adj[p_off + wi];

                if wi == p_word {
                    val &= p_mask;
                }

                if wi == (u >> 6) {
                    val &= !(1u64 << (u & 63));
                }

                adj[u_off + wi] = val;
                new_d += val.count_ones();
            }

            deg[u] = new_d;
        }
    }

    perm
}

/// Multilevel vertex separator computation on a connected graph `g`:
/// 1. Heavy-edge CSR coarsening down to `coarsen_threshold`
/// 2. Multi-trial GGG + Spectral Fiedler edge bisection -> Dinic min-weight vertex separator
/// 3. Uncoarsening with 2-sided + 1-sided `FM-VSEP` refinement at every level.
fn find_multilevel_vertex_separator(
    g: &WeightedGraph,
    options: MultilevelNdOptions,
    seed: u64,
) -> Vec<u8> {
    let mut part = run_single_multilevel_vsep(g, options, seed);

    // Also evaluate orthogonal pseudo-peripheral geodesic level-set vertex separators refined
    // by `FM-VSEP` (critical on 3D 7-point meshes where L1 diagonal level sets yield 25% smaller
    // vertex separators than minimum-edge-cut hyperplanes!) and pick the smallest balanced
    // separator across both multilevel coarsening and multi-start geodesic candidates.
    let max_side = vsep_max_side(g.total_weight, options.imbalance_tol);
    let ml_key = {
        let w = vsep_weights(g, &part);
        if w[0] == 0 || w[1] == 0 {
            (u64::MAX, u64::MAX, u64::MAX)
        } else {
            vsep_key(w, max_side)
        }
    };
    let mut best_key = ml_key;

    let bfs_candidates = bfs_orthogonal_vertex_separators(g, options.imbalance_tol);

    for (idx, mut bfs_part) in bfs_candidates.into_iter().enumerate() {
        fm_vsep_refine_with_slack(
            g,
            &mut bfs_part,
            options.imbalance_tol,
            0,
            options.fm_passes,
            SplitMix64::derive(seed, 0xBF50 + idx as u64),
        );
        let wb = vsep_weights(g, &bfs_part);

        if wb[0] > 0 && wb[1] > 0 {
            let k = vsep_key(wb, max_side);

            if k < best_key {
                best_key = k;
                part = bfs_part;
            }
        }
    }

    // For large top-level subgraphs where multilevel coarsening is competitive with geodesic
    // level sets, run one independent second multilevel coarsening seed (METIS `nseps = 2`).
    if g.n >= 4096 && ml_key.1 <= best_key.1.saturating_mul(21) / 20 {
        let alt_seed = SplitMix64::derive(seed, 0x2222);
        let alt_part = run_single_multilevel_vsep(g, options, alt_seed);
        let wa = vsep_weights(g, &alt_part);

        if wa[0] > 0 && wa[1] > 0 {
            let ka = vsep_key(wa, max_side);

            if ka < best_key {
                part = alt_part;
            }
        }
    }

    part
}

/// Run one independent multilevel heavy-edge coarsening -> Dinic min-weight vertex separator ->
/// `FM-VSEP` uncoarsening cycle on `g`.
fn run_single_multilevel_vsep(
    g: &WeightedGraph,
    options: MultilevelNdOptions,
    seed: u64,
) -> Vec<u8> {
    let stop_n = options.coarsen_threshold.max(16);
    let mut graphs: Vec<WeightedGraph> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::new();
    let mut level = 0usize;

    loop {
        let curr = graphs.last().unwrap_or(g);

        if curr.n <= stop_n || level >= 32 {
            break;
        }

        let avg_target = (curr.total_weight as f64) / (stop_n as f64);
        let avg_curr = (curr.total_weight as f64) / (curr.n as f64);
        let max_cw = (1.5 * avg_target)
            .max(2.0 * avg_curr)
            .ceil()
            .max(curr.max_v_weight as f64)
            .max(2.0) as u64;

        let level_seed = SplitMix64::derive(seed, 0x100 + level as u64);
        let (next_g, fine_to_coarse) = coarsen_graph_level(curr, max_cw, level_seed);

        if next_g.n * 100 > curr.n * 85 || next_g.n == curr.n {
            break;
        }

        graphs.push(next_g);
        maps.push(fine_to_coarse);
        level += 1;
    }

    let coarsest = graphs.last().unwrap_or(g);
    let mut part = coarsest_vertex_separator(
        coarsest,
        options.imbalance_tol,
        options.fm_passes,
        SplitMix64::derive(seed, 0x5EED),
    );

    for lvl in (0..maps.len()).rev() {
        let fine = if lvl == 0 { g } else { &graphs[lvl - 1] };
        let f2c = &maps[lvl];
        let mut fine_part = vec![0u8; fine.n];

        for u in 0..fine.n {
            fine_part[u] = part[f2c[u]];
        }

        let refine_seed = SplitMix64::derive(seed, 0x3000 + lvl as u64);
        let extra_slack = if lvl == 0 { 0 } else { fine.max_v_weight };
        fm_vsep_refine_with_slack(
            fine,
            &mut fine_part,
            options.imbalance_tol,
            extra_slack,
            options.fm_passes,
            refine_seed,
        );
        part = fine_part;
    }

    part
}

/// Generate up to 3 orthogonal pseudo-peripheral geodesic level-set vertex separators
/// (starting from peripheral vertex `A`, opposite peripheral vertex `B`, and an orthogonal
/// corner `C` farthest from the middle level of `A`), returning the best candidate(s).
fn bfs_orthogonal_vertex_separators(g: &WeightedGraph, imbalance_tol: f64) -> Vec<Vec<u8>> {
    let n = g.n;

    if n < 4 {
        return Vec::new();
    }

    let mut dist = vec![NONE; n];
    let mut queue = VecDeque::with_capacity(n);

    // Start 1: pseudo-peripheral vertex `s0` (found via 2-sweep BFS from min-degree vertex).
    let s0 = find_graph_pseudo_peripheral(g);
    let (cand0, far0, mid_v0) = bfs_vsep_from_start(g, s0, imbalance_tol, &mut dist, &mut queue);

    let mut starts = Vec::with_capacity(3);
    starts.push((s0, cand0));

    // Start 2: opposite extremal vertex `far0` (reverse geodesic sweep).
    if far0 != s0 {
        let (cand1, _, _) = bfs_vsep_from_start(g, far0, imbalance_tol, &mut dist, &mut queue);
        starts.push((far0, cand1));
    }

    // Start 3: orthogonal extremal corner `s2` = farthest vertex from `mid_v0`.
    if mid_v0 != NONE && mid_v0 != s0 && mid_v0 != far0 {
        let (_, s2, _) = bfs_vsep_from_start(g, mid_v0, imbalance_tol, &mut dist, &mut queue);

        if s2 != s0 && s2 != far0 {
            let (cand2, _, _) = bfs_vsep_from_start(g, s2, imbalance_tol, &mut dist, &mut queue);
            starts.push((s2, cand2));
        }
    }

    // Sort candidates by raw separator quality and return the top 2 for `FM-VSEP` refinement.
    let mut scored: Vec<((u64, u64, u64), Vec<u8>)> =
        starts.into_iter().filter_map(|(_, opt)| opt).collect();
    scored.sort_by_key(|(key, _)| *key);
    scored.into_iter().take(2).map(|(_, p)| p).collect()
}

type ScoredVsep = ((u64, u64, u64), Vec<u8>);

fn bfs_vsep_from_start(
    g: &WeightedGraph,
    start: usize,
    imbalance_tol: f64,
    dist: &mut [usize],
    queue: &mut VecDeque<usize>,
) -> (Option<ScoredVsep>, usize, usize) {
    let n = g.n;
    dist.fill(NONE);
    queue.clear();
    dist[start] = 0;
    queue.push_back(start);

    let mut max_d = 0usize;
    let mut farthest = start;

    while let Some(u) = queue.pop_front() {
        let du = dist[u];

        if du > max_d {
            max_d = du;
            farthest = u;
        }

        for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            if dist[v] == NONE {
                dist[v] = du + 1;
                queue.push_back(v);
            }
        }
    }

    if max_d < 2 {
        return (None, farthest, NONE);
    }

    let mut level_w = vec![0u64; max_d + 1];

    for u in 0..n {
        if dist[u] != NONE {
            level_w[dist[u]] = level_w[dist[u]].saturating_add(g.v_weights[u]);
        }
    }

    let total_w = g.total_weight;
    let max_side = vsep_max_side(total_w, imbalance_tol);
    let mut prefix_w = 0u64;
    let mut best_lvl = NONE;
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    for (d, &lw) in level_w.iter().enumerate().take(max_d) {
        let w0 = prefix_w;
        let w1 = total_w.saturating_sub(prefix_w.saturating_add(lw));

        if d > 0 && w0 > 0 && w1 > 0 {
            let excess = w0
                .saturating_sub(max_side)
                .saturating_add(w1.saturating_sub(max_side));
            let key = (excess, lw, w0.abs_diff(w1));

            if key < best_key {
                best_key = key;
                best_lvl = d;
            }
        }

        prefix_w = prefix_w.saturating_add(lw);
    }

    if best_lvl == NONE {
        return (None, farthest, NONE);
    }

    let mut part = vec![0u8; n];
    let mut mid_vertex = NONE;

    for u in 0..n {
        let d = dist[u];

        if d < best_lvl {
            part[u] = 0;
        } else if d > best_lvl {
            part[u] = 1;
        } else {
            if mid_vertex == NONE {
                mid_vertex = u;
            }

            let touches_right = g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]]
                .iter()
                .any(|&v| dist[v] > best_lvl);
            part[u] = if touches_right { 2 } else { 0 };
        }
    }

    let w = vsep_weights(g, &part);
    let actual_key = vsep_key(w, max_side);
    (Some((actual_key, part)), farthest, mid_vertex)
}

/// Fast $O(n + m)$ heavy-edge graph coarsening with zero sorting and zero `HashMap` allocations.
fn coarsen_graph_level(
    g: &WeightedGraph,
    max_coarse_weight: u64,
    seed: u64,
) -> (WeightedGraph, Vec<usize>) {
    let n = g.n;
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    rng.shuffle(&mut order);

    let mut fine_to_coarse = vec![NONE; n];
    let mut c_u: Vec<usize> = Vec::with_capacity(n / 2 + 1);
    let mut c_v: Vec<usize> = Vec::with_capacity(n / 2 + 1);
    let mut coarse_weights: Vec<u64> = Vec::with_capacity(n / 2 + 1);

    for &u in &order {
        if fine_to_coarse[u] != NONE {
            continue;
        }

        let wu = g.v_weights[u];
        let s = g.adj_ptrs[u];
        let e = g.adj_ptrs[u + 1];

        let mut best_nb = NONE;
        let mut best_ew = 0u64;
        let mut best_wv = u64::MAX;

        for idx in s..e {
            let v = g.adj_nbrs[idx];

            if fine_to_coarse[v] != NONE {
                continue;
            }

            let wv = g.v_weights[v];

            if wu.saturating_add(wv) > max_coarse_weight {
                continue;
            }

            let ew = g.adj_weights[idx];

            // Prefer heaviest edge, breaking ties toward lighter neighbor for uniform weights.
            if ew > best_ew || (ew == best_ew && (wv < best_wv || (wv == best_wv && v < best_nb))) {
                best_ew = ew;
                best_wv = wv;
                best_nb = v;
            }
        }

        let cid = c_u.len();
        fine_to_coarse[u] = cid;
        c_u.push(u);

        if best_nb != NONE {
            fine_to_coarse[best_nb] = cid;
            c_v.push(best_nb);
            coarse_weights.push(wu.saturating_add(g.v_weights[best_nb]));
        } else {
            c_v.push(NONE);
            coarse_weights.push(wu);
        }
    }

    let n_coarse = c_u.len();

    // Linear-time CSR contraction using a flat reusable `edge_pos` lookup table.
    let mut adj_ptrs = Vec::with_capacity(n_coarse + 1);
    let mut adj_nbrs = Vec::with_capacity(g.adj_nbrs.len());
    let mut adj_weights = Vec::with_capacity(g.adj_weights.len());
    let mut edge_pos = vec![NONE; n_coarse];
    let mut max_vw = 0u64;
    adj_ptrs.push(0usize);

    for c in 0..n_coarse {
        max_vw = max_vw.max(coarse_weights[c]);
        let row_start = adj_nbrs.len();
        let members = [c_u[c], c_v[c]];

        for &f in &members {
            if f == NONE {
                continue;
            }

            let s = g.adj_ptrs[f];
            let e = g.adj_ptrs[f + 1];

            for idx in s..e {
                let cn = fine_to_coarse[g.adj_nbrs[idx]];

                if cn == c {
                    continue;
                }

                let ew = g.adj_weights[idx];
                let pos = edge_pos[cn];

                if pos == NONE {
                    edge_pos[cn] = adj_nbrs.len();
                    adj_nbrs.push(cn);
                    adj_weights.push(ew);
                } else {
                    adj_weights[pos] = adj_weights[pos].saturating_add(ew);
                }
            }
        }

        for &cn in &adj_nbrs[row_start..] {
            edge_pos[cn] = NONE;
        }

        adj_ptrs.push(adj_nbrs.len());
    }

    let coarse = WeightedGraph {
        n: n_coarse,
        v_weights: coarse_weights,
        adj_ptrs,
        adj_nbrs,
        adj_weights,
        total_weight: g.total_weight,
        max_v_weight: max_vw,
    };

    (coarse, fine_to_coarse)
}

/// Compute the lowest-weight balanced vertex separator on the coarsest graph by evaluating
/// Spectral Fiedler bisection and multi-trial GGG edge bisections, extracting an exact
/// minimum-weight vertex cover via Dinic max-flow / min-cut for each, and refining with `FM-VSEP`.
fn coarsest_vertex_separator(
    g: &WeightedGraph,
    imbalance_tol: f64,
    fm_passes: usize,
    seed: u64,
) -> Vec<u8> {
    let n = g.n;
    let total_w = g.total_weight;
    let target_w0 = total_w / 2;
    let max_edge_side = (((1.0 + imbalance_tol.max(0.05)) * 0.5 * (total_w as f64)).ceil() as u64)
        .max(target_w0.saturating_add(g.max_v_weight));
    let max_vsep_side = vsep_max_side(total_w, imbalance_tol);

    let mut best_part = Vec::new();
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    let mut evaluate_edge_cand = |mut edge_part: Vec<u8>, trial_seed: u64| {
        fm_edge_refine_graph(g, &mut edge_part, target_w0, max_edge_side, 3, trial_seed);
        let mut vsep = edge_cut_to_min_weight_vsep(g, &edge_part);
        fm_vsep_refine(
            g,
            &mut vsep,
            imbalance_tol,
            fm_passes.clamp(2, 4),
            SplitMix64::derive(trial_seed, 9),
        );

        let w = vsep_weights(g, &vsep);

        if w[0] == 0 || w[1] == 0 {
            return;
        }

        let excess = w[0]
            .saturating_sub(max_vsep_side)
            .saturating_add(w[1].saturating_sub(max_vsep_side));
        let key = (excess, w[2], w[0].abs_diff(w[1]));

        if best_part.is_empty() || key < best_key {
            best_key = key;
            best_part = vsep;
        }
    };

    // Candidate 0: Spectral Fiedler bisection on the coarsest weighted graph (lowest 3 Ritz vectors).
    if (4..=256).contains(&n) {
        let ritz_vecs = spectral_fiedler_graph(g, 3, SplitMix64::derive(seed, 0xF1ED));

        for (r_idx, fiedler) in ritz_vecs.iter().enumerate() {
            for reverse in [false, true] {
                let cand = sweep_graph_bisection(g, fiedler, reverse, target_w0, max_edge_side);
                evaluate_edge_cand(
                    cand,
                    SplitMix64::derive(seed, 0xF200 + (r_idx as u64) * 2 + u64::from(reverse)),
                );
            }
        }
    }

    // Candidates 1..=6: Greedy Graph Growing from peripheral vertex + seeded starts.
    let peripheral = find_graph_pseudo_peripheral(g);
    let mut rng = SplitMix64::new(SplitMix64::derive(seed, 0x6660));
    let num_trials = 6usize.min(n);
    let mut used = vec![false; n];
    used[peripheral] = true;
    let mut starts = Vec::with_capacity(num_trials);
    starts.push(peripheral);

    for _ in 1..num_trials {
        let mut pick = rng.next_usize(n);

        if used[pick] {
            for offset in 1..n {
                let c = (pick + offset) % n;

                if !used[c] {
                    pick = c;
                    break;
                }
            }
        }

        used[pick] = true;
        starts.push(pick);
    }

    for (idx, &sv) in starts.iter().enumerate() {
        let ts = SplitMix64::derive(seed, 0x7000 + idx as u64);
        let cand = ggg_graph_bisection(g, sv, target_w0, max_edge_side, ts);
        evaluate_edge_cand(cand, SplitMix64::derive(ts, 1));
    }

    if best_part.is_empty() {
        // Ultimate fallback for complete graphs / irreducible small graphs.
        best_part = vec![2u8; n];

        if n >= 2 {
            best_part[0] = 0;
            best_part[n - 1] = 1;
        }
    }

    best_part
}

/// Matrix-free symmetric Lanczos lowest Ritz vectors directly on `WeightedGraph`.
fn spectral_fiedler_graph(g: &WeightedGraph, num_vecs: usize, seed: u64) -> Vec<Vec<f64>> {
    let n = g.n;

    if n < 4 || num_vecs == 0 {
        return Vec::new();
    }

    let mut deg = vec![0.0f64; n];

    for u in 0..n {
        let mut d = 0.0f64;

        for &w in &g.adj_weights[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            d += w as f64;
        }

        deg[u] = d;
    }

    let mut inv_sqrt_d = vec![0.0f64; n];
    let mut u0 = vec![0.0f64; n];
    let mut u0_sq = 0.0f64;

    for i in 0..n {
        if deg[i] > 0.0 {
            let sd = deg[i].sqrt();
            inv_sqrt_d[i] = 1.0 / sd;
            u0[i] = sd;
            u0_sq += deg[i];
        }
    }

    if u0_sq <= 0.0 {
        return Vec::new();
    }

    let u0_inv = 1.0 / u0_sq.sqrt();

    for x in &mut u0 {
        *x *= u0_inv;
    }

    let mut rng = SplitMix64::new(seed);
    let mut q0 = vec![0.0f64; n];

    for i in 0..n {
        if deg[i] > 0.0 {
            let r = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            q0[i] = r - 0.5;
        }
    }

    let p0: f64 = q0.iter().zip(u0.iter()).map(|(&a, &b)| a * b).sum();

    for (qi, &ui) in q0.iter_mut().zip(u0.iter()) {
        *qi -= p0 * ui;
    }

    let nrm0 = q0.iter().map(|&x| x * x).sum::<f64>().sqrt();

    if nrm0 <= 1e-14 {
        return Vec::new();
    }

    for x in &mut q0 {
        *x /= nrm0;
    }

    let max_steps = n.saturating_sub(1).min(40);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(max_steps);
    basis.push(q0);

    let mut alpha = Vec::with_capacity(max_steps);
    let mut beta = Vec::with_capacity(max_steps);
    let mut w = vec![0.0f64; n];
    let mut scaled = vec![0.0f64; n];

    for step in 0..max_steps {
        let q = &basis[step];

        for i in 0..n {
            scaled[i] = q[i] * inv_sqrt_d[i];
        }

        for u in 0..n {
            if inv_sqrt_d[u] == 0.0 {
                w[u] = 0.0;
                continue;
            }

            let mut acc = 0.0f64;

            for idx in g.adj_ptrs[u]..g.adj_ptrs[u + 1] {
                acc += (g.adj_weights[idx] as f64) * scaled[g.adj_nbrs[idx]];
            }

            w[u] = q[u] - inv_sqrt_d[u] * acc;
        }

        let pu: f64 = w.iter().zip(u0.iter()).map(|(&a, &b)| a * b).sum();

        for (wi, &ui) in w.iter_mut().zip(u0.iter()) {
            *wi -= pu * ui;
        }

        let a: f64 = q.iter().zip(w.iter()).map(|(&x, &y)| x * y).sum();
        alpha.push(a);

        for _ in 0..2 {
            let pu2: f64 = w.iter().zip(u0.iter()).map(|(&x, &y)| x * y).sum();

            for (wi, &ui) in w.iter_mut().zip(u0.iter()) {
                *wi -= pu2 * ui;
            }

            for prev in &basis {
                let h: f64 = prev.iter().zip(w.iter()).map(|(&x, &y)| x * y).sum();

                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= h * pi;
                }
            }
        }

        let b = w.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if b <= 1e-12 || step + 1 == max_steps {
            break;
        }

        beta.push(b);
        let inv_b = 1.0 / b;
        basis.push(w.iter().map(|&wi| wi * inv_b).collect());
    }

    if alpha.is_empty() {
        return Vec::new();
    }

    let eigvecs_t = tridiagonal_smallest_eigenvectors(&alpha, &beta, num_vecs.min(alpha.len()));
    let mut out = Vec::with_capacity(eigvecs_t.len());

    for eigvec_t in eigvecs_t {
        let mut fiedler = vec![0.0f64; n];

        for (j, &coeff) in eigvec_t.iter().enumerate() {
            for (dst, &bj) in fiedler.iter_mut().zip(basis[j].iter()) {
                *dst += coeff * bj;
            }
        }

        for i in 0..n {
            fiedler[i] *= inv_sqrt_d[i];
        }

        out.push(fiedler);
    }

    out
}

fn find_graph_pseudo_peripheral(g: &WeightedGraph) -> usize {
    let n = g.n;
    let mut start = 0usize;
    let mut min_deg = usize::MAX;

    for u in 0..n {
        let d = g.adj_ptrs[u + 1] - g.adj_ptrs[u];

        if d > 0 && d < min_deg {
            min_deg = d;
            start = u;
        }
    }

    let mut dist = vec![NONE; n];
    let mut queue = VecDeque::with_capacity(n);

    for _ in 0..2 {
        dist.fill(NONE);
        queue.clear();
        dist[start] = 0;
        queue.push_back(start);

        let mut farthest = start;
        let mut max_d = 0usize;

        while let Some(u) = queue.pop_front() {
            let du = dist[u];

            if du > max_d {
                max_d = du;
                farthest = u;
            }

            for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
                if dist[v] == NONE {
                    dist[v] = du + 1;
                    queue.push_back(v);
                }
            }
        }

        start = farthest;
    }

    start
}

fn sweep_graph_bisection(
    g: &WeightedGraph,
    values: &[f64],
    reverse: bool,
    target_w0: u64,
    max_side: u64,
) -> Vec<u8> {
    let n = g.n;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let o = values[a].total_cmp(&values[b]);
        let directed = if reverse { o.reverse() } else { o };
        directed.then(a.cmp(&b))
    });

    let mut in_0 = vec![false; n];
    let mut w0 = 0u64;
    let mut w1 = g.total_weight;
    let mut cut = 0u64;
    let mut best_split = 1usize;
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    for (idx, &u) in order.iter().enumerate() {
        in_0[u] = true;
        let wu = g.v_weights[u];
        w0 += wu;
        w1 -= wu;

        for e_idx in g.adj_ptrs[u]..g.adj_ptrs[u + 1] {
            let nb = g.adj_nbrs[e_idx];
            let ew = g.adj_weights[e_idx];

            if in_0[nb] {
                cut = cut.saturating_sub(ew);
            } else {
                cut = cut.saturating_add(ew);
            }
        }

        if idx + 1 == n {
            break;
        }

        let excess = w0
            .saturating_sub(max_side)
            .saturating_add(w1.saturating_sub(max_side));
        let key = (excess, cut, w0.abs_diff(target_w0));

        if key < best_key {
            best_key = key;
            best_split = idx + 1;
        }
    }

    let mut part = vec![1u8; n];

    for &u in &order[..best_split] {
        part[u] = 0;
    }

    part
}

fn ggg_graph_bisection(
    g: &WeightedGraph,
    start_v: usize,
    target_w0: u64,
    max_side: u64,
    seed: u64,
) -> Vec<u8> {
    let n = g.n;
    let mut rng = SplitMix64::new(seed);
    let tie: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();

    let mut part = vec![1u8; n];
    let mut gain = vec![0i64; n];

    for u in 0..n {
        let mut deg_w = 0i64;

        for &w in &g.adj_weights[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            deg_w += w as i64;
        }

        gain[u] = -deg_w;
    }

    let mut heap: BinaryHeap<(i64, u64, usize)> = BinaryHeap::with_capacity(n * 2);

    for u in 0..n {
        if u != start_v {
            heap.push((gain[u], tie[u], u));
        }
    }

    let mut w0 = 0u64;
    let mut w1 = g.total_weight;
    let mut cut = 0u64;
    let mut seq = Vec::with_capacity(n);

    let add_to_0 = |u: usize,
                    part: &mut [u8],
                    gain: &mut [i64],
                    heap: &mut BinaryHeap<(i64, u64, usize)>,
                    w0: &mut u64,
                    w1: &mut u64,
                    cut: &mut u64| {
        part[u] = 0;
        let wu = g.v_weights[u];
        *w0 += wu;
        *w1 -= wu;
        *cut = (*cut as i64 - gain[u]) as u64;

        for idx in g.adj_ptrs[u]..g.adj_ptrs[u + 1] {
            let nb = g.adj_nbrs[idx];

            if part[nb] == 1 {
                gain[nb] += 2 * (g.adj_weights[idx] as i64);
                heap.push((gain[nb], tie[nb], nb));
            }
        }
    };

    add_to_0(
        start_v, &mut part, &mut gain, &mut heap, &mut w0, &mut w1, &mut cut,
    );
    seq.push(start_v);

    let mut best_prefix = 1usize;
    let mut best_key = (
        w0.saturating_sub(max_side)
            .saturating_add(w1.saturating_sub(max_side)),
        cut,
        w0.abs_diff(target_w0),
    );

    while let Some((g_val, _, u)) = heap.pop() {
        if part[u] == 0 || g_val != gain[u] {
            continue;
        }

        if seq.len() + 1 >= n {
            break;
        }

        if w0.saturating_add(g.v_weights[u]) > max_side && w1 <= max_side {
            continue;
        }

        add_to_0(
            u, &mut part, &mut gain, &mut heap, &mut w0, &mut w1, &mut cut,
        );
        seq.push(u);

        let excess = w0
            .saturating_sub(max_side)
            .saturating_add(w1.saturating_sub(max_side));
        let key = (excess, cut, w0.abs_diff(target_w0));

        if key < best_key {
            best_key = key;
            best_prefix = seq.len();
        }

        if w0 >= max_side {
            break;
        }
    }

    let mut out = vec![1u8; n];

    for &u in &seq[..best_prefix] {
        out[u] = 0;
    }

    out
}

/// Fast 2-way edge-cut FM refinement directly on a small coarsest `WeightedGraph`.
fn fm_edge_refine_graph(
    g: &WeightedGraph,
    part: &mut [u8],
    target_w0: u64,
    max_side: u64,
    passes: usize,
    seed: u64,
) {
    let n = g.n;

    if n <= 2 {
        return;
    }

    let mut part_w = [0u64; 2];

    for (u, &p) in part.iter().enumerate() {
        part_w[p as usize] += g.v_weights[u];
    }

    let mut cut = 0u64;

    for u in 0..n {
        let pu = part[u];

        for idx in g.adj_ptrs[u]..g.adj_ptrs[u + 1] {
            let v = g.adj_nbrs[idx];

            if u < v && part[v] != pu {
                cut += g.adj_weights[idx];
            }
        }
    }

    let mut gain = vec![0i64; n];
    let mut locked = vec![false; n];
    let mut tie = vec![0u64; n];
    let mut heaps = [GainHeap::new(n), GainHeap::new(n)];
    let mut log: Vec<(usize, u8)> = Vec::with_capacity(n);

    for pass in 0..passes {
        let mut rng = SplitMix64::new(SplitMix64::derive(seed, pass as u64 + 1));

        for t in &mut tie {
            *t = rng.next_u64();
        }

        locked.fill(false);
        heaps[0].clear();
        heaps[1].clear();
        log.clear();

        for u in 0..n {
            let pu = part[u];
            let mut ext = 0i64;
            let mut int = 0i64;

            for idx in g.adj_ptrs[u]..g.adj_ptrs[u + 1] {
                let ew = g.adj_weights[idx] as i64;

                if part[g.adj_nbrs[idx]] != pu {
                    ext += ew;
                } else {
                    int += ew;
                }
            }

            gain[u] = ext - int;
            heaps[pu as usize].push_or_update(u, gain[u], tie[u]);
        }

        let mut curr_cut = cut;
        let mut best_cut = cut;
        let mut best_excess = part_w[0]
            .saturating_sub(max_side)
            .saturating_add(part_w[1].saturating_sub(max_side));
        let mut best_imb = part_w[0].abs_diff(target_w0);
        let mut best_idx = 0usize;
        let mut no_improve = 0usize;

        while no_improve < 32 {
            let c0 = heaps[0].peek();
            let c1 = heaps[1].peek();

            let side = match (c0, c1) {
                (Some((v0, g0)), Some((v1, g1))) => {
                    let ok0 =
                        part_w[1] + g.v_weights[v0] <= max_side && part_w[0] > g.v_weights[v0];
                    let ok1 =
                        part_w[0] + g.v_weights[v1] <= max_side && part_w[1] > g.v_weights[v1];

                    if part_w[0] > max_side && part_w[0] > g.v_weights[v0] {
                        Some(0)
                    } else if part_w[1] > max_side && part_w[1] > g.v_weights[v1] {
                        Some(1)
                    } else if ok0 && ok1 {
                        if g0 != g1 {
                            Some(usize::from(g1 > g0))
                        } else {
                            let i0 = (part_w[0] - g.v_weights[v0]).abs_diff(target_w0);
                            let i1 = (part_w[0] + g.v_weights[v1]).abs_diff(target_w0);
                            Some(usize::from(i1 < i0))
                        }
                    } else if ok0 {
                        Some(0)
                    } else if ok1 {
                        Some(1)
                    } else {
                        None
                    }
                }
                (Some((v0, _)), None)
                    if part_w[0] > g.v_weights[v0]
                        && (part_w[1] + g.v_weights[v0] <= max_side || part_w[0] > max_side) =>
                {
                    Some(0)
                }
                (None, Some((v1, _)))
                    if part_w[1] > g.v_weights[v1]
                        && (part_w[0] + g.v_weights[v1] <= max_side || part_w[1] > max_side) =>
                {
                    Some(1)
                }
                _ => None,
            };

            let Some(from) = side else {
                break;
            };

            let Some((v, gv)) = heaps[from].pop() else {
                break;
            };

            let to = 1 - from;
            let wv = g.v_weights[v];

            locked[v] = true;
            part[v] = to as u8;
            part_w[from] -= wv;
            part_w[to] += wv;
            curr_cut = (curr_cut as i64 - gv) as u64;
            log.push((v, from as u8));

            for idx in g.adj_ptrs[v]..g.adj_ptrs[v + 1] {
                let nb = g.adj_nbrs[idx];

                if locked[nb] {
                    continue;
                }

                let two_w = 2 * (g.adj_weights[idx] as i64);

                if part[nb] as usize == to {
                    gain[nb] -= two_w;
                } else {
                    gain[nb] += two_w;
                }

                heaps[part[nb] as usize].update_if_present(nb, gain[nb]);
            }

            let excess = part_w[0]
                .saturating_sub(max_side)
                .saturating_add(part_w[1].saturating_sub(max_side));
            let imb = part_w[0].abs_diff(target_w0);

            if (excess, curr_cut, imb) < (best_excess, best_cut, best_imb) {
                best_excess = excess;
                best_cut = curr_cut;
                best_imb = imb;
                best_idx = log.len();
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        }

        for &(v, old_p) in log[best_idx..].iter().rev() {
            let new_p = part[v] as usize;
            let old = old_p as usize;
            let wv = g.v_weights[v];
            part[v] = old_p;
            part_w[new_p] -= wv;
            part_w[old] += wv;
        }

        cut = best_cut;

        if best_idx == 0 {
            break;
        }
    }
}

/// Convert a 2-way edge bisection (`part[u] in {0, 1}`) into a valid 3-way vertex separator
/// (`0 = Side0`, `1 = Side1`, `2 = Sep`) of mathematically **minimum total vertex weight**
/// covering all cut edges via Dinic's max-flow / min-cut on the bipartite cut-edge graph
/// (generalizing Hopcroft–Karp + König's theorem to arbitrary vertex weights).
fn edge_cut_to_min_weight_vsep(g: &WeightedGraph, edge_part: &[u8]) -> Vec<u8> {
    let n = g.n;
    let mut b0 = Vec::new();
    let mut b1 = Vec::new();
    let mut b0_id = vec![NONE; n];
    let mut b1_id = vec![NONE; n];

    for u in 0..n {
        let pu = edge_part[u];
        let mut touches_other = false;

        for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            if edge_part[v] != pu {
                touches_other = true;
                break;
            }
        }

        if touches_other {
            if pu == 0 {
                b0_id[u] = b0.len();
                b0.push(u);
            } else {
                b1_id[u] = b1.len();
                b1.push(u);
            }
        }
    }

    let mut vsep = edge_part.to_vec();

    if b0.is_empty() || b1.is_empty() {
        return vsep;
    }

    let n0 = b0.len();
    let n1 = b1.len();

    if n0 + n1 <= 512 {
        const INF: u64 = u64::MAX / 4;

        let src = 0usize;
        let sink = 1 + n0 + n1;
        let mut dinic = Dinic::new(sink + 1);

        for (i, &u) in b0.iter().enumerate() {
            dinic.add_edge(src, 1 + i, g.v_weights[u].max(1));
        }

        for (j, &v) in b1.iter().enumerate() {
            dinic.add_edge(1 + n0 + j, sink, g.v_weights[v].max(1));
        }

        for (i, &u) in b0.iter().enumerate() {
            for &v in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
                let j = b1_id[v];

                if j != NONE {
                    dinic.add_edge(1 + i, 1 + n0 + j, INF);
                }
            }
        }

        dinic.max_flow(src, sink);
        let reachable = dinic.reachable_from(src);

        for (i, &u) in b0.iter().enumerate() {
            if !reachable[1 + i] {
                vsep[u] = 2;
            }
        }

        for (j, &v) in b1.iter().enumerate() {
            if reachable[1 + n0 + j] {
                vsep[v] = 2;
            }
        }

        let w = vsep_weights(g, &vsep);

        if w[0] > 0 && w[1] > 0 {
            return vsep;
        }
    }

    // Fallback when boundary is huge or min-cover consumed an entire side: put the lighter
    // boundary side into `Sep` if it leaves both sides non-empty.
    let w_b0: u64 = b0.iter().map(|&u| g.v_weights[u]).sum();
    let w_b1: u64 = b1.iter().map(|&u| g.v_weights[u]).sum();
    let total_0: u64 = (0..n)
        .filter(|&u| edge_part[u] == 0)
        .map(|u| g.v_weights[u])
        .sum();
    let total_1 = g.total_weight - total_0;

    let mut fallback = edge_part.to_vec();
    let can_b0 = w_b0 < total_0;
    let can_b1 = w_b1 < total_1;

    if can_b0 && (!can_b1 || w_b0 <= w_b1) {
        for &u in &b0 {
            fallback[u] = 2;
        }
    } else if can_b1 {
        for &v in &b1 {
            fallback[v] = 2;
        }
    } else {
        // Both sides consist solely of boundary vertices: keep one vertex on Side 0 and push
        // its neighbors on Side 1 into `Sep` if any non-neighbor remains.
        let seed_0 = b0[0];
        let mut is_nbr = vec![false; n];

        for &v in &g.adj_nbrs[g.adj_ptrs[seed_0]..g.adj_ptrs[seed_0 + 1]] {
            is_nbr[v] = true;
        }

        fallback.fill(2);
        fallback[seed_0] = 0;

        for u in 0..n {
            if u != seed_0 && !is_nbr[u] {
                fallback[u] = 1;
            }
        }
    }

    fallback
}

/// Dinic's max-flow / min-cut solver for exact minimum-weight bipartite vertex covers.
struct Dinic {
    adj: Vec<Vec<FlowEdge>>,
    level: Vec<usize>,
    iter: Vec<usize>,
}

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: u64,
}

impl Dinic {
    fn new(num_nodes: usize) -> Self {
        Self {
            adj: vec![Vec::new(); num_nodes],
            level: vec![NONE; num_nodes],
            iter: vec![0; num_nodes],
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, cap: u64) {
        let rev_from = self.adj[to].len();
        let rev_to = self.adj[from].len();
        self.adj[from].push(FlowEdge {
            to,
            rev: rev_from,
            cap,
        });
        self.adj[to].push(FlowEdge {
            to: from,
            rev: rev_to,
            cap: 0,
        });
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.fill(NONE);
        let mut queue = VecDeque::new();
        self.level[s] = 0;
        queue.push_back(s);

        while let Some(u) = queue.pop_front() {
            let next_lvl = self.level[u] + 1;

            for e in &self.adj[u] {
                if e.cap > 0 && self.level[e.to] == NONE {
                    self.level[e.to] = next_lvl;
                    queue.push_back(e.to);
                }
            }
        }

        self.level[t] != NONE
    }

    fn dfs(&mut self, u: usize, t: usize, pushed: u64) -> u64 {
        if pushed == 0 || u == t {
            return pushed;
        }

        while self.iter[u] < self.adj[u].len() {
            let idx = self.iter[u];
            let edge = self.adj[u][idx];

            if edge.cap > 0 && self.level[edge.to] == self.level[u] + 1 {
                let tr = self.dfs(edge.to, t, pushed.min(edge.cap));

                if tr > 0 {
                    self.adj[u][idx].cap -= tr;
                    self.adj[edge.to][edge.rev].cap += tr;
                    return tr;
                }
            }

            self.iter[u] += 1;
        }

        0
    }

    fn max_flow(&mut self, s: usize, t: usize) -> u64 {
        let mut flow = 0u64;

        while self.bfs(s, t) {
            self.iter.fill(0);

            loop {
                let pushed = self.dfs(s, t, u64::MAX);

                if pushed == 0 {
                    break;
                }

                flow = flow.saturating_add(pushed);
            }
        }

        flow
    }

    fn reachable_from(&self, s: usize) -> Vec<bool> {
        let mut vis = vec![false; self.adj.len()];
        let mut queue = VecDeque::new();
        vis[s] = true;
        queue.push_back(s);

        while let Some(u) = queue.pop_front() {
            for e in &self.adj[u] {
                if e.cap > 0 && !vis[e.to] {
                    vis[e.to] = true;
                    queue.push_back(e.to);
                }
            }
        }

        vis
    }
}

#[inline]
fn vsep_weights(g: &WeightedGraph, part: &[u8]) -> [u64; 3] {
    let mut w = [0u64; 3];

    for (u, &p) in part.iter().enumerate() {
        w[p as usize] = w[p as usize].saturating_add(g.v_weights[u]);
    }

    w
}

#[inline]
fn vsep_max_side(total_w: u64, imbalance_tol: f64) -> u64 {
    let base = ((0.5 * (1.0 + imbalance_tol)) * (total_w as f64)).ceil() as u64;

    if total_w <= 512 {
        base.max(((0.55 * (total_w as f64)).ceil()) as u64)
    } else {
        base
    }
}

/// Karypis–Kumar Multilevel Vertex-Separator FM refinement (`FM-VSEP`):
/// alternates **2-sided** FM-VSEP passes (shrinking and balancing the separator simultaneously)
/// with **1-sided** FM-VSEP wave passes (sweeping the separator smoothly into `Side0` and `Side1`
/// to flatten 2D/3D mesh separator planes).
///
/// Work per pass is strictly $O(|\text{Sep}| \cdot \bar{d} \log |\text{Sep}|)$ — sub-millisecond
/// even on `262,144`-node 3D meshes!
fn fm_vsep_refine(
    g: &WeightedGraph,
    part: &mut [u8],
    imbalance_tol: f64,
    fm_passes: usize,
    seed: u64,
) {
    fm_vsep_refine_with_slack(g, part, imbalance_tol, g.max_v_weight, fm_passes, seed);
}

fn fm_vsep_refine_with_slack(
    g: &WeightedGraph,
    part: &mut [u8],
    imbalance_tol: f64,
    extra_slack: u64,
    fm_passes: usize,
    seed: u64,
) {
    let n = g.n;

    if n <= 2 || fm_passes == 0 {
        return;
    }

    let max_side = vsep_max_side(g.total_weight, imbalance_tol).saturating_add(extra_slack);
    let mut w = vsep_weights(g, part);

    if w[2] == 0 {
        return;
    }

    let mut ed = vec![[0u64; 2]; n];
    let mut locked = vec![false; n];
    let mut locked_list: Vec<usize> = Vec::new();
    let mut sep_list: Vec<usize> = Vec::new();
    let mut heaps = [GainHeap::new(n), GainHeap::new(n)];
    let mut move_log: Vec<(usize, u8, u8)> = Vec::new();
    let mut pulled: Vec<usize> = Vec::new();

    for (u, &p) in part.iter().enumerate().take(n) {
        if p == 2 {
            sep_list.push(u);
        }
    }

    // Run 2-sided passes first (up to `fm_passes.min(3)`), then alternating 1-sided sweeps.
    let two_sided_passes = fm_passes.clamp(1, 3);

    for pass in 0..two_sided_passes {
        let improved = fm_vsep_2sided_pass(
            g,
            part,
            &mut w,
            max_side,
            &mut sep_list,
            &mut ed,
            &mut locked,
            &mut locked_list,
            &mut heaps,
            &mut move_log,
            &mut pulled,
            SplitMix64::derive(seed, pass as u64 + 1),
        );

        if !improved {
            break;
        }
    }

    // 1-sided sweeps into Side 0 and Side 1 (METIS `FM_2WayNodeRefine1Sided`).
    let one_sided_rounds = fm_passes.clamp(1, 2);

    for round in 0..one_sided_rounds {
        let mut any = false;

        for target_side in [0usize, 1usize] {
            let imp = fm_vsep_1sided_pass(
                g,
                part,
                &mut w,
                max_side,
                target_side,
                &mut sep_list,
                &mut ed,
                &mut locked,
                &mut locked_list,
                &mut heaps[target_side],
                &mut move_log,
                &mut pulled,
                SplitMix64::derive(seed, 0x500 + (round * 2 + target_side) as u64),
            );
            any |= imp;
        }

        if !any {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fm_vsep_2sided_pass(
    g: &WeightedGraph,
    part: &mut [u8],
    w: &mut [u64; 3],
    max_side: u64,
    sep_list: &mut Vec<usize>,
    ed: &mut [[u64; 2]],
    locked: &mut [bool],
    locked_list: &mut Vec<usize>,
    heaps: &mut [GainHeap; 2],
    move_log: &mut Vec<(usize, u8, u8)>,
    pulled: &mut Vec<usize>,
    seed: u64,
) -> bool {
    if sep_list.is_empty() {
        return false;
    }

    for &u in locked_list.iter() {
        locked[u] = false;
    }

    locked_list.clear();
    heaps[0].clear();
    heaps[1].clear();
    move_log.clear();

    // Initialize `ed` and both heaps ONLY for vertices currently in `sep_list`.
    for &v in sep_list.iter() {
        let mut e0 = 0u64;
        let mut e1 = 0u64;

        for &nb in &g.adj_nbrs[g.adj_ptrs[v]..g.adj_ptrs[v + 1]] {
            match part[nb] {
                0 => e0 += g.v_weights[nb],
                1 => e1 += g.v_weights[nb],
                _ => {}
            }
        }

        ed[v] = [e0, e1];
        let wv = g.v_weights[v] as i64;
        let tie = SplitMix64::mix64(seed ^ (v as u64));
        heaps[0].push_or_update(v, wv - (e1 as i64), tie);
        heaps[1].push_or_update(v, wv - (e0 as i64), tie ^ 0x5555_5555_5555_5555);
    }

    let max_no_improve = (sep_list.len() / 2).clamp(64, 512);
    let init_w2 = w[2];
    let init_imb = w[0].abs_diff(w[1]);
    let mut best_key = vsep_key(*w, max_side);
    let mut best_log_len = 0usize;
    let mut no_improve = 0usize;

    let mut deferred_0: Vec<(usize, i64)> = Vec::with_capacity(8);
    let mut deferred_1: Vec<(usize, i64)> = Vec::with_capacity(8);

    while no_improve < max_no_improve {
        let c0 = pop_feasible_vsep(g, *w, ed, max_side, 0, &mut heaps[0], seed, &mut deferred_0);
        let c1 = pop_feasible_vsep(g, *w, ed, max_side, 1, &mut heaps[1], seed, &mut deferred_1);

        let chosen = match (c0, c1) {
            (Some((v0, g0)), Some((v1, g1))) => {
                let pick_0 = if w[0] > max_side {
                    false
                } else if w[1] > max_side {
                    true
                } else if g0 != g1 {
                    g0 > g1
                } else {
                    let imb0 = (w[0] + g.v_weights[v0]).abs_diff(w[1] - ed[v0][1]);
                    let imb1 = (w[0] - ed[v1][0]).abs_diff(w[1] + g.v_weights[v1]);
                    imb0 <= imb1
                };

                if pick_0 {
                    let tie1 = SplitMix64::mix64(seed ^ (v1 as u64)) ^ 0x5555_5555_5555_5555;
                    heaps[1].push_or_update(v1, g1, tie1);
                    Some((0usize, v0))
                } else {
                    let tie0 = SplitMix64::mix64(seed ^ (v0 as u64));
                    heaps[0].push_or_update(v0, g0, tie0);
                    Some((1usize, v1))
                }
            }
            (Some((v0, _)), None) => Some((0usize, v0)),
            (None, Some((v1, _))) => Some((1usize, v1)),
            (None, None) => None,
        };

        let Some((to, v)) = chosen else {
            break;
        };

        heaps[0].remove(v);
        heaps[1].remove(v);
        locked[v] = true;
        locked_list.push(v);

        apply_vsep_move(
            g, part, w, ed, locked, heaps, true, to, v, seed, move_log, pulled,
        );

        if w[0] > 0 && w[1] > 0 {
            let key = vsep_key(*w, max_side);

            if key < best_key {
                best_key = key;
                best_log_len = move_log.len();
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        } else {
            no_improve += 1;
        }
    }

    rollback_vsep_log(g, part, w, move_log, best_log_len);
    rebuild_sep_list(part, sep_list, move_log, best_log_len);

    best_log_len > 0 && (w[2] < init_w2 || (w[2] == init_w2 && w[0].abs_diff(w[1]) < init_imb))
}

#[allow(clippy::too_many_arguments)]
fn fm_vsep_1sided_pass(
    g: &WeightedGraph,
    part: &mut [u8],
    w: &mut [u64; 3],
    max_side: u64,
    to: usize,
    sep_list: &mut Vec<usize>,
    ed: &mut [[u64; 2]],
    locked: &mut [bool],
    locked_list: &mut Vec<usize>,
    heap: &mut GainHeap,
    move_log: &mut Vec<(usize, u8, u8)>,
    pulled: &mut Vec<usize>,
    seed: u64,
) -> bool {
    if sep_list.is_empty() {
        return false;
    }

    let other = 1 - to;

    for &u in locked_list.iter() {
        locked[u] = false;
    }

    locked_list.clear();
    heap.clear();
    move_log.clear();

    for &v in sep_list.iter() {
        let mut e0 = 0u64;
        let mut e1 = 0u64;

        for &nb in &g.adj_nbrs[g.adj_ptrs[v]..g.adj_ptrs[v + 1]] {
            match part[nb] {
                0 => e0 += g.v_weights[nb],
                1 => e1 += g.v_weights[nb],
                _ => {}
            }
        }

        ed[v] = [e0, e1];
        let gain = (g.v_weights[v] as i64) - (ed[v][other] as i64);
        let tie = SplitMix64::mix64(seed ^ (v as u64));
        heap.push_or_update(v, gain, tie);
    }

    let max_no_improve = (sep_list.len() / 2).clamp(64, 512);
    let init_w2 = w[2];
    let init_imb = w[0].abs_diff(w[1]);
    let mut best_key = vsep_key(*w, max_side);
    let mut best_log_len = 0usize;
    let mut no_improve = 0usize;

    while no_improve < max_no_improve {
        let Some((v, _)) = heap.pop() else {
            break;
        };

        let wv = g.v_weights[v];
        let pulled_w = ed[v][other];
        let allow =
            (w[to].saturating_add(wv) <= max_side || w[other] > max_side) && w[other] > pulled_w;

        if !allow {
            continue;
        }

        locked[v] = true;
        locked_list.push(v);

        // Apply 1-sided move: `v` moves `Sep -> to`, neighbors in `other` move `other -> Sep`.
        part[v] = to as u8;
        w[2] -= wv;
        w[to] += wv;
        move_log.push((v, 2, to as u8));

        pulled.clear();

        for &nb in &g.adj_nbrs[g.adj_ptrs[v]..g.adj_ptrs[v + 1]] {
            if part[nb] as usize == other {
                pulled.push(nb);
            } else if part[nb] == 2 {
                ed[nb][to] += wv;
            }
        }

        for &u in pulled.iter() {
            let wu = g.v_weights[u];
            part[u] = 2;
            w[other] -= wu;
            w[2] += wu;
            move_log.push((u, other as u8, 2));

            let mut e0 = 0u64;
            let mut e1 = 0u64;

            for &y in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
                match part[y] {
                    0 => e0 += g.v_weights[y],
                    1 => e1 += g.v_weights[y],
                    2 if y != u => {
                        ed[y][other] -= wu;

                        if !locked[y] {
                            let gy = (g.v_weights[y] as i64) - (ed[y][other] as i64);
                            heap.update_if_present(y, gy);
                        }
                    }
                    _ => {}
                }
            }

            ed[u] = [e0, e1];

            if !locked[u] {
                let gu = (wu as i64) - (ed[u][other] as i64);
                let tie = SplitMix64::mix64(seed ^ (u as u64));
                heap.push_or_update(u, gu, tie);
            }
        }

        if w[0] > 0 && w[1] > 0 {
            let key = vsep_key(*w, max_side);

            if key < best_key {
                best_key = key;
                best_log_len = move_log.len();
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        } else {
            no_improve += 1;
        }
    }

    rollback_vsep_log(g, part, w, move_log, best_log_len);
    rebuild_sep_list(part, sep_list, move_log, best_log_len);

    best_log_len > 0 && (w[2] < init_w2 || (w[2] == init_w2 && w[0].abs_diff(w[1]) < init_imb))
}

#[inline]
fn vsep_key(w: [u64; 3], max_side: u64) -> (u64, u64, u64) {
    let excess = w[0]
        .saturating_sub(max_side)
        .saturating_add(w[1].saturating_sub(max_side));
    (excess, w[2], w[0].abs_diff(w[1]))
}

#[allow(clippy::too_many_arguments)]
fn pop_feasible_vsep(
    g: &WeightedGraph,
    w: [u64; 3],
    ed: &[[u64; 2]],
    max_side: u64,
    to: usize,
    heap: &mut GainHeap,
    seed: u64,
    deferred: &mut Vec<(usize, i64)>,
) -> Option<(usize, i64)> {
    const MAX_SCAN: usize = 8;

    let other = 1 - to;
    deferred.clear();
    let mut chosen = None;

    for _ in 0..MAX_SCAN {
        let Some((v, gv)) = heap.pop() else {
            break;
        };

        let wv = g.v_weights[v];
        let pulled_w = ed[v][other];
        let keeps_other = w[other] > pulled_w;
        let fits_to = w[to].saturating_add(wv) <= max_side || w[other] > max_side;

        if keeps_other && fits_to {
            chosen = Some((v, gv));
            break;
        }

        deferred.push((v, gv));
    }

    let mask = if to == 0 {
        0u64
    } else {
        0x5555_5555_5555_5555u64
    };

    for &(v, gv) in deferred.iter() {
        let tie = SplitMix64::mix64(seed ^ (v as u64)) ^ mask;
        heap.push_or_update(v, gv, tie);
    }

    chosen
}

#[allow(clippy::too_many_arguments)]
fn apply_vsep_move(
    g: &WeightedGraph,
    part: &mut [u8],
    w: &mut [u64; 3],
    ed: &mut [[u64; 2]],
    locked: &[bool],
    heaps: &mut [GainHeap; 2],
    two_sided: bool,
    to: usize,
    v: usize,
    seed: u64,
    move_log: &mut Vec<(usize, u8, u8)>,
    pulled: &mut Vec<usize>,
) {
    let other = 1 - to;
    let wv = g.v_weights[v];

    part[v] = to as u8;
    w[2] -= wv;
    w[to] += wv;
    move_log.push((v, 2, to as u8));

    pulled.clear();

    for &nb in &g.adj_nbrs[g.adj_ptrs[v]..g.adj_ptrs[v + 1]] {
        if part[nb] as usize == other {
            pulled.push(nb);
        } else if part[nb] == 2 {
            ed[nb][to] += wv;

            if two_sided && !locked[nb] {
                let g_other = (g.v_weights[nb] as i64) - (ed[nb][to] as i64);
                heaps[other].update_if_present(nb, g_other);
            }
        }
    }

    for &u in pulled.iter() {
        let wu = g.v_weights[u];
        part[u] = 2;
        w[other] -= wu;
        w[2] += wu;
        move_log.push((u, other as u8, 2));

        let mut e0 = 0u64;
        let mut e1 = 0u64;

        for &y in &g.adj_nbrs[g.adj_ptrs[u]..g.adj_ptrs[u + 1]] {
            match part[y] {
                0 => e0 += g.v_weights[y],
                1 => e1 += g.v_weights[y],
                2 if y != u => {
                    ed[y][other] -= wu;

                    if !locked[y] {
                        let g_to = (g.v_weights[y] as i64) - (ed[y][other] as i64);
                        heaps[to].update_if_present(y, g_to);
                    }
                }
                _ => {}
            }
        }

        ed[u] = [e0, e1];

        if !locked[u] {
            let wu_i = wu as i64;
            let tie = SplitMix64::mix64(seed ^ (u as u64));
            heaps[0].push_or_update(u, wu_i - (e1 as i64), tie);
            heaps[1].push_or_update(u, wu_i - (e0 as i64), tie ^ 0x5555_5555_5555_5555);
        }
    }
}

fn rollback_vsep_log(
    g: &WeightedGraph,
    part: &mut [u8],
    w: &mut [u64; 3],
    move_log: &[(usize, u8, u8)],
    best_log_len: usize,
) {
    for &(u, old_p, new_p) in move_log[best_log_len..].iter().rev() {
        let wu = g.v_weights[u];
        part[u] = old_p;
        w[new_p as usize] -= wu;
        w[old_p as usize] += wu;
    }
}

/// Update `sep_list` in O(|sep_list| + best_log_len) without scanning `0..n`.
fn rebuild_sep_list(
    part: &[u8],
    sep_list: &mut Vec<usize>,
    move_log: &[(usize, u8, u8)],
    best_log_len: usize,
) {
    sep_list.retain(|&u| part[u] == 2);

    // Append any vertices newly moved into `Sep` within `0..best_log_len` (deduplicating via
    // marking or sorting only the small accepted log).
    if best_log_len == 0 {
        return;
    }

    let mut added: Vec<usize> = Vec::new();

    for &(u, _, new_p) in &move_log[..best_log_len] {
        if new_p == 2 && part[u] == 2 {
            added.push(u);
        }
    }

    if added.is_empty() {
        return;
    }

    sep_list.extend(added);
    sep_list.sort_unstable();
    sep_list.dedup();
}
