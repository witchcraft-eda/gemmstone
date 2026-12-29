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

mod bisection;
pub(crate) mod constraints;
mod vsep_refine;

use bisection::*;
pub(crate) use constraints::multilevel_nd_group_constraints_raw;
use vsep_refine::*;
