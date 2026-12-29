//! Incomplete multilevel vertex-separator nested dissection group-constraint generator
//! for group-constrained AMD (`CAMD`) circuit ordering (arXiv:2411.14082v1).

use super::{
    WeightedGraph, build_symmetrized_sparse_graph, extract_subgraph,
    find_multilevel_vertex_separator,
};
use crate::index::SparseIndex;
use crate::order::multilevel::MultilevelNdOptions;
use crate::order::rng::{NONE, SplitMix64};
use std::collections::VecDeque;

/// Compute incomplete multilevel vertex-separator nested-dissection group constraints
/// `constraints[0..n]` where leaf subdomains receive strictly lower group IDs than their
/// ancestor vertex separators and global dense hubs receive the highest group ID.
///
/// Feeding the resulting `constraints` vector into [`crate::camd_order`] orders the entire
/// graph in a single global quotient-graph pass that respects separator priority while
/// accurately accounting for fill edges between leaves and separators.
pub(crate) fn multilevel_nd_group_constraints_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    max_depth: usize,
    min_leaf_size: usize,
    options: MultilevelNdOptions,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }

    if n <= min_leaf_size || max_depth == 0 {
        return vec![0; n];
    }

    let (sparse_graph, sparse_to_orig, dense_orig) =
        build_symmetrized_sparse_graph(n, ptrs, indices);

    if sparse_graph.n == 0 {
        return vec![0; n];
    }

    let mut constraints = vec![0usize; n];
    let mut next_group = 0usize;
    let base_ids: Vec<usize> = (0..sparse_graph.n).collect();

    assign_nd_groups_component_aware(
        sparse_graph,
        base_ids,
        &sparse_to_orig,
        max_depth,
        min_leaf_size,
        options,
        options.seed,
        &mut next_group,
        &mut constraints,
    );

    if !dense_orig.is_empty() {
        let dense_group = next_group;

        for &orig_v in &dense_orig {
            constraints[orig_v] = dense_group;
        }
    }

    constraints
}

#[allow(clippy::too_many_arguments)]
fn assign_nd_groups_component_aware(
    g: WeightedGraph,
    base_ids: Vec<usize>,
    sparse_to_orig: &[usize],
    depth_rem: usize,
    min_leaf_size: usize,
    options: MultilevelNdOptions,
    seed: u64,
    next_group: &mut usize,
    constraints: &mut [usize],
) {
    let n = g.n;

    if n == 0 {
        return;
    }

    if depth_rem == 0 || n <= min_leaf_size {
        let grp = *next_group;
        *next_group += 1;

        for &bid in &base_ids {
            constraints[sparse_to_orig[bid]] = grp;
        }

        return;
    }

    // Split disconnected components first so each component gets its own clean dissection.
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
        let mut local_map = vec![NONE; n];

        for (cid, comp) in components.into_iter().enumerate() {
            if comp.len() <= min_leaf_size {
                let grp = *next_group;
                *next_group += 1;

                for &u in &comp {
                    constraints[sparse_to_orig[base_ids[u]]] = grp;
                }

                continue;
            }

            let (sub_g, sub_base) = extract_subgraph(&g, &base_ids, &comp, &mut local_map);
            let sub_seed = SplitMix64::derive(seed, 0xC100 + cid as u64);

            assign_nd_groups_connected(
                sub_g,
                sub_base,
                sparse_to_orig,
                depth_rem,
                min_leaf_size,
                options,
                sub_seed,
                next_group,
                constraints,
            );
        }

        return;
    }

    assign_nd_groups_connected(
        g,
        base_ids,
        sparse_to_orig,
        depth_rem,
        min_leaf_size,
        options,
        seed,
        next_group,
        constraints,
    );
}

#[allow(clippy::too_many_arguments)]
fn assign_nd_groups_connected(
    g: WeightedGraph,
    base_ids: Vec<usize>,
    sparse_to_orig: &[usize],
    depth_rem: usize,
    min_leaf_size: usize,
    options: MultilevelNdOptions,
    seed: u64,
    next_group: &mut usize,
    constraints: &mut [usize],
) {
    let n = g.n;

    if depth_rem == 0 || n <= min_leaf_size {
        let grp = *next_group;
        *next_group += 1;

        for &bid in &base_ids {
            constraints[sparse_to_orig[bid]] = grp;
        }

        return;
    }

    let part = find_multilevel_vertex_separator(&g, options, seed);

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

    if side0.is_empty() || side1.is_empty() {
        let grp = *next_group;
        *next_group += 1;

        for &bid in &base_ids {
            constraints[sparse_to_orig[bid]] = grp;
        }

        return;
    }

    let mut local_map = vec![NONE; n];
    let (g0, base0) = extract_subgraph(&g, &base_ids, &side0, &mut local_map);
    let (g1, base1) = extract_subgraph(&g, &base_ids, &side1, &mut local_map);
    let sep_orig: Vec<usize> = sep_nodes
        .iter()
        .map(|&u| sparse_to_orig[base_ids[u]])
        .collect();

    drop(g);
    drop(local_map);

    let seed0 = SplitMix64::derive(seed, 0xA101);
    let seed1 = SplitMix64::derive(seed, 0xB202);

    assign_nd_groups_component_aware(
        g0,
        base0,
        sparse_to_orig,
        depth_rem - 1,
        min_leaf_size,
        options,
        seed0,
        next_group,
        constraints,
    );
    assign_nd_groups_component_aware(
        g1,
        base1,
        sparse_to_orig,
        depth_rem - 1,
        min_leaf_size,
        options,
        seed1,
        next_group,
        constraints,
    );

    if !sep_orig.is_empty() {
        let sep_grp = *next_group;
        *next_group += 1;

        for &orig_v in &sep_orig {
            constraints[orig_v] = sep_grp;
        }
    }
}
