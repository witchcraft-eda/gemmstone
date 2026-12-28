//! COLAMD, Reverse Cuthill-McKee, nested dissection, and Markowitz sparse orderings.

use super::*;

/// Column Approximate Minimum Degree (COLAMD) ordering for an `nrows × ncols` CSC pattern.
///
/// Minimizes fill-in for unsymmetric LU directly on the bipartite column-row incidence graph
/// without ever forming `A^T * A`, using a flat contiguous incidence arena (`O(1)` heap buffers)
/// and supercolumn amalgamation.
///
/// # Errors
///
/// Returns [`SolveError`] wrapping `StructureError::WrongMajor` if `pattern` is not column-major.
pub fn colamd_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    crate::lu::check_csc(pattern)?;
    let (nrows, ncols) = pattern.shape();
    Ok(colamd_order_raw(
        nrows,
        ncols,
        pattern.ptrs(),
        pattern.indices(),
    ))
}

pub(crate) fn colamd_order_raw<I: SparseIndex>(
    nrows: usize,
    ncols: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if ncols <= 2 {
        return (0..ncols).collect();
    }

    let dense_col_thresh = dense_threshold(nrows);

    // Empty rows create no edges. Compact very sparse row numbers before
    // building the arena, retaining the original density threshold.
    if nrows > indices.len().saturating_mul(2) {
        let mut rows = indices.to_vec();
        rows.sort_unstable();
        rows.dedup();
        let compact: Vec<_> = indices
            .iter()
            .map(|r| rows.partition_point(|other| other < r))
            .collect();
        return colamd_graph(rows.len(), ncols, ptrs, &compact, dense_col_thresh);
    }

    colamd_graph(nrows, ncols, ptrs, indices, dense_col_thresh)
}

fn colamd_graph<P: SparseIndex, I: SparseIndex>(
    nrows: usize,
    ncols: usize,
    ptrs: &[P],
    indices: &[I],
    dense_col_thresh: usize,
) -> Vec<usize> {
    let dense_row_thresh = dense_threshold(ncols);

    // 1. Identify dense columns and count per-row incidences of sparse columns.
    let mut col_alive = vec![true; ncols];
    let mut dense_cols = Vec::new();
    let mut row_deg = vec![0usize; nrows];

    for c in 0..ncols {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        let deg = end - start;
        if deg > dense_col_thresh {
            col_alive[c] = false;
            dense_cols.push(c);
            continue;
        }
        for &r_i in &indices[start..end] {
            row_deg[r_i.to_usize()] += 1;
        }
    }

    // Drop empty/singleton/dense rows (they contribute 0 or O(n^2) fill-in coupling).
    let mut row_alive = vec![false; nrows];
    let mut col_deg = vec![0usize; ncols];
    for (r, &d) in row_deg.iter().enumerate() {
        if d >= 2 && d <= dense_row_thresh {
            row_alive[r] = true;
        }
    }
    let mut total_incidences = 0usize;
    for c in 0..ncols {
        if !col_alive[c] {
            continue;
        }
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if row_alive[r] {
                col_deg[c] += 1;
                total_incidences += 1;
            }
        }
    }

    // Arena slots `0..ncols` hold `col_rows[c]`; slots `ncols..ncols + nrows` hold `row_cols[r]`.
    let mut init_caps = vec![0usize; ncols + nrows];
    for c in 0..ncols {
        if col_alive[c] {
            init_caps[c] = col_deg[c];
        }
    }
    for r in 0..nrows {
        if row_alive[r] {
            init_caps[ncols + r] = row_deg[r];
        }
    }
    let extra_words = total_incidences.saturating_add(2 * (ncols + nrows)).max(64);
    let mut arena = FlatArena::with_capacities(&init_caps, extra_words);

    for c in 0..ncols {
        if !col_alive[c] {
            continue;
        }
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if row_alive[r] {
                arena.push(c, r);
                arena.push(ncols + r, c);
            }
        }
    }

    let mut row_weight = vec![0usize; nrows];
    for r in 0..nrows {
        if row_alive[r] {
            row_weight[r] = arena.len[ncols + r];
        }
    }

    // 2. Initialize approximate column degree buckets: score[c] = sum_{r in col_rows[c]} (|row[r]| - 1).
    let mut buckets = DegreeBuckets::new(ncols);
    let mut col_nv = vec![0usize; ncols];
    let mut member_next = vec![NONE; ncols];
    let mut member_tail: Vec<usize> = (0..ncols).collect();
    let mut sparse_count = 0usize;

    for c in 0..ncols {
        if col_alive[c] {
            col_nv[c] = 1;
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut init_score = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                init_score += row_weight[r].saturating_sub(1);
            }
            buckets.insert(c, init_score.min(ncols - 1));
            sparse_count += 1;
        }
    }

    let mut col_mark = vec![0usize; ncols];
    let mut row_mark = vec![0usize; nrows];
    let mut row_shared = vec![0usize; nrows];
    let mut ext_deg_base = vec![0usize; ncols];
    let mut col_hash = vec![0usize; ncols];
    let mut hash_head = vec![NONE; ncols];
    let mut hash_next = vec![NONE; ncols];
    let mut stamp = 0usize;

    let mut merged_cols = Vec::with_capacity(ncols);
    let mut touched_rows = Vec::with_capacity(nrows.min(ncols).max(16));
    let mut perm = Vec::with_capacity(ncols);

    while perm.len() < sparse_count {
        let Some(piv_col) = buckets.pop_min() else {
            break;
        };
        col_alive[piv_col] = false;
        col_nv[piv_col] = 0;

        let mut member = piv_col;
        while member != NONE {
            perm.push(member);
            member = member_next[member];
        }

        // Merge all alive rows incident to `piv_col` into one pivot super-row.
        let mut super_row_id = NONE;
        stamp += 1;
        let c_stamp = stamp;
        col_mark[piv_col] = c_stamp;
        merged_cols.clear();

        let ps = arena.start[piv_col];
        let pl = arena.len[piv_col];
        for idx in 0..pl {
            let r = arena.data[ps + idx];
            if !row_alive[r] {
                continue;
            }
            if super_row_id == NONE {
                super_row_id = r;
            }
            row_alive[r] = false;
            let r_slot = ncols + r;
            let rs = arena.start[r_slot];
            let rl = arena.len[r_slot];
            for j in 0..rl {
                let c = arena.data[rs + j];
                if col_alive[c] && col_mark[c] != c_stamp {
                    col_mark[c] = c_stamp;
                    merged_cols.push(c);
                }
            }
            arena.clear_list(r_slot);
        }
        arena.clear_list(piv_col);

        if merged_cols.is_empty() || super_row_id == NONE {
            continue;
        }

        let mut super_weight = 0usize;
        for &c in &merged_cols {
            super_weight += col_nv[c];
        }

        // Compute remaining external weights `row_shared[r]` for every active row touching `merged_cols`.
        stamp += 1;
        let r_stamp = stamp;
        touched_rows.clear();
        for &c in &merged_cols {
            let c_w = col_nv[c];
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut write = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                if row_alive[r] {
                    arena.data[cs + write] = r;
                    write += 1;
                    if row_mark[r] != r_stamp {
                        row_mark[r] = r_stamp;
                        row_shared[r] = row_weight[r];
                        touched_rows.push(r);
                    }
                    row_shared[r] = row_shared[r].saturating_sub(c_w);
                }
            }
            arena.len[c] = write;
        }

        // Absorb rows whose remaining columns are completely covered by `merged_cols`.
        for &r in &touched_rows {
            if row_shared[r] == 0 {
                row_alive[r] = false;
                arena.clear_list(ncols + r);
            }
        }

        for &c in &merged_cols {
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut write = 0usize;
            let mut base_deg = 0usize;
            let mut h = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                if row_alive[r] {
                    arena.data[cs + write] = r;
                    write += 1;
                    base_deg = base_deg.saturating_add(row_shared[r]);
                    h = h.wrapping_add(r.wrapping_mul(0x9e37_79b9));
                }
            }
            arena.len[c] = write;
            ext_deg_base[c] = base_deg;
            let bh = h % ncols;
            col_hash[c] = bh;
            hash_next[c] = hash_head[bh];
            hash_head[bh] = c;
        }

        // Supercolumn amalgamation: merge indistinguishable columns in `merged_cols` sharing identical `col_rows`.
        for &seed in &merged_cols {
            let bh = col_hash[seed];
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
                    if arena.len[u] == arena.len[v] && arena.slice(u) == arena.slice(v) {
                        col_nv[u] += col_nv[v];
                        col_nv[v] = 0;
                        col_alive[v] = false;
                        let tail_u = member_tail[u];
                        member_next[tail_u] = v;
                        member_tail[u] = member_tail[v];
                        buckets.remove(v);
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
        merged_cols.retain(|&c| col_alive[c]);

        let rem_cols = sparse_count - perm.len();
        if merged_cols.len() == 1 {
            // Merged super-row touches only 1 remaining supercolumn so it no longer couples any pair.
            let c_only = merged_cols[0];
            buckets.update(
                c_only,
                ext_deg_base[c_only].min(rem_cols.saturating_sub(col_nv[c_only])),
            );
            continue;
        }

        row_alive[super_row_id] = true;
        row_weight[super_row_id] = super_weight;
        arena.set_from_slice(ncols + super_row_id, &merged_cols);
        for &c in &merged_cols {
            let ext_deg = ext_deg_base[c].saturating_add(super_weight - col_nv[c]);
            arena.push(c, super_row_id);
            buckets.update(c, ext_deg.min(rem_cols.saturating_sub(col_nv[c])));
        }
    }

    for (c, &alive) in col_alive.iter().enumerate() {
        if alive {
            let mut member = c;
            while member != NONE {
                perm.push(member);
                member = member_next[member];
            }
        }
    }
    perm.extend(dense_cols);
    debug_assert_eq!(perm.len(), ncols);
    perm
}

/// Compute a Reverse Cuthill–McKee (`RCM`) bandwidth-reducing symmetric permutation on the
/// undirected graph of `A + Aᵀ` for a square CSC or CSR pattern.
///
/// Returns `perm` (`len == n`) where `perm[new_idx] = orig_idx`. Uses George–Liu pseudo-peripheral
/// starting vertices per connected component and sorts neighbors by ascending degree for
/// deterministic bandwidth and profile reduction.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn rcm_order<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = pattern.nrows();
    if n <= 1 {
        return Ok((0..n).collect());
    }
    Ok(rcm_order_raw(n, pattern.ptrs(), pattern.indices()))
}

/// Internal Reverse Cuthill–McKee ordering directly from raw square CSC/CSR arrays `(ptrs, indices)`.
pub(crate) fn rcm_order_raw<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    // 1. Build undirected adjacency lists of `A + Aᵀ` (deduplicated, excluding self-loops).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for lane in 0..n {
        let s = ptrs[lane].to_usize();
        let e = ptrs[lane + 1].to_usize();
        for &nbr_i in &indices[s..e] {
            let nbr = nbr_i.to_usize();
            if nbr != lane {
                adj[lane].push(nbr);
                adj[nbr].push(lane);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();

    // Sort each neighbor list by `(degree, vertex_index)` once for fast deterministic CM BFS.
    for list in &mut adj {
        list.sort_unstable_by_key(|&v| (degrees[v], v));
    }

    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut queue = std::collections::VecDeque::new();
    let mut bfs_dist = vec![usize::MAX; n];
    let mut bfs_seen = Vec::new();

    for start_scan in 0..n {
        if visited[start_scan] {
            continue;
        }
        // Pick the minimum-degree unvisited vertex as the initial seed for this component.
        // Wait: scanning linearly for the first unvisited node and finding the minimum-degree
        // vertex inside its connected component handles arbitrary disconnected graphs cleanly.
        let mut root = start_scan;
        let mut best_ecc = 0usize;

        // George–Liu pseudo-peripheral vertex search (typically converges in 2–3 passes).
        for _ in 0..8 {
            queue.clear();
            bfs_seen.clear();
            bfs_dist[root] = 0;
            queue.push_back(root);
            bfs_seen.push(root);

            let mut max_d = 0usize;
            while let Some(u) = queue.pop_front() {
                let du = bfs_dist[u];
                if du > max_d {
                    max_d = du;
                }
                for &v in &adj[u] {
                    if bfs_dist[v] == usize::MAX {
                        bfs_dist[v] = du + 1;
                        queue.push_back(v);
                        bfs_seen.push(v);
                    }
                }
            }

            // Choose minimum-degree vertex in the deepest BFS level (tie-break by smallest index).
            let mut next_root = root;
            let mut next_deg = usize::MAX;
            for &u in &bfs_seen {
                if bfs_dist[u] == max_d {
                    let deg = degrees[u];
                    if deg < next_deg || (deg == next_deg && u < next_root) {
                        next_deg = deg;
                        next_root = u;
                    }
                }
                bfs_dist[u] = usize::MAX;
            }

            if max_d > best_ecc {
                best_ecc = max_d;
                root = next_root;
            } else {
                // On the first pass when `max_d == 0` (isolated vertex), `root` is already optimal.
                break;
            }
        }

        // Cuthill–McKee BFS from `root`, appending neighbors in ascending degree order, then reverse.
        let comp_start = perm.len();
        visited[root] = true;
        queue.clear();
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            perm.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        perm[comp_start..].reverse();
    }

    debug_assert_eq!(perm.len(), n);
    perm
}

/// Compute a Nested Dissection (`ND`) fill-reducing symmetric permutation on the undirected
/// graph of `A + Aᵀ` for a square CSC or CSR pattern.
///
/// Recursively bisects connected components using George–Liu pseudo-peripheral BFS level
/// separators with greedy vertex-separator refinement, ordering left and right subdomains
/// recursively ahead of their separator and switching to local AMD on small leaf subgraphs.
/// Returns `perm` (`len == n`) where `perm[new_idx] = orig_idx`.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn nested_dissection_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();
    if n <= 1 {
        return Ok((0..n).collect());
    }

    Ok(nested_dissection_order_raw(
        n,
        pattern.ptrs(),
        pattern.indices(),
    ))
}

/// Internal Nested Dissection ordering directly from raw square CSC/CSR arrays `(ptrs, indices)`.
pub(crate) fn nested_dissection_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }
    if n <= 32 {
        return amd_order_raw(n, ptrs, indices);
    }

    // Build deduplicated undirected adjacency lists of `A + Aᵀ`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for lane in 0..n {
        let s = ptrs[lane].to_usize();
        let e = ptrs[lane + 1].to_usize();
        for &nbr_i in &indices[s..e] {
            let nbr = nbr_i.to_usize();
            if nbr != lane {
                adj[lane].push(nbr);
                adj[nbr].push(lane);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    let mut work = NdWork {
        in_sub: vec![false; n],
        local_id: vec![NONE; n],
        dist: vec![usize::MAX; n],
        part: vec![0u8; n],
        queue: std::collections::VecDeque::with_capacity(n),
        bfs_order: Vec::with_capacity(n),
    };

    let all_nodes: Vec<usize> = (0..n).collect();
    let mut perm = Vec::with_capacity(n);
    nd_recurse(&all_nodes, &adj, &mut work, &mut perm);

    debug_assert_eq!(perm.len(), n);
    perm
}

struct NdWork {
    in_sub: Vec<bool>,
    local_id: Vec<usize>,
    dist: Vec<usize>,
    /// Partition tag inside the active subgraph: 0 = outside, 1 = left (A), 2 = right (B), 3 = separator (S).
    part: Vec<u8>,
    queue: std::collections::VecDeque<usize>,
    bfs_order: Vec<usize>,
}

fn order_subgraph_amd(
    nodes: &[usize],
    adj: &[Vec<usize>],
    work: &mut NdWork,
    out: &mut Vec<usize>,
) {
    let m = nodes.len();
    if m <= 2 {
        out.extend_from_slice(nodes);
        return;
    }

    for (loc, &v) in nodes.iter().enumerate() {
        work.local_id[v] = loc;
    }

    let mut sub_ptrs = Vec::with_capacity(m + 1);
    let mut sub_rows = Vec::new();
    sub_ptrs.push(0usize);
    for &u in nodes {
        for &v in &adj[u] {
            let loc_v = work.local_id[v];
            if loc_v != NONE {
                sub_rows.push(loc_v);
            }
        }
        sub_ptrs.push(sub_rows.len());
    }

    for &v in nodes {
        work.local_id[v] = NONE;
    }

    let local_perm = amd_order_raw(m, &sub_ptrs, &sub_rows);
    for p in local_perm {
        out.push(nodes[p]);
    }
}

fn nd_recurse(nodes: &[usize], adj: &[Vec<usize>], work: &mut NdWork, out: &mut Vec<usize>) {
    const LEAF_THRESHOLD: usize = 32;

    let m = nodes.len();
    if m == 0 {
        return;
    }
    if m <= LEAF_THRESHOLD {
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    for &u in nodes {
        work.in_sub[u] = true;
    }

    // 1. Check connected components inside `nodes`.
    let mut components: Vec<Vec<usize>> = Vec::new();
    for &seed in nodes {
        if work.dist[seed] != usize::MAX {
            continue;
        }
        let mut comp = Vec::new();
        work.queue.clear();
        work.dist[seed] = 0;
        work.queue.push_back(seed);
        while let Some(u) = work.queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = 1;
                    work.queue.push_back(v);
                }
            }
        }
        components.push(comp);
    }
    for &u in nodes {
        work.dist[u] = usize::MAX;
    }

    if components.len() > 1 {
        for &u in nodes {
            work.in_sub[u] = false;
        }
        for comp in &components {
            nd_recurse(comp, adj, work, out);
        }
        return;
    }

    // 2. Single connected component: George–Liu pseudo-peripheral vertex search.
    let mut root = nodes[0];
    let mut min_deg = usize::MAX;
    for &u in nodes {
        let deg = adj[u].iter().filter(|&&v| work.in_sub[v]).count();
        if deg < min_deg {
            min_deg = deg;
            root = u;
        }
    }

    let mut best_ecc = 0usize;
    let mut final_max_d = 0usize;

    for _ in 0..6 {
        work.queue.clear();
        work.bfs_order.clear();
        work.dist[root] = 0;
        work.queue.push_back(root);
        work.bfs_order.push(root);

        let mut max_d = 0usize;
        while let Some(u) = work.queue.pop_front() {
            let du = work.dist[u];
            if du > max_d {
                max_d = du;
            }
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = du + 1;
                    work.queue.push_back(v);
                    work.bfs_order.push(v);
                }
            }
        }
        final_max_d = max_d;

        let mut next_root = root;
        let mut next_deg = usize::MAX;
        for &u in &work.bfs_order {
            if work.dist[u] == max_d {
                let deg = adj[u].iter().filter(|&&v| work.in_sub[v]).count();
                if deg < next_deg || (deg == next_deg && u < next_root) {
                    next_deg = deg;
                    next_root = u;
                }
            }
        }

        if max_d > best_ecc {
            best_ecc = max_d;
            root = next_root;
            for &u in &work.bfs_order {
                work.dist[u] = usize::MAX;
            }
        } else {
            break;
        }
    }

    // Re-run BFS from the selected pseudo-peripheral root if dist was cleared.
    if work.dist[root] == usize::MAX {
        work.queue.clear();
        work.bfs_order.clear();
        work.dist[root] = 0;
        work.queue.push_back(root);
        work.bfs_order.push(root);

        final_max_d = 0;
        while let Some(u) = work.queue.pop_front() {
            let du = work.dist[u];
            if du > final_max_d {
                final_max_d = du;
            }
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = du + 1;
                    work.queue.push_back(v);
                    work.bfs_order.push(v);
                }
            }
        }
    }

    if final_max_d <= 1 {
        for &u in nodes {
            work.dist[u] = usize::MAX;
            work.in_sub[u] = false;
        }
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    // 3. Choose median BFS level and extract minimal vertex separator.
    let mut level_counts = vec![0usize; final_max_d + 1];
    for &u in nodes {
        level_counts[work.dist[u]] += 1;
    }

    let half = m / 2;
    let mut accum = 0usize;
    let mut mid_level = 0usize;
    for (lvl, &cnt) in level_counts.iter().enumerate() {
        accum += cnt;
        if accum >= half {
            mid_level = lvl;
            break;
        }
    }
    if mid_level == final_max_d {
        mid_level = final_max_d.saturating_sub(1);
    }

    let mut left_cnt = 0usize;
    let mut right_cnt = 0usize;
    let mut sep_nodes = Vec::new();

    for &u in nodes {
        let d = work.dist[u];
        if d < mid_level {
            work.part[u] = 1;
            left_cnt += 1;
        } else if d > mid_level {
            work.part[u] = 2;
            right_cnt += 1;
        } else {
            let touches_right = adj[u]
                .iter()
                .any(|&v| work.in_sub[v] && work.dist[v] > mid_level);
            if touches_right {
                work.part[u] = 3;
                sep_nodes.push(u);
            } else {
                work.part[u] = 1;
                left_cnt += 1;
            }
        }
    }

    // 4. Greedy separator refinement: shrink |S| while maintaining balance.
    let min_side = (m / 4).max(1);
    for _pass in 0..2 {
        let mut improved = false;
        let mut idx = 0usize;
        while idx < sep_nodes.len() {
            let s = sep_nodes[idx];
            if work.part[s] != 3 {
                sep_nodes.swap_remove(idx);
                continue;
            }

            let mut n_left = 0usize;
            let mut n_right = 0usize;
            for &v in &adj[s] {
                if !work.in_sub[v] {
                    continue;
                }
                match work.part[v] {
                    1 => n_left += 1,
                    2 => n_right += 1,
                    _ => {}
                }
            }

            if n_left == 0 {
                work.part[s] = 2;
                right_cnt += 1;
                sep_nodes.swap_remove(idx);
                improved = true;
                continue;
            }
            if n_right == 0 {
                work.part[s] = 1;
                left_cnt += 1;
                sep_nodes.swap_remove(idx);
                improved = true;
                continue;
            }

            // Try moving `s` into A (pulling its B neighbors into S) if |S| strictly shrinks,
            // or into B (pulling its A neighbors into S) if |S| strictly shrinks.
            if n_right == 0 || (n_right < 1 && left_cnt <= right_cnt) {
                idx += 1;
                continue;
            }

            // Moving `s` into A is net neutral when n_right == 1 and helps balance if left < right.
            if n_right == 1 && left_cnt + 1 < right_cnt && right_cnt > min_side {
                let mut pulled = NONE;
                for &v in &adj[s] {
                    if work.in_sub[v] && work.part[v] == 2 {
                        pulled = v;
                        break;
                    }
                }
                if pulled != NONE {
                    work.part[s] = 1;
                    left_cnt += 1;
                    work.part[pulled] = 3;
                    right_cnt -= 1;
                    sep_nodes[idx] = pulled;
                    improved = true;
                    continue;
                }
            } else if n_left == 1 && right_cnt + 1 < left_cnt && left_cnt > min_side {
                let mut pulled = NONE;
                for &v in &adj[s] {
                    if work.in_sub[v] && work.part[v] == 1 {
                        pulled = v;
                        break;
                    }
                }
                if pulled != NONE {
                    work.part[s] = 2;
                    right_cnt += 1;
                    work.part[pulled] = 3;
                    left_cnt -= 1;
                    sep_nodes[idx] = pulled;
                    improved = true;
                    continue;
                }
            }

            idx += 1;
        }

        if !improved {
            break;
        }
    }

    let mut left_nodes = Vec::with_capacity(left_cnt);
    let mut right_nodes = Vec::with_capacity(right_cnt);
    let mut final_sep = Vec::with_capacity(sep_nodes.len());

    for &u in nodes {
        match work.part[u] {
            1 => left_nodes.push(u),
            2 => right_nodes.push(u),
            _ => final_sep.push(u),
        }
        work.dist[u] = usize::MAX;
        work.part[u] = 0;
        work.in_sub[u] = false;
    }

    if left_nodes.is_empty() || right_nodes.is_empty() {
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    nd_recurse(&left_nodes, adj, work, out);
    nd_recurse(&right_nodes, adj, work, out);
    order_subgraph_amd(&final_sep, adj, work, out);
}

/// Compute a Markowitz minimum-degree fill-reducing symmetric permutation `perm` of a square
/// sparse pattern (`n × n`), minimizing `(row_deg - 1) * (col_deg - 1)` on the directed incidence
/// graph while deferring dense power/ground hub nodes to the end.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn markowitz_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();

    if n <= 1 {
        return Ok((0..n).collect());
    }

    Ok(markowitz_order_raw(n, pattern.ptrs(), pattern.indices()))
}

/// Directed Markowitz minimum-degree ordering on a square `n × n` CSC/CSR pattern.
pub(crate) fn markowitz_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];

    for c in 0..n {
        let p0 = ptrs[c].to_usize();
        let p1 = ptrs[c + 1].to_usize();

        for &r_i in &indices[p0..p1] {
            let r = r_i.to_usize();

            if r < n && r != c {
                cols[c].push(r);
                rows[r].push(c);
            }
        }
    }

    for v in 0..n {
        rows[v].sort_unstable();
        rows[v].dedup();
        cols[v].sort_unstable();
        cols[v].dedup();
    }

    let dense_thresh = dense_threshold(n);
    let mut deferred = vec![false; n];
    let mut deferred_nodes: Vec<usize> = Vec::new();

    for v in 0..n {
        if rows[v].len() > dense_thresh || cols[v].len() > dense_thresh {
            deferred[v] = true;
            deferred_nodes.push(v);
        }
    }

    // Strip deferred hubs from active adjacency lists so active degrees reflect non-hub fill.
    if !deferred_nodes.is_empty() {
        for v in 0..n {
            if deferred[v] {
                rows[v].clear();
                cols[v].clear();
            } else {
                rows[v].retain(|&u| !deferred[u]);
                cols[v].retain(|&u| !deferred[u]);
            }
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::with_capacity(n);

    for v in 0..n {
        if !deferred[v] {
            let r_deg = rows[v].len();
            let c_deg = cols[v].len();
            heap.push(Reverse((r_deg.saturating_mul(c_deg), r_deg + c_deg, v)));
        }
    }

    let mut perm = Vec::with_capacity(n);
    let mut eliminated = vec![false; n];
    let mut marker = vec![0usize; n];
    let mut mark_tag = 0usize;
    let mut fill_budget = n.saturating_mul(dense_thresh).max(4096);

    while let Some(Reverse((score, deg_sum, v))) = heap.pop() {
        if eliminated[v] || deferred[v] {
            continue;
        }

        let r_deg = rows[v].len();
        let c_deg = cols[v].len();

        if r_deg.saturating_mul(c_deg) != score || r_deg + c_deg != deg_sum {
            continue;
        }

        eliminated[v] = true;
        perm.push(v);

        let v_row = std::mem::take(&mut rows[v]);
        let v_col = std::mem::take(&mut cols[v]);

        // Remove `v` from all active row/column neighbor lists.
        for &r in &v_col {
            if let Some(pos) = rows[r].iter().position(|&x| x == v) {
                rows[r].swap_remove(pos);
            }
        }

        for &c in &v_row {
            if let Some(pos) = cols[c].iter().position(|&x| x == v) {
                cols[c].swap_remove(pos);
            }
        }

        // Insert directed fill-in edges `(r, c)` for `r in v_col`, `c in v_row`.
        if !v_col.is_empty() && !v_row.is_empty() && fill_budget > 0 {
            for &r in &v_col {
                if eliminated[r] || deferred[r] {
                    continue;
                }

                mark_tag += 1;

                for &c_existing in &rows[r] {
                    marker[c_existing] = mark_tag;
                }

                for &c in &v_row {
                    if c == r || eliminated[c] || deferred[c] || marker[c] == mark_tag {
                        continue;
                    }

                    marker[c] = mark_tag;
                    rows[r].push(c);
                    cols[c].push(r);
                    fill_budget = fill_budget.saturating_sub(1);

                    if fill_budget == 0 {
                        break;
                    }
                }

                if fill_budget == 0 {
                    break;
                }
            }
        }

        // Defer newly dense vertices and push updated Markowitz scores onto the heap.
        mark_tag += 1;

        for &u in v_col.iter().chain(v_row.iter()) {
            if eliminated[u] || deferred[u] || marker[u] == mark_tag {
                continue;
            }

            marker[u] = mark_tag;
            let ur = rows[u].len();
            let uc = cols[u].len();

            if ur > dense_thresh || uc > dense_thresh {
                deferred[u] = true;
                deferred_nodes.push(u);
                let u_row = std::mem::take(&mut rows[u]);
                let u_col = std::mem::take(&mut cols[u]);

                for &r in &u_col {
                    if let Some(pos) = rows[r].iter().position(|&x| x == u) {
                        rows[r].swap_remove(pos);
                    }
                }

                for &c in &u_row {
                    if let Some(pos) = cols[c].iter().position(|&x| x == u) {
                        cols[c].swap_remove(pos);
                    }
                }
            } else {
                heap.push(Reverse((ur.saturating_mul(uc), ur + uc, u)));
            }
        }
    }

    // Append any remaining non-eliminated vertices and deferred dense hubs.
    for v in 0..n {
        if !eliminated[v] && !deferred[v] {
            perm.push(v);
        }
    }

    perm.extend(deferred_nodes);
    debug_assert_eq!(perm.len(), n);
    perm
}
