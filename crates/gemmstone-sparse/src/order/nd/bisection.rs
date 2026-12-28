//! Coarsest-level bisection, spectral Fiedler, GGGP, edge FM, and Dinic flow vertex separators.

use super::*;

/// Compute the lowest-weight balanced vertex separator on the coarsest graph by evaluating
/// Spectral Fiedler bisection and multi-trial GGG edge bisections, extracting an exact
/// minimum-weight vertex cover via Dinic max-flow / min-cut for each, and refining with `FM-VSEP`.
pub(super) fn coarsest_vertex_separator(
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
pub(super) fn spectral_fiedler_graph(
    g: &WeightedGraph,
    num_vecs: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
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

pub(super) fn find_graph_pseudo_peripheral(g: &WeightedGraph) -> usize {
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

pub(super) fn sweep_graph_bisection(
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

pub(super) fn ggg_graph_bisection(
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
pub(super) fn fm_edge_refine_graph(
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
pub(super) fn edge_cut_to_min_weight_vsep(g: &WeightedGraph, edge_part: &[u8]) -> Vec<u8> {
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
pub(super) struct Dinic {
    adj: Vec<Vec<FlowEdge>>,
    level: Vec<usize>,
    iter: Vec<usize>,
}

#[derive(Clone, Copy)]
pub(super) struct FlowEdge {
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
