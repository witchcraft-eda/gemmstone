//! Heavy-edge hypergraph coarsening, Greedy Hypergraph Growing (`GGG`), and spectral Fiedler
//! initial bisection.

use super::fm::{evaluate_2way, fm_refine_2way};
use super::multilevel::Hypergraph;
use super::rng::{NONE, SplitMix64};
use std::collections::{BinaryHeap, VecDeque};

/// Mega-nets with more than this many pins are skipped during coarsening neighbor rating scans
/// (so global rails/clocks cannot trigger $O(n^2)$ work) while remaining intact in the hypergraph.
const MAX_COARSEN_NET_SIZE: usize = 64;

/// Maximum coarsest vertex count for running spectral Fiedler bisection.
const MAX_SPECTRAL_VERTICES: usize = 256;

/// One coarsening level mapping finer vertices (`0..n_fine`) to `coarse` (`0..n_coarse`).
pub(crate) struct CoarsenLevel {
    pub(crate) coarse: Hypergraph,
    pub(crate) fine_to_coarse: Vec<usize>,
}

/// Coarsen `hg` by one level using KaHyPar heavy-edge connectivity rating
/// `rating(u, v) = Σ_{e ∋ u,v} w(e) / ((|e| - 1) * (w(u) + w(v)))`, respecting
/// `max_coarse_weight`, deduplicating coarse pins, dropping 1-pin nets, and merging parallel nets.
pub(crate) fn coarsen_hypergraph_level(
    hg: &Hypergraph,
    max_coarse_weight: u64,
    seed: u64,
) -> CoarsenLevel {
    let n = hg.num_vertices();
    let v_weights = hg.vertex_weights();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    rng.shuffle(&mut order);

    let mut fine_to_coarse = vec![NONE; n];
    let mut coarse_weights: Vec<u64> = Vec::with_capacity(n / 2 + 1);
    let mut stamp_arr = vec![0usize; n];
    let mut conn_arr = vec![0.0f64; n];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    let mut stamp = 0usize;
    let mut isolated_unmatched: Vec<usize> = Vec::new();

    for &u in &order {
        if fine_to_coarse[u] != NONE {
            continue;
        }

        let wu = v_weights[u];
        let incident = hg.vertex_nets(u);

        if incident.is_empty() {
            isolated_unmatched.push(u);
            continue;
        }

        stamp += 1;
        touched.clear();

        for &e in incident {
            let pins = hg.net_pins(e);
            let p_len = pins.len();

            if !(2..=MAX_COARSEN_NET_SIZE).contains(&p_len) {
                continue;
            }

            let contrib = (hg.net_weight(e) as f64) / ((p_len - 1) as f64);

            for &v in pins {
                if v == u || fine_to_coarse[v] != NONE {
                    continue;
                }

                if wu.saturating_add(v_weights[v]) > max_coarse_weight {
                    continue;
                }

                if stamp_arr[v] != stamp {
                    stamp_arr[v] = stamp;
                    conn_arr[v] = contrib;
                    touched.push(v);
                } else {
                    conn_arr[v] += contrib;
                }
            }
        }

        let mut best_v = NONE;
        let mut best_rating = -1.0f64;
        let mut best_wv = u64::MAX;

        for &v in &touched {
            let wv = v_weights[v];
            let denom = (wu.saturating_add(wv)).max(1) as f64;
            let rating = conn_arr[v] / denom;

            if rating > best_rating
                || (rating == best_rating && (wv < best_wv || (wv == best_wv && v < best_v)))
            {
                best_rating = rating;
                best_wv = wv;
                best_v = v;
            }
        }

        let cid = coarse_weights.len();
        fine_to_coarse[u] = cid;

        if best_v != NONE {
            fine_to_coarse[best_v] = cid;
            coarse_weights.push(wu.saturating_add(v_weights[best_v]));
        } else {
            coarse_weights.push(wu);
        }
    }

    // Pair isolated vertices together so graphs with many zero-degree vertices still coarsen cleanly.
    let mut iso_idx = 0usize;

    while iso_idx < isolated_unmatched.len() {
        let u = isolated_unmatched[iso_idx];
        iso_idx += 1;

        let wu = v_weights[u];
        let cid = coarse_weights.len();
        fine_to_coarse[u] = cid;

        if iso_idx < isolated_unmatched.len()
            && wu.saturating_add(v_weights[isolated_unmatched[iso_idx]]) <= max_coarse_weight
        {
            let v = isolated_unmatched[iso_idx];
            iso_idx += 1;
            fine_to_coarse[v] = cid;
            coarse_weights.push(wu.saturating_add(v_weights[v]));
        } else {
            coarse_weights.push(wu);
        }
    }

    let n_coarse = coarse_weights.len();
    let coarse = contract_hypergraph(hg, n_coarse, coarse_weights, &fine_to_coarse);

    CoarsenLevel {
        coarse,
        fine_to_coarse,
    }
}

/// Contract hypergraph nets under `fine_to_coarse`, deduplicating pins, dropping 1-pin nets,
/// and merging identical parallel nets (2-pin and multi-pin) in O(pins) time.
fn contract_hypergraph(
    hg: &Hypergraph,
    n_coarse: usize,
    coarse_weights: Vec<u64>,
    fine_to_coarse: &[usize],
) -> Hypergraph {
    let num_nets = hg.num_nets();
    let table_cap = (num_nets.saturating_mul(2).max(16)).next_power_of_two();
    let table_mask = table_cap - 1;
    let mut table_slot = vec![NONE; table_cap];
    let mut table_hash = vec![0u64; table_cap];

    let mut out_ptrs = Vec::with_capacity(num_nets + 1);
    let mut out_pins = Vec::with_capacity(hg.num_pins());
    let mut out_weights = Vec::with_capacity(num_nets);
    let mut scratch_pins: Vec<usize> = Vec::with_capacity(64);
    out_ptrs.push(0usize);

    for e in 0..num_nets {
        let pins = hg.net_pins(e);
        scratch_pins.clear();

        for &v in pins {
            scratch_pins.push(fine_to_coarse[v]);
        }

        scratch_pins.sort_unstable();
        scratch_pins.dedup();

        if scratch_pins.len() < 2 {
            continue;
        }

        let we = hg.net_weight(e);
        let h = hash_pin_slice(&scratch_pins);
        let mut slot = (h as usize) & table_mask;
        let mut merged = false;

        loop {
            let existing = table_slot[slot];

            if existing == NONE {
                let new_net = out_weights.len();
                out_pins.extend_from_slice(&scratch_pins);
                out_ptrs.push(out_pins.len());
                out_weights.push(we);
                table_slot[slot] = new_net;
                table_hash[slot] = h;
                break;
            }

            if table_hash[slot] == h {
                let ex_pins = &out_pins[out_ptrs[existing]..out_ptrs[existing + 1]];

                if ex_pins == scratch_pins.as_slice() {
                    out_weights[existing] = out_weights[existing].saturating_add(we);
                    merged = true;
                    break;
                }
            }

            slot = (slot + 1) & table_mask;
        }

        let _ = merged;
    }

    Hypergraph::from_validated(n_coarse, coarse_weights, out_ptrs, out_pins, out_weights)
}

#[inline]
fn hash_pin_slice(pins: &[usize]) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64 ^ (pins.len() as u64);

    for &p in pins {
        h = SplitMix64::mix64(h ^ (p as u64));
    }

    h
}

/// Compute an initial balanced bisection on the coarsest hypergraph using `initial_trials`
/// deterministic Greedy Hypergraph Growing (`GGG`) runs plus a deterministic spectral Fiedler
/// bisection (for `n <= 256`), refining every candidate with FM and picking the lowest-cut
/// balanced solution.
pub(crate) fn initial_bisection(
    hg: &Hypergraph,
    target_w0: u64,
    max_w: [u64; 2],
    initial_trials: usize,
    fm_passes: usize,
    seed: u64,
) -> Vec<u8> {
    let n = hg.num_vertices();

    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        let side = u8::from(max_w[0] < hg.vertex_weights()[0]);
        return vec![side];
    }

    if hg.num_nets() == 0 {
        return greedy_weight_bisection(hg, target_w0, max_w);
    }

    let refine_passes = fm_passes.clamp(2, 4);
    let mut best_part = Vec::new();
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    let mut consider = |mut cand: Vec<u8>, trial_seed: u64| {
        let cut = fm_refine_2way(hg, &mut cand, target_w0, max_w, refine_passes, trial_seed);
        let (pw, _, _) = evaluate_2way(hg, &cand);
        let excess = pw[0]
            .saturating_sub(max_w[0])
            .saturating_add(pw[1].saturating_sub(max_w[1]));
        let imb = pw[0].abs_diff(target_w0);
        let key = (excess, cut, imb);

        if best_part.is_empty() || key < best_key {
            best_key = key;
            best_part = cand;
        }
    };

    // Candidate 0: Deterministic Spectral Fiedler bisection on coarsest normalized Laplacian
    // (sweeping the lowest 3 Ritz vectors to handle degenerate 2D/3D symmetric meshes).
    if (4..=MAX_SPECTRAL_VERTICES).contains(&n) {
        let ritz_vecs = spectral_fiedler_vectors(hg, 3, SplitMix64::derive(seed, 0xF1ED));

        for (r_idx, fiedler) in ritz_vecs.iter().enumerate() {
            for reverse in [false, true] {
                let cand = sweep_order_bisection(hg, fiedler, reverse, target_w0, max_w);
                let s = SplitMix64::derive(seed, 0xF200 + (r_idx as u64) * 2 + u64::from(reverse));
                consider(cand, s);
            }
        }
    }

    // Candidates 1..=initial_trials: Greedy Hypergraph Growing from peripheral & seeded starts.
    let peripheral = find_pseudo_peripheral(hg);
    let mut rng = SplitMix64::new(SplitMix64::derive(seed, 0x6660));
    let mut starts: Vec<usize> = Vec::with_capacity(initial_trials);
    starts.push(peripheral);

    let mut used = vec![false; n];
    used[peripheral] = true;

    for _ in 1..initial_trials {
        let mut pick = rng.next_usize(n);

        if used[pick] {
            for offset in 1..n {
                let cand = (pick + offset) % n;

                if !used[cand] {
                    pick = cand;
                    break;
                }
            }
        }

        used[pick] = true;
        starts.push(pick);
    }

    for (idx, &start_v) in starts.iter().enumerate() {
        let trial_seed = SplitMix64::derive(seed, 0x7000 + idx as u64);
        let cand = ggg_bisection(hg, start_v, target_w0, max_w, trial_seed);
        consider(cand, SplitMix64::derive(trial_seed, 1));
    }

    best_part
}

/// Deterministic balanced bisection for edgeless hypergraphs (largest-weight-first greedy packing).
fn greedy_weight_bisection(hg: &Hypergraph, target_w0: u64, max_w: [u64; 2]) -> Vec<u8> {
    let n = hg.num_vertices();
    let v_weights = hg.vertex_weights();
    let mut verts: Vec<usize> = (0..n).collect();
    verts.sort_unstable_by(|&a, &b| v_weights[b].cmp(&v_weights[a]).then(a.cmp(&b)));

    let mut part = vec![1u8; n];
    let mut w0 = 0u64;
    let mut w1 = 0u64;

    for v in verts {
        let wv = v_weights[v];
        let fits_0 = w0.saturating_add(wv) <= max_w[0];
        let fits_1 = w1.saturating_add(wv) <= max_w[1];

        let put_0 = if fits_0 && fits_1 {
            w0 < target_w0
        } else if fits_0 {
            true
        } else if fits_1 {
            false
        } else {
            w0.saturating_sub(max_w[0]) <= w1.saturating_sub(max_w[1])
        };

        if put_0 {
            part[v] = 0;
            w0 = w0.saturating_add(wv);
        } else {
            part[v] = 1;
            w1 = w1.saturating_add(wv);
        }
    }

    part
}

/// Find a pseudo-peripheral vertex via two-sweep BFS from the minimum-degree non-isolated vertex.
fn find_pseudo_peripheral(hg: &Hypergraph) -> usize {
    let n = hg.num_vertices();
    let mut start = 0usize;
    let mut min_deg = usize::MAX;

    for v in 0..n {
        let d = hg.vertex_nets(v).len();

        if d > 0 && d < min_deg {
            min_deg = d;
            start = v;
        }
    }

    if min_deg == usize::MAX {
        return 0;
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

            for &e in hg.vertex_nets(u) {
                let pins = hg.net_pins(e);

                if pins.len() > MAX_COARSEN_NET_SIZE {
                    continue;
                }

                for &v in pins {
                    if dist[v] == NONE {
                        dist[v] = du + 1;
                        queue.push_back(v);
                    }
                }
            }
        }

        start = farthest;
    }

    start
}

/// Greedy Hypergraph Growing (`GGG`) starting from `start_v`: grows Side 0 out of Side 1 by
/// repeatedly adding the maximum-gain (tie-breaking on connectivity to Side 0) feasible vertex,
/// recording the best balanced state encountered along the trajectory.
fn ggg_bisection(
    hg: &Hypergraph,
    start_v: usize,
    target_w0: u64,
    max_w: [u64; 2],
    seed: u64,
) -> Vec<u8> {
    let n = hg.num_vertices();
    let num_nets = hg.num_nets();
    let v_weights = hg.vertex_weights();
    let total_w = hg.total_vertex_weight();

    let mut rng = SplitMix64::new(seed);
    let tie: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();

    let mut part = vec![1u8; n];
    let mut pins_0 = vec![0usize; num_nets];
    let mut pins_1: Vec<usize> = (0..num_nets).map(|e| hg.net_pins(e).len()).collect();
    let mut gain = vec![0i64; n];
    let mut conn_0 = vec![0u64; n];

    for e in 0..num_nets {
        let we = hg.net_weight(e) as i64;

        for &v in hg.net_pins(e) {
            gain[v] -= we;
        }
    }

    let mut heap: BinaryHeap<(i64, u64, u64, usize)> = BinaryHeap::with_capacity(n * 2);

    for v in 0..n {
        if v != start_v {
            heap.push((gain[v], conn_0[v], tie[v], v));
        }
    }

    let mut w0 = 0u64;
    let mut w1 = total_w;
    let mut curr_cut = 0u64;
    let mut move_seq: Vec<usize> = Vec::with_capacity(n);

    let apply_to_side0 = |v: usize,
                          part: &mut [u8],
                          pins_0: &mut [usize],
                          pins_1: &mut [usize],
                          gain: &mut [i64],
                          conn_0: &mut [u64],
                          heap: &mut BinaryHeap<(i64, u64, u64, usize)>,
                          w0: &mut u64,
                          w1: &mut u64,
                          curr_cut: &mut u64| {
        part[v] = 0;
        let wv = v_weights[v];
        *w0 += wv;
        *w1 -= wv;
        *curr_cut = (*curr_cut as i64 - gain[v]) as u64;

        for &e in hg.vertex_nets(v) {
            let we = hg.net_weight(e);
            let we_i = we as i64;
            let p0_before = pins_0[e];
            let p1_before = pins_1[e];
            let pins = hg.net_pins(e);

            pins_0[e] = p0_before + 1;
            pins_1[e] = p1_before - 1;

            if p0_before == 0 {
                // Net just entered Side 0: remaining pins in Side 1 gain `+we` and `+we` connectivity.
                for &u in pins {
                    if part[u] == 1 {
                        gain[u] += we_i;
                        conn_0[u] = conn_0[u].saturating_add(we);
                        heap.push((gain[u], conn_0[u], tie[u], u));
                    }
                }
            }

            if p1_before == 2 {
                // Exactly 1 pin `u` remains in Side 1: moving `u` now uncuts `e` (`+we`).
                for &u in pins {
                    if part[u] == 1 {
                        gain[u] += we_i;
                        heap.push((gain[u], conn_0[u], tie[u], u));
                        break;
                    }
                }
            }
        }
    };

    if v_weights[start_v] <= max_w[0] {
        apply_to_side0(
            start_v,
            &mut part,
            &mut pins_0,
            &mut pins_1,
            &mut gain,
            &mut conn_0,
            &mut heap,
            &mut w0,
            &mut w1,
            &mut curr_cut,
        );
        move_seq.push(start_v);
    } else {
        heap.push((gain[start_v], conn_0[start_v], tie[start_v], start_v));
    }

    let mut best_prefix = move_seq.len();
    let mut best_key = (
        w0.saturating_sub(max_w[0])
            .saturating_add(w1.saturating_sub(max_w[1])),
        curr_cut,
        w0.abs_diff(target_w0),
    );

    while let Some((g, c0, _, v)) = heap.pop() {
        if part[v] == 0 || g != gain[v] || c0 != conn_0[v] {
            continue;
        }

        let wv = v_weights[v];

        if w0.saturating_add(wv) > max_w[0] {
            continue;
        }

        apply_to_side0(
            v,
            &mut part,
            &mut pins_0,
            &mut pins_1,
            &mut gain,
            &mut conn_0,
            &mut heap,
            &mut w0,
            &mut w1,
            &mut curr_cut,
        );
        move_seq.push(v);

        let excess = w0
            .saturating_sub(max_w[0])
            .saturating_add(w1.saturating_sub(max_w[1]));
        let key = (excess, curr_cut, w0.abs_diff(target_w0));

        if key < best_key {
            best_key = key;
            best_prefix = move_seq.len();
        }

        if w0 >= max_w[0] {
            break;
        }
    }

    // Reconstruct the best prefix partition along the growing trajectory.
    let mut best_part = vec![1u8; n];

    for &v in &move_seq[..best_prefix] {
        best_part[v] = 0;
    }

    best_part
}

/// Sweep a 1D spectral embedding `values` in ascending (`!reverse`) or descending (`reverse`)
/// order and choose the minimum-cut balanced prefix.
fn sweep_order_bisection(
    hg: &Hypergraph,
    values: &[f64],
    reverse: bool,
    target_w0: u64,
    max_w: [u64; 2],
) -> Vec<u8> {
    let n = hg.num_vertices();
    let num_nets = hg.num_nets();
    let v_weights = hg.vertex_weights();
    let total_w = hg.total_vertex_weight();

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let ord = values[a].total_cmp(&values[b]);
        let directed = if reverse { ord.reverse() } else { ord };
        directed.then(a.cmp(&b))
    });

    let mut pins_0 = vec![0usize; num_nets];
    let mut pins_1: Vec<usize> = (0..num_nets).map(|e| hg.net_pins(e).len()).collect();
    let mut w0 = 0u64;
    let mut w1 = total_w;
    let mut curr_cut = 0u64;

    let mut best_split = 0usize;
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    for (idx, &v) in order.iter().enumerate() {
        let wv = v_weights[v];
        w0 += wv;
        w1 -= wv;

        for &e in hg.vertex_nets(v) {
            let we = hg.net_weight(e);
            let p0 = pins_0[e];
            let p1 = pins_1[e];

            if p0 == 0 && p1 > 1 {
                curr_cut = curr_cut.saturating_add(we);
            } else if p0 > 0 && p1 == 1 {
                curr_cut = curr_cut.saturating_sub(we);
            }

            pins_0[e] = p0 + 1;
            pins_1[e] = p1 - 1;
        }

        let excess = w0
            .saturating_sub(max_w[0])
            .saturating_add(w1.saturating_sub(max_w[1]));
        let key = (excess, curr_cut, w0.abs_diff(target_w0));

        if key < best_key {
            best_key = key;
            best_split = idx + 1;
        }
    }

    let mut part = vec![1u8; n];

    for &v in &order[..best_split] {
        part[v] = 0;
    }

    part
}

/// Compute up to `num_vecs` lowest non-trivial approximate eigenvectors (Fiedler subspace) of
/// the normalized clique-expanded hypergraph Laplacian $L_{\mathrm{sym}} = I - D^{-1/2} A D^{-1/2}$
/// using matrix-free $O(\text{pins})$ symmetric Lanczos deflated against $u_0 \propto D^{1/2} \mathbf{1}$.
pub(crate) fn spectral_fiedler_vectors(
    hg: &Hypergraph,
    num_vecs: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let n = hg.num_vertices();

    if n < 4 || num_vecs == 0 {
        return Vec::new();
    }

    // Compute exact clique-expanded weighted degree `d[v] = Σ_{e ∋ v} w(e)`.
    let mut deg = vec![0.0f64; n];

    for e in 0..hg.num_nets() {
        let pins = hg.net_pins(e);

        if pins.len() < 2 || pins.len() > MAX_COARSEN_NET_SIZE {
            continue;
        }

        let we = hg.net_weight(e) as f64;

        for &v in pins {
            deg[v] += we;
        }
    }

    let mut inv_sqrt_d = vec![0.0f64; n];
    let mut u0 = vec![0.0f64; n];
    let mut u0_norm_sq = 0.0f64;

    for i in 0..n {
        if deg[i] > 0.0 {
            let sd = deg[i].sqrt();
            inv_sqrt_d[i] = 1.0 / sd;
            u0[i] = sd;
            u0_norm_sq += deg[i];
        }
    }

    if u0_norm_sq <= 0.0 {
        return Vec::new();
    }

    let u0_inv = 1.0 / u0_norm_sq.sqrt();

    for x in &mut u0 {
        *x *= u0_inv;
    }

    // Initialize deterministic starting vector orthogonal to `u0` (zero on isolated nodes).
    let mut rng = SplitMix64::new(seed);
    let mut q0 = vec![0.0f64; n];

    for i in 0..n {
        if deg[i] > 0.0 {
            let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            q0[i] = u - 0.5;
        }
    }

    orthogonalize_against(&mut q0, &u0);
    let nrm0 = vec_norm(&q0);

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
        apply_norm_laplacian(hg, &inv_sqrt_d, &basis[step], &mut scaled, &mut w);

        // Deflate nullspace `u0` and full-reorthogonalize.
        orthogonalize_against(&mut w, &u0);

        let a = dot(&basis[step], &w);
        alpha.push(a);

        for _ in 0..2 {
            orthogonalize_against(&mut w, &u0);

            for prev in &basis {
                let h = dot(prev, &w);

                for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                    *wi -= h * pi;
                }
            }
        }

        let b = vec_norm(&w);

        if b <= 1e-12 || step + 1 == max_steps {
            break;
        }

        beta.push(b);
        let inv_b = 1.0 / b;
        let next_q: Vec<f64> = w.iter().map(|&wi| wi * inv_b).collect();
        basis.push(next_q);
    }

    let m = alpha.len();

    if m == 0 {
        return Vec::new();
    }

    let eigvecs_t = tridiagonal_smallest_eigenvectors(&alpha, &beta, num_vecs.min(m));
    let mut out = Vec::with_capacity(eigvecs_t.len());

    for eigvec_t in eigvecs_t {
        let mut fiedler = vec![0.0f64; n];

        for (j, &coeff) in eigvec_t.iter().enumerate() {
            for (dst, &bj) in fiedler.iter_mut().zip(basis[j].iter()) {
                *dst += coeff * bj;
            }
        }

        // Convert normalized eigenvector back to generalized Fiedler coordinate `x = D^{-1/2} y`.
        for i in 0..n {
            if deg[i] > 0.0 {
                fiedler[i] *= inv_sqrt_d[i];
            } else {
                fiedler[i] = 0.0;
            }
        }

        out.push(fiedler);
    }

    out
}

/// Matrix-free application `y = L_sym x = x - D^{-1/2} A D^{-1/2} x` in $O(\text{pins})$.
fn apply_norm_laplacian(
    hg: &Hypergraph,
    inv_sqrt_d: &[f64],
    x: &[f64],
    scaled: &mut [f64],
    y: &mut [f64],
) {
    let n = hg.num_vertices();

    for i in 0..n {
        scaled[i] = x[i] * inv_sqrt_d[i];
        y[i] = 0.0;
    }

    for e in 0..hg.num_nets() {
        let pins = hg.net_pins(e);
        let p_len = pins.len();

        if !(2..=MAX_COARSEN_NET_SIZE).contains(&p_len) {
            continue;
        }

        let coeff = (hg.net_weight(e) as f64) / ((p_len - 1) as f64);
        let mut sum = 0.0f64;

        for &v in pins {
            sum += scaled[v];
        }

        for &v in pins {
            y[v] += coeff * (sum - scaled[v]);
        }
    }

    for i in 0..n {
        if inv_sqrt_d[i] > 0.0 {
            y[i] = x[i] - inv_sqrt_d[i] * y[i];
        } else {
            y[i] = 0.0;
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn vec_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn orthogonalize_against(v: &mut [f64], unit: &[f64]) {
    let proj = dot(v, unit);

    for (vi, &ui) in v.iter_mut().zip(unit.iter()) {
        *vi -= proj * ui;
    }
}

/// Implicit QL algorithm with Wilkinson shifts to compute the eigenvectors corresponding to
/// the `count` smallest eigenvalues of a tiny symmetric tridiagonal matrix `(diag, off)`.
pub(crate) fn tridiagonal_smallest_eigenvectors(
    diag: &[f64],
    off: &[f64],
    count: usize,
) -> Vec<Vec<f64>> {
    let m = diag.len();

    if m == 0 || count == 0 {
        return Vec::new();
    }

    if m == 1 {
        return vec![vec![1.0]];
    }

    let mut d = diag.to_vec();
    let mut e = vec![0.0f64; m];

    e[..(m - 1)].copy_from_slice(&off[..(m - 1)]);

    // Column-major eigenvector matrix `z` initialized to identity (`z[col * m + row]`).
    let mut z = vec![0.0f64; m * m];

    for i in 0..m {
        z[i * m + i] = 1.0;
    }

    for l in 0..m {
        let mut iter = 0usize;

        loop {
            let mut k = l;

            while k + 1 < m {
                let dd = d[k].abs() + d[k + 1].abs();

                if e[k].abs() <= 1e-15 * dd {
                    break;
                }

                k += 1;
            }

            if k == l || iter >= 60 {
                break;
            }

            iter += 1;

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[k] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut early_zero = false;

            for i in (l..k).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let rr = f.hypot(g);
                e[i + 1] = rr;

                if rr == 0.0 {
                    d[i + 1] -= p;
                    e[k] = 0.0;
                    early_zero = true;
                    break;
                }

                s = f / rr;
                c = g / rr;
                g = d[i + 1] - p;
                let rr2 = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr2;
                d[i + 1] = g + p;
                g = c * rr2 - b;

                let col_i = i * m;
                let col_ip1 = (i + 1) * m;

                for row in 0..m {
                    let zi = z[col_i + row];
                    let zip1 = z[col_ip1 + row];
                    z[col_ip1 + row] = s * zi + c * zip1;
                    z[col_i + row] = c * zi - s * zip1;
                }
            }

            if early_zero {
                continue;
            }

            d[l] -= p;
            e[l] = g;
            e[k] = 0.0;
        }
    }

    let mut cols: Vec<usize> = (0..m).collect();
    cols.sort_unstable_by(|&a, &b| d[a].total_cmp(&d[b]).then(a.cmp(&b)));

    cols.into_iter()
        .take(count.min(m))
        .map(|col| z[col * m..(col + 1) * m].to_vec())
        .collect()
}
