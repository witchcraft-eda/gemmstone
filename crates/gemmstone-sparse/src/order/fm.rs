//! Fiduccia–Mattheyses (`FM`) 2-way boundary refinement and direct $k$-way `(λ - 1)` polish.

use super::multilevel::Hypergraph;
use super::rng::{GainHeap, SplitMix64};

/// Evaluate `(part_weights, pins_in_part, cut_weight)` for a 2-way partition (`part[v] in {0, 1}`).
pub(crate) fn evaluate_2way(hg: &Hypergraph, part: &[u8]) -> ([u64; 2], Vec<[usize; 2]>, u64) {
    let mut part_w = [0u64; 2];

    for (v, &p) in part.iter().enumerate() {
        part_w[p as usize] = part_w[p as usize].saturating_add(hg.vertex_weights()[v]);
    }

    let num_nets = hg.num_nets();
    let mut pins_in_part = vec![[0usize; 2]; num_nets];
    let mut cut_weight = 0u64;

    for (e, counts) in pins_in_part.iter_mut().enumerate() {
        for &v in hg.net_pins(e) {
            counts[part[v] as usize] += 1;
        }

        if counts[0] > 0 && counts[1] > 0 {
            cut_weight = cut_weight.saturating_add(hg.net_weight(e));
        }
    }

    (part_w, pins_in_part, cut_weight)
}

#[inline]
fn balance_excess(part_w: [u64; 2], max_w: [u64; 2]) -> u64 {
    part_w[0]
        .saturating_sub(max_w[0])
        .saturating_add(part_w[1].saturating_sub(max_w[1]))
}

fn pop_best_feasible(
    heap: &mut GainHeap,
    v_weights: &[u64],
    tie_key: &[u64],
    to_w: u64,
    to_max: u64,
    force_any: bool,
    deferred: &mut Vec<(usize, i64)>,
) -> Option<(usize, i64)> {
    const MAX_SCAN: usize = 8;

    deferred.clear();
    let mut chosen = None;

    for _ in 0..MAX_SCAN {
        let Some((v, g)) = heap.pop() else {
            break;
        };

        if force_any || to_w.saturating_add(v_weights[v]) <= to_max {
            chosen = Some((v, g));
            break;
        }

        deferred.push((v, g));
    }

    // Re-insert any skipped overweight candidates preserving deterministic tie keys.
    for &(v, g) in deferred.iter() {
        heap.push_or_update(v, g, tie_key[v]);
    }

    chosen
}

/// Run up to `num_passes` passes of 2-way boundary Fiduccia–Mattheyses (`FM`) refinement
/// preserving balance `part_w[s] <= max_w[s]` (or strictly reducing overweight excess when the
/// input partition starts out of balance), with exact incremental $O(\sum_{e \ni v} |e|)$ gain
/// updates, zero-gain balance-improving tie-breaking, and rollback to the best prefix.
///
/// Returns the final exact `cut_weight`.
pub(crate) fn fm_refine_2way(
    hg: &Hypergraph,
    part: &mut [u8],
    target_w0: u64,
    max_w: [u64; 2],
    num_passes: usize,
    seed: u64,
) -> u64 {
    let n = hg.num_vertices();

    let (mut part_w, mut pins_in_part, mut cut_weight) = evaluate_2way(hg, part);

    if n <= 1 || num_passes == 0 {
        return cut_weight;
    }

    let v_weights = hg.vertex_weights();
    let mut gain = vec![0i64; n];
    let mut is_boundary = vec![false; n];
    let mut locked = vec![false; n];
    let mut tie_key = vec![0u64; n];
    let mut heaps = [GainHeap::new(n), GainHeap::new(n)];
    let mut move_log: Vec<(usize, u8)> = Vec::with_capacity(n.min(1024));
    let mut deferred_0: Vec<(usize, i64)> = Vec::with_capacity(8);
    let mut deferred_1: Vec<(usize, i64)> = Vec::with_capacity(8);

    for pass in 0..num_passes {
        let mut rng = SplitMix64::new(SplitMix64::derive(seed, pass as u64 + 1));

        for t in &mut tie_key {
            *t = rng.next_u64();
        }

        gain.fill(0);
        is_boundary.fill(false);
        locked.fill(false);
        heaps[0].clear();
        heaps[1].clear();
        move_log.clear();

        // Compute exact initial gains for all vertices and identify boundary vertices in O(pins).
        for (e, counts) in pins_in_part.iter().enumerate() {
            let we = hg.net_weight(e) as i64;
            let pins = hg.net_pins(e);

            if counts[0] == 0 || counts[1] == 0 {
                for &v in pins {
                    gain[v] -= we;
                }
            } else {
                for &v in pins {
                    is_boundary[v] = true;
                }

                if counts[0] == 1 {
                    for &v in pins {
                        if part[v] == 0 {
                            gain[v] += we;
                            break;
                        }
                    }
                }

                if counts[1] == 1 {
                    for &v in pins {
                        if part[v] == 1 {
                            gain[v] += we;
                            break;
                        }
                    }
                }
            }
        }

        let mut boundary_count = 0usize;

        for v in 0..n {
            if is_boundary[v] {
                let s = part[v] as usize;
                heaps[s].push_or_update(v, gain[v], tie_key[v]);
                boundary_count += 1;
            }
        }

        // If a side is currently overweight and has no boundary vertices (e.g. disconnected
        // components or isolated vertices), populate its heap so rebalancing can move vertices out.
        for s in 0..2 {
            if part_w[s] > max_w[s] && heaps[s].is_empty() {
                for v in 0..n {
                    if part[v] as usize == s {
                        heaps[s].push_or_update(v, gain[v], tie_key[v]);
                    }
                }
            }
        }

        if heaps[0].is_empty() && heaps[1].is_empty() {
            break;
        }

        let max_no_improve = boundary_count.clamp(64, 256);
        let mut curr_cut = cut_weight;
        let mut best_cut = curr_cut;
        let mut best_excess = balance_excess(part_w, max_w);
        let mut best_imb = part_w[0].abs_diff(target_w0);
        let mut best_idx = 0usize;
        let mut no_improve = 0usize;

        while no_improve < max_no_improve {
            let over_0 = part_w[0] > max_w[0];
            let over_1 = part_w[1] > max_w[1];

            let selected = if over_0 {
                pop_best_feasible(
                    &mut heaps[0],
                    v_weights,
                    &tie_key,
                    part_w[1],
                    max_w[1],
                    true,
                    &mut deferred_0,
                )
                .map(|(v, g)| (0usize, v, g))
            } else if over_1 {
                pop_best_feasible(
                    &mut heaps[1],
                    v_weights,
                    &tie_key,
                    part_w[0],
                    max_w[0],
                    true,
                    &mut deferred_1,
                )
                .map(|(v, g)| (1usize, v, g))
            } else {
                let c0 = pop_best_feasible(
                    &mut heaps[0],
                    v_weights,
                    &tie_key,
                    part_w[1],
                    max_w[1],
                    false,
                    &mut deferred_0,
                );
                let c1 = pop_best_feasible(
                    &mut heaps[1],
                    v_weights,
                    &tie_key,
                    part_w[0],
                    max_w[0],
                    false,
                    &mut deferred_1,
                );

                match (c0, c1) {
                    (Some((v0, g0)), Some((v1, g1))) => {
                        let pick_0 = if g0 != g1 {
                            g0 > g1
                        } else {
                            let imb0 = part_w[0].saturating_sub(v_weights[v0]).abs_diff(target_w0);
                            let imb1 = part_w[0].saturating_add(v_weights[v1]).abs_diff(target_w0);
                            imb0 <= imb1
                        };

                        if pick_0 {
                            heaps[1].push_or_update(v1, g1, tie_key[v1]);
                            Some((0usize, v0, g0))
                        } else {
                            heaps[0].push_or_update(v0, g0, tie_key[v0]);
                            Some((1usize, v1, g1))
                        }
                    }
                    (Some((v0, g0)), None) => Some((0usize, v0, g0)),
                    (None, Some((v1, g1))) => Some((1usize, v1, g1)),
                    (None, None) => None,
                }
            };

            let Some((from, v, g)) = selected else {
                break;
            };

            let to = 1 - from;
            let wv = v_weights[v];

            locked[v] = true;
            part[v] = to as u8;
            part_w[from] -= wv;
            part_w[to] += wv;
            curr_cut = (curr_cut as i64 - g) as u64;
            move_log.push((v, from as u8));

            // Incremental gain updates for every incident net of `v`.
            for &e in hg.vertex_nets(v) {
                let we = hg.net_weight(e) as i64;
                let pins = hg.net_pins(e);
                let f_before = pins_in_part[e][from];
                let t_before = pins_in_part[e][to];

                // Before updating counts: check critical states on `to`.
                if t_before == 0 {
                    for &u in pins {
                        if u != v && !locked[u] {
                            gain[u] += we;
                            heaps[from].push_or_update(u, gain[u], tie_key[u]);
                        }
                    }
                } else if t_before == 1 {
                    for &u in pins {
                        if u != v && part[u] as usize == to {
                            if !locked[u] {
                                gain[u] -= we;
                                heaps[to].update_if_present(u, gain[u]);
                            }
                            break;
                        }
                    }
                }

                pins_in_part[e][from] = f_before - 1;
                pins_in_part[e][to] = t_before + 1;

                let f_after = f_before - 1;

                // After updating counts: check critical states on `from`.
                if f_after == 0 {
                    for &u in pins {
                        if u != v && !locked[u] {
                            gain[u] -= we;
                            heaps[to].update_if_present(u, gain[u]);
                        }
                    }
                } else if f_after == 1 {
                    for &u in pins {
                        if part[u] as usize == from {
                            if !locked[u] {
                                gain[u] += we;
                                heaps[from].push_or_update(u, gain[u], tie_key[u]);
                            }
                            break;
                        }
                    }
                }
            }

            let curr_excess = balance_excess(part_w, max_w);
            let curr_imb = part_w[0].abs_diff(target_w0);

            if (curr_excess, curr_cut, curr_imb) < (best_excess, best_cut, best_imb) {
                best_excess = curr_excess;
                best_cut = curr_cut;
                best_imb = curr_imb;
                best_idx = move_log.len();
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        }

        // Roll back suffix moves after `best_idx` in reverse order.
        for &(v, old_part) in move_log[best_idx..].iter().rev() {
            let new_part = part[v] as usize;
            let old = old_part as usize;
            let wv = v_weights[v];

            part[v] = old_part;
            part_w[new_part] -= wv;
            part_w[old] += wv;

            for &e in hg.vertex_nets(v) {
                pins_in_part[e][new_part] -= 1;
                pins_in_part[e][old] += 1;
            }
        }

        cut_weight = best_cut;

        if best_idx == 0 {
            break;
        }
    }

    debug_assert_eq!(cut_weight, evaluate_2way(hg, part).2);
    cut_weight
}

/// Direct $k$-way greedy boundary refinement minimizing KaHyPar's `(λ - 1)` connectivity
/// metric (tie-breaking on `cut_weight` and balance) using $O(\text{pins})$ net-part counts.
pub(crate) fn fm_refine_kway(
    hg: &Hypergraph,
    part_of: &mut [usize],
    k: usize,
    max_part_w: u64,
    num_passes: usize,
    seed: u64,
) {
    let n = hg.num_vertices();
    let num_nets = hg.num_nets();

    if n <= 1 || k <= 1 {
        return;
    }

    let v_weights = hg.vertex_weights();
    let mut part_w = vec![0u64; k];

    for (v, &p) in part_of.iter().enumerate() {
        part_w[p] = part_w[p].saturating_add(v_weights[v]);
    }

    // Build compact `(part, pin_count)` lists per net (`O(pins)` total storage for any `k`).
    let mut net_counts: Vec<Vec<(usize, usize)>> = Vec::with_capacity(num_nets);

    for e in 0..num_nets {
        let mut counts: Vec<(usize, usize)> = Vec::new();

        for &v in hg.net_pins(e) {
            let p = part_of[v];

            if let Some(entry) = counts.iter_mut().find(|(part, _)| *part == p) {
                entry.1 += 1;
            } else {
                counts.push((p, 1));
            }
        }

        net_counts.push(counts);
    }

    let mut cand_stamp = vec![0usize; k];
    let mut stamp = 0usize;
    let mut cand_parts: Vec<usize> = Vec::with_capacity(k.min(32));
    let mut order: Vec<usize> = Vec::with_capacity(n);

    // Phase 1: greedily rebalance any overweight part into underweight parts.
    for rebal_pass in 0..4 {
        let mut any_over = false;

        for &w in &part_w {
            if w > max_part_w {
                any_over = true;
                break;
            }
        }

        if !any_over {
            break;
        }

        let mut moved = false;
        let mut rng = SplitMix64::new(SplitMix64::derive(seed, 0x1000 + rebal_pass as u64));
        order.clear();

        for v in 0..n {
            if part_w[part_of[v]] > max_part_w {
                order.push(v);
            }
        }

        rng.shuffle(&mut order);

        for &v in &order {
            let from = part_of[v];

            if part_w[from] <= max_part_w {
                continue;
            }

            let wv = v_weights[v];
            stamp += 1;
            cand_parts.clear();

            for &e in hg.vertex_nets(v) {
                for &(p, _) in &net_counts[e] {
                    if p != from && cand_stamp[p] != stamp && part_w[p] + wv <= max_part_w {
                        cand_stamp[p] = stamp;
                        cand_parts.push(p);
                    }
                }
            }

            // If no adjacent part has room, fall back to the lightest feasible part globally.
            if cand_parts.is_empty() {
                if let Some((best_p, _)) = part_w
                    .iter()
                    .enumerate()
                    .filter(|&(p, &w)| p != from && w.saturating_add(wv) <= max_part_w)
                    .min_by_key(|&(_, &w)| w)
                {
                    cand_parts.push(best_p);
                } else {
                    continue;
                }
            }

            let mut best_to = from;
            let mut best_key = (i64::MAX, i64::MAX, u64::MAX);

            for &to in &cand_parts {
                let (d_conn, d_cut) = kway_move_deltas(hg, &net_counts, v, from, to);
                let key = (d_conn, d_cut, part_w[to]);

                if key < best_key {
                    best_key = key;
                    best_to = to;
                }
            }

            if best_to != from {
                apply_kway_move(hg, part_of, &mut part_w, &mut net_counts, v, from, best_to);
                moved = true;
            }
        }

        if !moved {
            break;
        }
    }

    // Phase 2: greedy boundary `(λ - 1)` connectivity polish passes.
    let polish_passes = num_passes.clamp(1, 6);

    for pass in 0..polish_passes {
        order.clear();

        for v in 0..n {
            let on_boundary = hg.vertex_nets(v).iter().any(|&e| net_counts[e].len() >= 2);

            if on_boundary {
                order.push(v);
            }
        }

        if order.is_empty() {
            break;
        }

        let mut rng = SplitMix64::new(SplitMix64::derive(seed, 0x2000 + pass as u64));
        rng.shuffle(&mut order);

        let mut moved = false;

        for &v in &order {
            let from = part_of[v];
            let wv = v_weights[v];

            stamp += 1;
            cand_parts.clear();

            for &e in hg.vertex_nets(v) {
                for &(p, _) in &net_counts[e] {
                    if p != from && cand_stamp[p] != stamp {
                        cand_stamp[p] = stamp;

                        if part_w[p].saturating_add(wv) <= max_part_w {
                            cand_parts.push(p);
                        }
                    }
                }
            }

            if cand_parts.is_empty() {
                continue;
            }

            let mut best_to = from;
            let mut best_key = (0i64, 0i64, part_w[from]);

            for &to in &cand_parts {
                let (d_conn, d_cut) = kway_move_deltas(hg, &net_counts, v, from, to);
                let improves = d_conn < 0
                    || (d_conn == 0 && d_cut < 0)
                    || (d_conn == 0 && d_cut == 0 && part_w[to].saturating_add(wv) < part_w[from]);

                if improves {
                    let key = (d_conn, d_cut, part_w[to].saturating_add(wv));

                    if best_to == from || key < best_key {
                        best_key = key;
                        best_to = to;
                    }
                }
            }

            if best_to != from {
                apply_kway_move(hg, part_of, &mut part_w, &mut net_counts, v, from, best_to);
                moved = true;
            }
        }

        if !moved {
            break;
        }
    }
}

#[inline]
fn kway_move_deltas(
    hg: &Hypergraph,
    net_counts: &[Vec<(usize, usize)>],
    v: usize,
    from: usize,
    to: usize,
) -> (i64, i64) {
    let mut delta_conn = 0i64;
    let mut delta_cut = 0i64;

    for &e in hg.vertex_nets(v) {
        let we = hg.net_weight(e) as i64;
        let counts = &net_counts[e];
        let spanned = counts.len();
        let mut cnt_from = 0usize;
        let mut cnt_to = 0usize;

        for &(p, c) in counts {
            if p == from {
                cnt_from = c;
            } else if p == to {
                cnt_to = c;
            }
        }

        let leaves_from = usize::from(cnt_from == 1);
        let enters_to = usize::from(cnt_to == 0);

        delta_conn += (enters_to as i64 - leaves_from as i64) * we;

        let was_cut = spanned >= 2;
        let spanned_after = spanned + enters_to - leaves_from;
        let now_cut = spanned_after >= 2;

        if was_cut && !now_cut {
            delta_cut -= we;
        } else if !was_cut && now_cut {
            delta_cut += we;
        }
    }

    (delta_conn, delta_cut)
}

fn apply_kway_move(
    hg: &Hypergraph,
    part_of: &mut [usize],
    part_w: &mut [u64],
    net_counts: &mut [Vec<(usize, usize)>],
    v: usize,
    from: usize,
    to: usize,
) {
    let wv = hg.vertex_weights()[v];
    part_of[v] = to;
    part_w[from] -= wv;
    part_w[to] += wv;

    for &e in hg.vertex_nets(v) {
        let counts = &mut net_counts[e];

        if let Some(pos) = counts.iter().position(|&(p, _)| p == from) {
            if counts[pos].1 == 1 {
                counts.swap_remove(pos);
            } else {
                counts[pos].1 -= 1;
            }
        }

        if let Some(entry) = counts.iter_mut().find(|(p, _)| *p == to) {
            entry.1 += 1;
        } else {
            counts.push((to, 1));
        }
    }
}
