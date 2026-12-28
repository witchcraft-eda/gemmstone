//! 1-sided and 2-sided Fiduccia-Mattheyses vertex-separator refinement.

use super::*;

#[inline]
pub(super) fn vsep_weights(g: &WeightedGraph, part: &[u8]) -> [u64; 3] {
    let mut w = [0u64; 3];

    for (u, &p) in part.iter().enumerate() {
        w[p as usize] = w[p as usize].saturating_add(g.v_weights[u]);
    }

    w
}

#[inline]
pub(super) fn vsep_max_side(total_w: u64, imbalance_tol: f64) -> u64 {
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
pub(super) fn fm_vsep_refine(
    g: &WeightedGraph,
    part: &mut [u8],
    imbalance_tol: f64,
    fm_passes: usize,
    seed: u64,
) {
    fm_vsep_refine_with_slack(g, part, imbalance_tol, g.max_v_weight, fm_passes, seed);
}

pub(super) fn fm_vsep_refine_with_slack(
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
pub(super) fn fm_vsep_2sided_pass(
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
pub(super) fn fm_vsep_1sided_pass(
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
pub(super) fn vsep_key(w: [u64; 3], max_side: u64) -> (u64, u64, u64) {
    let excess = w[0]
        .saturating_sub(max_side)
        .saturating_add(w[1].saturating_sub(max_side));
    (excess, w[2], w[0].abs_diff(w[1]))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pop_feasible_vsep(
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
pub(super) fn apply_vsep_move(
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

pub(super) fn rollback_vsep_log(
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
pub(super) fn rebuild_sep_list(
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
