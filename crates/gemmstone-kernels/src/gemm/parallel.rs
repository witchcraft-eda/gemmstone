//! Split disjoint output tiles across lanes, preserving each dot product's reduction order.
use super::{GemmBackendPolicy, GemmDispatchOptions, Product, serial::SerialKernel};
use gemmstone_core::{Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack};
#[cfg(feature = "std")]
use std::sync::Mutex;

#[cfg(feature = "std")]
const MAX_FLAT_TILES: usize = 64;

#[cfg(feature = "std")]
type TileSlot<'a, A, B, T> =
    Mutex<Option<(MatrixView<'a, A>, MatrixView<'a, B>, MatrixViewMut<'a, T>)>>;

/// Lease once per serial partition. A complex 4M partition runs all its
/// real subproducts under the same lease.
#[inline]
fn serial_backend<'a>(
    exec: Executor<'a>,
    backend: GemmBackendPolicy,
    m: usize,
    k: usize,
    n: usize,
) -> (
    Option<gemmstone_core::MatrixUnitLease<'a>>,
    GemmBackendPolicy,
) {
    if backend != GemmBackendPolicy::Auto || m < 16 || k < 16 || n < 8 {
        return (None, backend);
    }
    let work = m.saturating_mul(n).saturating_mul(k);
    match exec.acquire_matrix_unit_or_spill(work) {
        Some(lease) => (Some(lease), backend),
        None => (None, GemmBackendPolicy::ForceVector),
    }
}

#[inline]
fn worth_parallelizing(
    exec: Executor<'_>,
    m: usize,
    k: usize,
    n: usize,
    real_work_factor: usize,
    opts: GemmDispatchOptions,
) -> bool {
    let min_flops = opts
        .min_parallel_flops
        .unwrap_or_else(|| exec.coprocessor_thresholds().intra_min_flops);
    let min_edge = if opts.min_parallel_flops.is_some() {
        16
    } else {
        32
    };
    let work = m
        .saturating_mul(n)
        .saturating_mul(k)
        .saturating_mul(real_work_factor);
    work >= min_flops && (m >= min_edge || n >= min_edge)
}

#[inline]
fn split_point(dim: usize, left_lanes: usize, total_lanes: usize) -> usize {
    let target = dim.checked_mul(left_lanes).map_or_else(
        || ((dim as u128 * left_lanes as u128) / total_lanes as u128) as usize,
        |scaled| scaled / total_lanes,
    );

    if dim >= 64 {
        (target / 32 * 32).max(32).min(dim - 1)
    } else if dim >= 32 {
        (target / 16 * 16).max(16).min(dim - 1)
    } else {
        target.clamp(1, dim - 1)
    }
}

/// Choose a balanced 2D `(grid_m, grid_n)` partition with `grid_m * grid_n <= lanes`
/// minimizing per-tile perimeter `m / gm + n / gn` (which minimizes total A+B panel packing).
///
/// On perimeter ties, prefers splitting the microkernel's `M` side finer (`prefer_more_rows`)
/// so each worker's `MC x KC` A macro-panel fits in a single L2-resident pass while keeping
/// the `N` side wide for L1d reuse of packed B micro-panels.
#[cfg(feature = "std")]
#[inline]
fn choose_grid(m: usize, n: usize, lanes: usize, prefer_more_rows: bool) -> (usize, usize) {
    let max_gm = m.min(lanes).max(1);
    let max_gn = n.min(lanes).max(1);
    let mut best = (1usize, 1usize);
    let mut best_tiles = 1usize;
    let mut best_perim = usize::MAX;

    for gm in 1..=max_gm {
        if !lanes.is_multiple_of(gm) {
            continue;
        }
        let gn = (lanes / gm).min(max_gn);
        if gm > 1 && m / gm < 12 {
            continue;
        }
        if gn > 1 && n / gn < 16 {
            continue;
        }
        let tiles = gm * gn;
        let perim = m.div_ceil(gm) + n.div_ceil(gn);
        let better_tie = perim == best_perim
            && ((prefer_more_rows && gm > best.0) || (!prefer_more_rows && gn > best.1));
        if tiles > best_tiles || (tiles == best_tiles && (perim < best_perim || better_tie)) {
            best = (gm, gn);
            best_tiles = tiles;
            best_perim = perim;
        }
    }

    if best_tiles == 1 && lanes > 1 {
        if m >= n && m >= 2 {
            (lanes.min(m), 1)
        } else if n >= 2 {
            (1, lanes.min(n))
        } else {
            (1, 1)
        }
    } else {
        best
    }
}

/// Partition `dim` into `parts` non-empty contiguous ranges with minimal thread skew, aligning
/// interior cuts to `align` when doing so keeps skew small (falling back to 4-element alignment
/// for compact tiles so lean tail microkernels execute with zero load imbalance).
#[cfg(feature = "std")]
#[inline]
fn split_bounds(dim: usize, parts: usize, align: usize, out: &mut [usize; MAX_FLAT_TILES + 1]) {
    out[0] = 0;
    out[parts] = dim;
    if parts <= 1 {
        return;
    }
    let eff_align = if align > 1 && dim >= parts.saturating_mul(align).saturating_mul(6) {
        align
    } else if align >= 8 && dim >= parts.saturating_mul(16) {
        4
    } else {
        1
    };

    if eff_align > 1 {
        let total_chunks = dim / eff_align;
        let tail = dim % eff_align;
        let base = total_chunks / parts;
        let rem = total_chunks % parts;
        let mut pos = 0usize;
        for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
            let chunks = base + usize::from(i <= rem);
            pos += chunks * eff_align;
            let min_pos = i;
            let max_pos = dim - (parts - i);
            *slot = pos.clamp(min_pos, max_pos);
        }
        // Keep the last slice balanced when `rem == 0` and `tail` is small (already handled).
        let _ = tail;
        return;
    }

    let base = dim / parts;
    let rem = dim % parts;
    let mut pos = 0usize;
    for (i, slot) in out.iter_mut().enumerate().take(parts).skip(1) {
        pos += base + usize::from(i <= rem);
        *slot = pos;
    }
}

pub(super) fn multiply<A: KernelScalar, B: KernelScalar, T: SerialKernel<A, B>>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, T>,
    product: Product<T>,
    exec: Executor<'_>,
    opts: GemmDispatchOptions,
    stack: &mut MemStack,
) {
    let lanes = opts.lanes(exec);
    let (m, k, n) = (left.nrows(), left.ncols(), right.ncols());

    if lanes <= 1 || !worth_parallelizing(exec, m, k, n, T::REAL_WORK_FACTOR, opts) {
        let (_lease, backend) = serial_backend(exec, opts.backend, m, k, n);
        T::serial_gemm(left, right, output, product, backend, stack);
        return;
    }

    #[cfg(feature = "std")]
    if lanes <= MAX_FLAT_TILES {
        // On x86_64, column-major `C` (`rs == 1, cs != 1`) is transposed inside `portable::multiply`,
        // swapping the microkernel's `M` (MR=12) and `N` (NR=16/32) axes.
        let col_major_c =
            cfg!(target_arch = "x86_64") && output.strides().0 == 1 && output.strides().1 != 1;
        let (gm, gn) = choose_grid(m, n, lanes, !col_major_c);
        let num_tiles = gm * gn;
        if num_tiles > 1 && num_tiles <= MAX_FLAT_TILES {
            let mut row_cuts = [0usize; MAX_FLAT_TILES + 1];
            let mut col_cuts = [0usize; MAX_FLAT_TILES + 1];
            let (row_align, col_align) = if col_major_c { (16, 12) } else { (12, 16) };
            split_bounds(m, gm, row_align, &mut row_cuts);
            split_bounds(n, gn, col_align, &mut col_cuts);

            // Split `output` into strictly disjoint tiles on the stack with zero heap allocations
            // and zero `unsafe`: each `Mutex` is claimed once by its unique `tile_idx`.
            let slots: [TileSlot<'_, A, B, T>; MAX_FLAT_TILES] =
                core::array::from_fn(|_| Mutex::new(None));

            let mut rem_a = left;
            let mut rem_c = output;
            for ri in 0..gm {
                let rows = row_cuts[ri + 1] - row_cuts[ri];
                let (a_row, a_rest) = if ri + 1 == gm {
                    (rem_a, rem_a)
                } else {
                    rem_a.split_at_rows(rows).expect("interior row split")
                };
                let (mut c_row, c_rest) = if ri + 1 == gm {
                    let empty = rem_c;
                    (empty, MatrixViewMut::from_row_major(&mut [], 0, 0).unwrap())
                } else {
                    rem_c.split_at_rows(rows).expect("interior row split")
                };
                rem_a = a_rest;
                rem_c = c_rest;

                let mut rem_b = right;
                for ci in 0..gn {
                    let cols = col_cuts[ci + 1] - col_cuts[ci];
                    let (b_col, b_rest) = if ci + 1 == gn {
                        (rem_b, rem_b)
                    } else {
                        rem_b.split_at_columns(cols).expect("interior col split")
                    };
                    let (c_tile, c_col_rest) = if ci + 1 == gn {
                        let empty = c_row;
                        (empty, MatrixViewMut::from_row_major(&mut [], 0, 0).unwrap())
                    } else {
                        c_row.split_at_columns(cols).expect("interior col split")
                    };
                    rem_b = b_rest;
                    c_row = c_col_rest;

                    let idx = ri * gn + ci;
                    *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) =
                        Some((a_row, b_col, c_tile));
                }
            }

            exec.fission_for_each(num_tiles, stack, |tile_idx, sub_exec, sub_stack| {
                let (a_tile, b_tile, c_tile) = slots[tile_idx]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("unique tile ownership");
                let (_lease, backend) = serial_backend(
                    sub_exec,
                    opts.backend,
                    a_tile.nrows(),
                    a_tile.ncols(),
                    b_tile.ncols(),
                );
                T::serial_gemm(a_tile, b_tile, c_tile, product, backend, sub_stack);
            });
            return;
        }
    }

    let first = lanes / 2;
    let second = lanes - first;
    let mid = split_point(m.max(n), first, lanes);

    let (a1, a2, b1, b2, c1, c2) = if m >= n {
        let (top, bottom) = left.split_at_rows(mid).expect("interior row split");
        let (c1, c2) = output.split_at_rows(mid).expect("interior row split");
        (top, bottom, right, right, c1, c2)
    } else {
        let (west, east) = right.split_at_columns(mid).expect("interior column split");
        let (c1, c2) = output.split_at_columns(mid).expect("interior column split");
        (left, left, west, east, c1, c2)
    };

    let child = |cap| GemmDispatchOptions {
        max_parallel_lanes: Some(cap),
        ..opts
    };

    exec.join(
        stack,
        |e, s| multiply(a1, b1, c1, product, e, child(first), s),
        |e, s| multiply(a2, b2, c2, product, e, child(second), s),
    );
}
