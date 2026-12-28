//! Direct `f64` SME2 products using a 16-by-32 outer-product tile.
//!
//! Uses multi-panel `SourceA` packing for short depths (`k <= 128`) and a single-`smstart`
//! L1D-resident streaming `SourceA` path (`16 * kc <= 128 KiB`) for deeper contiguous `f64`
//! products (`k > 128`). All packing storage is carved from caller-supplied `&mut MemStack`.
use super::{SourceA, pack_panel, sme};
use crate::Accum;
use core::any::TypeId;
use gemmstone_core::{KernelReal, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq};

const STREAM_KC_MAX: usize = 1024;

fn config_for(rows: usize, depth: usize, cols: usize) -> (usize, usize) {
    if depth <= 32 {
        if rows > 32 && cols > 32 {
            (32, 4)
        } else {
            (32, 2)
        }
    } else if depth <= 64 {
        (64, 2)
    } else if depth <= 128 {
        (128, 2)
    } else {
        (256, 2)
    }
}

#[inline]
fn stream_kc_for(depth: usize) -> usize {
    depth.min(STREAM_KC_MAX)
}

pub(super) fn scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
    if !sme::sme2_available() {
        return StackReq::EMPTY;
    }

    if depth <= 128 || (depth <= 256 && cols <= 32 && rows > 32) {
        let (kc, mb) = config_for(rows, depth, cols);
        return StackReq::new_aligned::<[f64; 16]>(mb * kc, LANE_ALIGN);
    }

    if rows >= 16 && cols >= 16 {
        let kc = stream_kc_for(depth);
        return StackReq::new_aligned::<[f64; 16]>(kc, LANE_ALIGN);
    }

    StackReq::EMPTY
}

pub(super) fn multiply<Q: KernelReal, T: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, f64>,
    map: impl Fn(Q) -> f64 + Copy,
    accum: Accum,
    alpha: f64,
    stack: &mut MemStack,
) -> bool {
    let k = left.ncols();

    if !left.layout().is_non_negative_strides()
        || !right.layout().is_non_negative_strides()
        || !output.layout().is_non_negative_strides()
        || output.strides().1 != 1
        || right.strides().1 != 1
        || TypeId::of::<T>() != TypeId::of::<f64>()
        || !sme::sme2_available()
    {
        return false;
    }

    let brs = right.strides().0 as usize;
    let Some(b_flags) = brs.checked_mul(8 * 64).map(|v| v | 4) else {
        return false;
    };

    let short_depth = k <= 128 || (k <= 256 && right.ncols() <= 32 && left.nrows() > 32);

    if !short_depth {
        // Streaming 16x32 direct-B keeps each `kc x brs` B panel L2-resident (`<= 10 MiB`)
        // and the `16 x kc` packed A buffer L1D-resident (`<= 128 KiB`), avoiding DRAM
        // thrashing at `N >= 2048` while keeping a single `smstart`/`smstop` per `pc` slab.
        const B_L2_BUDGET_BYTES: usize = 10 * 1024 * 1024;
        let row_bytes = brs.saturating_mul(8);
        let max_l2_kc = B_L2_BUDGET_BYTES
            .checked_div(row_bytes)
            .map_or(STREAM_KC_MAX, |v| v.min(STREAM_KC_MAX));
        // Round down to a multiple of 64 (or keep exact `k` when `k <= max_l2_kc`) so slabs
        // stay evenly balanced and aligned with SME2 unrolled K loops.
        let kc_budget = if k <= max_l2_kc {
            k
        } else {
            (max_l2_kc / 64) * 64
        };

        if left.nrows() < 16
            || right.ncols() < 16
            || kc_budget < 64
            || left.strides().1 != 1
            || TypeId::of::<Q>() != TypeId::of::<f64>()
        {
            return false;
        }

        let kc_cap = kc_budget.min(stream_kc_for(k));
        let req = StackReq::new_aligned::<[f64; 16]>(kc_cap, LANE_ALIGN);

        if !stack.can_hold(req) {
            let small_kc = kc_cap.min(256);
            let small_req = StackReq::new_aligned::<[f64; 16]>(small_kc, LANE_ALIGN);

            if !stack.can_hold(small_req) {
                return false;
            }

            return run_stream(
                left, right, output, map, accum, alpha, b_flags, small_kc, stack,
            );
        }

        return run_stream(
            left, right, output, map, accum, alpha, b_flags, kc_cap, stack,
        );
    }

    let (kc, mb) = config_for(left.nrows(), k, right.ncols());
    let req = StackReq::new_aligned::<[f64; 16]>(mb * kc, LANE_ALIGN);

    if !stack.can_hold(req) {
        // Try smaller 1-panel fallback if stack is constrained.
        let small_req = StackReq::new_aligned::<[f64; 16]>(32, LANE_ALIGN);

        if !stack.can_hold(small_req) {
            return false;
        }

        return run(
            left, right, output, map, accum, alpha, b_flags, 32, 1, stack,
        );
    }

    run(
        left, right, output, map, accum, alpha, b_flags, kc, mb, stack,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_stream<Q: KernelReal, T: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, f64>,
    map: impl Fn(Q) -> f64 + Copy,
    accum: Accum,
    alpha: f64,
    b_flags: usize,
    kc_cap: usize,
    stack: &mut MemStack,
) -> bool {
    let (scratch, _) = stack.make_aligned_uninit::<[f64; 16]>(kc_cap, LANE_ALIGN);
    let ars = left.strides().0 as usize;
    let brs = right.strides().0 as usize;
    let crs = output.strides().0 as usize;

    let (Some(a_row_bytes), Some(c_row_bytes)) = (ars.checked_mul(8), crs.checked_mul(8)) else {
        return false;
    };

    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();
    let mut wrote_output = false;

    for pc in (0..k).step_by(kc_cap) {
        let kc = kc_cap.min(k - pc);
        let block_accum = if accum == Accum::Add || pc != 0 {
            Accum::Add
        } else {
            Accum::Replace
        };
        let acc_flag = usize::from(block_accum == Accum::Add);

        let descriptor = SourceA {
            // SAFETY: `pc < k`, `left` has unit column stride and scalar type `f64`.
            source: unsafe { left.as_ptr().add(pc).cast::<f64>() },
            row_bytes: a_row_bytes,
            packed: scratch.as_mut_ptr().cast(),
            rows: m,
            column_stride: 1,
            alpha,
        };

        // SAFETY: `Q == T == f64`, all strides are non-negative with `acs == bcs == ccs == 1`,
        // `scratch` holds `kc_cap * 16` f64 elements (sufficient for one streaming 16-row panel),
        // and flag bit 6 selects single-`smstart` streaming `SourceA` packing.
        let ok = unsafe {
            sme::f64_wide_kernel(
                (&descriptor as *const SourceA<f64>).cast(),
                right.as_ptr().add(pc * brs).cast(),
                output.as_mut_ptr().cast(),
                kc,
                n,
                c_row_bytes,
                m,
                8 | 64 | b_flags | acc_flag,
            )
        };

        if ok == 0 {
            if !wrote_output {
                return false;
            }

            super::fallback_subblock(
                left,
                right,
                output.reborrow(),
                map,
                |x: T| x.to_f64(),
                0,
                0,
                pc,
                m,
                n,
                kc,
                block_accum,
                alpha,
            );
        } else {
            wrote_output = true;
        }
    }

    true
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run<Q: KernelReal, T: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, f64>,
    map: impl Fn(Q) -> f64 + Copy,
    accum: Accum,
    alpha: f64,
    b_flags: usize,
    kc_cap: usize,
    mb_cap: usize,
    stack: &mut MemStack,
) -> bool {
    let (scratch, _) = stack.make_aligned_uninit::<[f64; 16]>(mb_cap * kc_cap, LANE_ALIGN);
    let ars = left.strides().0 as usize;
    let acs = left.strides().1 as usize;
    let brs = right.strides().0 as usize;
    let crs = output.strides().0 as usize;
    let Some(c_row_bytes) = crs.checked_mul(8) else {
        return false;
    };
    let a_row_bytes = ars.checked_mul(8);
    let source_a =
        a_row_bytes.is_some() && matches!(acs, 1 | 3) && TypeId::of::<Q>() == TypeId::of::<f64>();
    let scaled_map = move |x: Q| alpha * map(x);
    let mut wrote_output = false;
    for pc in (0..left.ncols()).step_by(kc_cap) {
        let kc = kc_cap.min(left.ncols() - pc);
        let block_accum = if accum == Accum::Add || pc != 0 {
            Accum::Add
        } else {
            Accum::Replace
        };
        let acc_flag = usize::from(block_accum == Accum::Add);
        for ic in (0..left.nrows()).step_by(mb_cap * 16) {
            let mc = (mb_cap * 16).min(left.nrows() - ic);
            let descriptor = SourceA {
                // SAFETY: ic/pc select a logical source cell; only matching
                // scalar representations use this pointer for scalar loads.
                source: unsafe { left.as_ptr().add(ic * ars + pc * acs).cast::<f64>() },
                row_bytes: a_row_bytes.unwrap_or(0),
                packed: scratch.as_mut_ptr().cast(),
                rows: mc,
                column_stride: acs,
                alpha,
            };
            let (a_pointer, flags) = if source_a {
                ((&descriptor as *const SourceA<f64>).cast(), 8)
            } else {
                for i in (0..mc).step_by(16) {
                    let start = i / 16 * kc;
                    pack_panel(
                        left,
                        ic + i,
                        pc,
                        16.min(mc - i),
                        kc,
                        &mut scratch[start..start + kc],
                        scaled_map,
                        Some(alpha),
                    );
                }
                (scratch.as_ptr().cast(), 0)
            };
            // SAFETY: matching primitive B/C precision and logical contiguous rows.
            // A is initialized 16-lane packing, or a descriptor whose private
            // scratch is large enough for full panels plus its compact tail.
            let ok = unsafe {
                sme::f64_wide_kernel(
                    a_pointer,
                    right.as_ptr().add(pc * brs).cast(),
                    output.as_mut_ptr().add(ic * crs).cast(),
                    kc,
                    right.ncols(),
                    c_row_bytes,
                    mc,
                    flags | b_flags | acc_flag,
                )
            };
            if ok == 0 {
                if !wrote_output {
                    return false;
                }
                super::fallback_subblock(
                    left,
                    right,
                    output.reborrow(),
                    map,
                    |x: T| x.to_f64(),
                    ic,
                    0,
                    pc,
                    mc,
                    right.ncols(),
                    kc,
                    block_accum,
                    alpha,
                );
            } else {
                wrote_output = true;
            }
        }
    }
    true
}
