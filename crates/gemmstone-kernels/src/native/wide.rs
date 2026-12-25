//! Short/irregular f64 products with a 16-by-32 SME2 tile.
//! All packing storage is carved from caller-supplied `&mut MemStack`.
use super::{SourceA, pack_panel, sme};
use crate::Accum;
use core::any::TypeId;
use gemmstone_core::{KernelReal, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq};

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

pub(super) fn scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
    if !(depth <= 128 || (depth <= 256 && cols <= 32 && rows > 32)) || !sme::sme2_available() {
        return StackReq::EMPTY;
    }
    let (kc, mb) = config_for(rows, depth, cols);
    StackReq::new_aligned::<[f64; 16]>(mb * kc, LANE_ALIGN)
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
        || !(k <= 128 || (k <= 256 && right.ncols() <= 32 && left.nrows() > 32))
        || !sme::sme2_available()
    {
        return false;
    }
    let brs = right.strides().0 as usize;
    let Some(b_flags) = brs.checked_mul(8 * 64).map(|v| v | 4) else {
        return false;
    };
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
