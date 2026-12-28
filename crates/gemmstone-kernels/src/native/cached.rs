//! Reuse a full-depth packed B strip across every row block. Each C cell is
//! stored directly once, without private C tiles or sparse partial-sum traffic.
//! All packing storage is carved from caller-supplied `&mut MemStack`.
use super::{ScalarProduct, SourceA, Subblock, sme};
use crate::Accum;
use core::any::TypeId;
use gemmstone_core::{KernelReal, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq};

fn capacity_for(depth: usize, cols: usize) -> usize {
    if depth <= 256 && cols <= 128 {
        (32 + 128) * 256
    } else if depth <= 256 && cols <= 256 {
        (32 + 256) * 256
    } else {
        1024 * 1024 / 8
    }
}

pub(super) fn scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
    if rows < 256 || cols < 128 || !(256..=1024).contains(&depth) || !sme::sme2_available() {
        return StackReq::EMPTY;
    }
    StackReq::new_aligned::<f64>(capacity_for(depth, cols), LANE_ALIGN)
}

pub(super) fn multiply<Q: KernelReal, T: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    output: MatrixViewMut<'_, f64>,
    accum: Accum,
    alpha: f64,
    stack: &mut MemStack,
) -> bool {
    // Direct stride-3 C store (flag bit 5) requires Replace semantics and alpha == 1.
    if accum != Accum::Replace
        || alpha != 1.0
        || !left.layout().is_non_negative_strides()
        || !right.layout().is_non_negative_strides()
        || !output.layout().is_non_negative_strides()
        || left.nrows() < 256
        || right.ncols() < 128
        || !(256..=1024).contains(&left.ncols())
        || output.strides().1 != 3
        || !matches!(left.strides().1, 1 | 3)
        || !matches!(right.strides().1, 1 | 3)
        || TypeId::of::<Q>() != TypeId::of::<f64>()
        || TypeId::of::<T>() != TypeId::of::<f64>()
        || !sme::sme2_available()
    {
        return false;
    }
    let cap = capacity_for(left.ncols(), right.ncols());
    let req = StackReq::new_aligned::<f64>(cap, LANE_ALIGN);
    if !stack.can_hold(req) {
        return false;
    }
    run(left, right, output, cap, stack)
}

#[inline(never)]
fn run<Q: KernelReal, T: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, f64>,
    cap: usize,
    stack: &mut MemStack,
) -> bool {
    let k = left.ncols();
    let a_count = 32 * k;
    let nc_max = ((cap - a_count) / k / 16) * 16;
    debug_assert!(nc_max >= 16);

    let (storage, _) = stack.make_aligned_uninit::<f64>(cap, LANE_ALIGN);
    let a_pointer = storage.as_mut_ptr().cast::<f64>();
    debug_assert_eq!(a_pointer as usize % LANE_ALIGN, 0);
    // SAFETY: a_count < cap and a_count is a multiple of 32 f64s (256 bytes, so
    // b_pointer is also 128-byte aligned). Two disjoint raw ranges reserve A and B.
    let b_pointer = unsafe { a_pointer.add(a_count) };

    let ars = left.strides().0 as usize;
    let acs = left.strides().1 as usize;
    let brs = right.strides().0 as usize;
    let bcs = right.strides().1 as usize;
    let crs = output.strides().0 as usize;
    let ccs = output.strides().1 as usize;
    let (Some(a_row_bytes), Some(b_row_bytes), Some(c_row_bytes)) =
        (ars.checked_mul(8), brs.checked_mul(8), crs.checked_mul(8))
    else {
        return false;
    };

    let mut wrote_output = false;
    for jc in (0..right.ncols()).step_by(nc_max) {
        let nc = nc_max.min(right.ncols() - jc);
        debug_assert!(k * nc.div_ceil(16) * 16 <= cap - a_count);
        // SAFETY: selected k*nc logical B rectangle is readable, and complete
        // panel prefix fits cap - a_count.
        let ok = unsafe {
            sme::pack_b_f64(
                right.as_ptr().add(jc * bcs).cast(),
                b_pointer,
                k,
                nc,
                b_row_bytes,
                bcs,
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
                Subblock {
                    ic: 0,
                    jc,
                    pc: 0,
                    mc: left.nrows(),
                    nc,
                    kc: k,
                },
                ScalarProduct {
                    map_a: |x: Q| x.to_f64(),
                    map_b: |x: T| x.to_f64(),
                    accum: Accum::Replace,
                    alpha: 1.0,
                },
            );
            continue;
        }
        for ic in (0..left.nrows()).step_by(32) {
            let mc = 32.min(left.nrows() - ic);
            let descriptor = SourceA {
                // SAFETY: ic selects a logical source cell; scalar identity checked above.
                source: unsafe { left.as_ptr().add(ic * ars).cast::<f64>() },
                row_bytes: a_row_bytes,
                packed: a_pointer,
                rows: mc,
                column_stride: acs,
                alpha: 1.0,
            };
            // SAFETY: bounded A packing, initialized complete B panels, and
            // writable logical stride-3 C cells. SME2 guards grouped loads.
            let ok = unsafe {
                sme::f64_kernel(
                    (&descriptor as *const SourceA<f64>).cast(),
                    b_pointer,
                    output.as_mut_ptr().add(ic * crs + jc * ccs).cast(),
                    k,
                    nc,
                    c_row_bytes,
                    mc,
                    8 | 32 | 64,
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
                    Subblock {
                        ic,
                        jc,
                        pc: 0,
                        mc,
                        nc,
                        kc: k,
                    },
                    ScalarProduct {
                        map_a: |x: Q| x.to_f64(),
                        map_b: |x: T| x.to_f64(),
                        accum: Accum::Replace,
                        alpha: 1.0,
                    },
                );
            } else {
                wrote_output = true;
            }
        }
    }
    true
}
