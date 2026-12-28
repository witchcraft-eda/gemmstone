//! Complex GEMM: NEON-accelerated on-the-fly `(re, im)` de-interleaving 4M planar dispatch
//! into real SME2/NEON microkernels, with portable signed-stride fallback.
use super::{Product, complex_pack, serial::execute_real};
use crate::{
    Accum, Conj, GemmBackendPolicy,
    native::NativeScalar,
    portable::{self, MultiplyOps},
};
use gemmstone_core::{
    Complex, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq,
};

const TILE_M: usize = 128;
const TILE_K: usize = 128;
const TILE_N: usize = 128;

#[derive(Clone, Copy)]
struct PlanarTile {
    mc: usize,
    kc: usize,
    nc: usize,
}

pub(super) fn scratch_req<R: NativeScalar>(rows: usize, depth: usize, cols: usize) -> StackReq
where
    Complex<R>: KernelScalar,
{
    let port = portable::scratch_req::<Complex<R>>(rows, depth, cols);
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        return port;
    }
    if rows < 16 || depth < 16 || cols < 16 {
        return port;
    }

    let mc = TILE_M.min(rows);
    let kc = TILE_K.min(depth);
    let nc = TILE_N.min(cols);
    let planar = planar_req::<R>(mc, kc, nc);
    port.or(planar)
}

fn planar_req<R: NativeScalar>(mc: usize, kc: usize, nc: usize) -> StackReq {
    let a_req = StackReq::new_aligned::<R>(mc * kc, LANE_ALIGN);
    let b_req = StackReq::new_aligned::<R>(kc * nc, LANE_ALIGN);
    let c_req = StackReq::new_aligned::<R>(mc * nc, LANE_ALIGN);
    let real_gemm = R::scratch_req(mc, kc, nc);
    a_req
        .and(a_req)
        .and(b_req)
        .and(b_req)
        .and(c_req)
        .and(c_req)
        .and(real_gemm)
}

pub(super) fn multiply<R: NativeScalar>(
    left: MatrixView<'_, Complex<R>>,
    right: MatrixView<'_, Complex<R>>,
    output: MatrixViewMut<'_, Complex<R>>,
    product: Product<Complex<R>>,
    backend: GemmBackendPolicy,
    stack: &mut MemStack,
) where
    Complex<R>: KernelScalar,
{
    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();
    let conj_left = product.conj_left == Conj::Yes;
    let conj_right = product.conj_right == Conj::Yes;

    let portable_ops = MultiplyOps {
        map_a: move |x: Complex<R>| if conj_left { x.conj() } else { x },
        map_b: move |x: Complex<R>| if conj_right { x.conj() } else { x },
        conj_left,
        conj_right,
        accum: product.accum,
        alpha: product.alpha,
        force_scalar: backend == GemmBackendPolicy::ForceScalar,
    };

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f() {
        portable::multiply(left, right, output, portable_ops, stack);
        return;
    }

    if backend != GemmBackendPolicy::ForceScalar && m >= 16 && k >= 16 && n >= 16 {
        let tile = PlanarTile {
            mc: TILE_M.min(m),
            kc: TILE_K.min(k),
            nc: TILE_N.min(n),
        };

        if stack.can_hold(planar_req::<R>(tile.mc, tile.kc, tile.nc)) {
            multiply_4m(left, right, output, product, tile, backend, stack);
            return;
        }

        // Try smaller 64×64×64 tile if caller supplied a tighter MemStack.
        let small = PlanarTile {
            mc: 64.min(m),
            kc: 64.min(k),
            nc: 64.min(n),
        };

        if stack.can_hold(planar_req::<R>(small.mc, small.kc, small.nc)) {
            multiply_4m(left, right, output, product, small, backend, stack);
            return;
        }
    }

    portable::multiply(left, right, output, portable_ops, stack);
}

fn multiply_4m<R: NativeScalar>(
    left: MatrixView<'_, Complex<R>>,
    right: MatrixView<'_, Complex<R>>,
    mut output: MatrixViewMut<'_, Complex<R>>,
    product: Product<Complex<R>>,
    tile: PlanarTile,
    backend: GemmBackendPolicy,
    stack: &mut MemStack,
) where
    Complex<R>: KernelScalar,
{
    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();
    let conj_left = product.conj_left == Conj::Yes;
    let conj_right = product.conj_right == Conj::Yes;
    let accum = product.accum;
    let alpha = product.alpha;
    let PlanarTile {
        mc: mc_max,
        kc: kc_max,
        nc: nc_max,
    } = tile;

    let (ar_uninit, stack) = stack.make_aligned_uninit::<R>(mc_max * kc_max, LANE_ALIGN);
    let (ai_uninit, stack) = stack.make_aligned_uninit::<R>(mc_max * kc_max, LANE_ALIGN);
    let (br_uninit, stack) = stack.make_aligned_uninit::<R>(kc_max * nc_max, LANE_ALIGN);
    let (bi_uninit, stack) = stack.make_aligned_uninit::<R>(kc_max * nc_max, LANE_ALIGN);
    let (mut cr, stack) = stack.make_aligned_with::<R>(mc_max * nc_max, LANE_ALIGN, |_| R::ZERO);
    let (mut ci, stack) = stack.make_aligned_with::<R>(mc_max * nc_max, LANE_ALIGN, |_| R::ZERO);

    let single_k_tile = k <= kc_max;
    for ic in (0..m).step_by(mc_max) {
        let mc = mc_max.min(m - ic);
        if single_k_tile {
            let a_len = mc * k;
            let (ar, ai) = complex_pack::deinterleave(
                left,
                ic,
                0,
                mc,
                k,
                conj_left,
                &mut ar_uninit[..a_len],
                &mut ai_uninit[..a_len],
            );
            let ar_v = MatrixView::from_row_major(ar, mc, k).expect("tile A re");
            let ai_v = MatrixView::from_row_major(ai, mc, k).expect("tile A im");

            for jc in (0..n).step_by(nc_max) {
                let nc = nc_max.min(n - jc);
                let cr_len = mc * nc;
                let b_len = k * nc;
                let (br, bi) = complex_pack::deinterleave(
                    right,
                    0,
                    jc,
                    k,
                    nc,
                    conj_right,
                    &mut br_uninit[..b_len],
                    &mut bi_uninit[..b_len],
                );
                let br_v = MatrixView::from_row_major(br, k, nc).expect("tile B re");
                let bi_v = MatrixView::from_row_major(bi, k, nc).expect("tile B im");

                // cr = ar * br - ai * bi
                {
                    let cr_v = MatrixViewMut::from_row_major(&mut cr[..cr_len], mc, nc)
                        .expect("tile C re");
                    execute_real(ar_v, br_v, cr_v, Accum::Replace, R::ONE, backend, stack);
                }
                {
                    let cr_v = MatrixViewMut::from_row_major(&mut cr[..cr_len], mc, nc)
                        .expect("tile C re");
                    execute_real(ai_v, bi_v, cr_v, Accum::Add, -R::ONE, backend, stack);
                }
                // ci = ar * bi + ai * br
                {
                    let ci_v = MatrixViewMut::from_row_major(&mut ci[..cr_len], mc, nc)
                        .expect("tile C im");
                    execute_real(ar_v, bi_v, ci_v, Accum::Replace, R::ONE, backend, stack);
                }
                {
                    let ci_v = MatrixViewMut::from_row_major(&mut ci[..cr_len], mc, nc)
                        .expect("tile C im");
                    execute_real(ai_v, br_v, ci_v, Accum::Add, R::ONE, backend, stack);
                }

                complex_pack::reinterleave(
                    &cr[..cr_len],
                    &ci[..cr_len],
                    output.reborrow(),
                    ic,
                    jc,
                    mc,
                    nc,
                    accum,
                    alpha,
                );
            }
            continue;
        }

        for jc in (0..n).step_by(nc_max) {
            let nc = nc_max.min(n - jc);
            let cr_len = mc * nc;

            for pc in (0..k).step_by(kc_max) {
                let kc = kc_max.min(k - pc);
                let a_len = mc * kc;
                let b_len = kc * nc;

                let (ar, ai) = complex_pack::deinterleave(
                    left,
                    ic,
                    pc,
                    mc,
                    kc,
                    conj_left,
                    &mut ar_uninit[..a_len],
                    &mut ai_uninit[..a_len],
                );
                let (br, bi) = complex_pack::deinterleave(
                    right,
                    pc,
                    jc,
                    kc,
                    nc,
                    conj_right,
                    &mut br_uninit[..b_len],
                    &mut bi_uninit[..b_len],
                );

                let ar_v = MatrixView::from_row_major(ar, mc, kc).expect("tile A re");
                let ai_v = MatrixView::from_row_major(ai, mc, kc).expect("tile A im");
                let br_v = MatrixView::from_row_major(br, kc, nc).expect("tile B re");
                let bi_v = MatrixView::from_row_major(bi, kc, nc).expect("tile B im");

                let first_acc = if pc == 0 { Accum::Replace } else { Accum::Add };

                // cr = (+ or =) ar * br - ai * bi
                {
                    let cr_v = MatrixViewMut::from_row_major(&mut cr[..cr_len], mc, nc)
                        .expect("tile C re");
                    execute_real(ar_v, br_v, cr_v, first_acc, R::ONE, backend, stack);
                }
                {
                    let cr_v = MatrixViewMut::from_row_major(&mut cr[..cr_len], mc, nc)
                        .expect("tile C re");
                    execute_real(ai_v, bi_v, cr_v, Accum::Add, -R::ONE, backend, stack);
                }

                // ci = (+ or =) ar * bi + ai * br
                {
                    let ci_v = MatrixViewMut::from_row_major(&mut ci[..cr_len], mc, nc)
                        .expect("tile C im");
                    execute_real(ar_v, bi_v, ci_v, first_acc, R::ONE, backend, stack);
                }
                {
                    let ci_v = MatrixViewMut::from_row_major(&mut ci[..cr_len], mc, nc)
                        .expect("tile C im");
                    execute_real(ai_v, br_v, ci_v, Accum::Add, R::ONE, backend, stack);
                }
            }

            complex_pack::reinterleave(
                &cr[..cr_len],
                &ci[..cr_len],
                output.reborrow(),
                ic,
                jc,
                mc,
                nc,
                accum,
                alpha,
            );
        }
    }
}
