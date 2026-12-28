//! Portable Rust fallback supporting `f32`, `f64`, `Complex<f32>`, `Complex<f64>`,
//! mixed `f32`/`f64` inputs, `Accum::{Replace, Add}`, general `alpha`, and signed strides.
//!
//! On `aarch64` (macOS and Linux), executes register-blocked per-core NEON `fmla` microkernels
//! (`8x4` `f64`, `8x8` `f32`, `4x4` `Complex<f64>`, `8x4` `Complex<f32>`) with NEON panel packing.
//! On `x86_64`, executes runtime-detected `AVX-512F` 24-ZMM (`12x16` `f64`, `12x32` `f32`,
//! `12x8` `c64`, `12x16` `c32`) and `AVX2 + FMA` (`6x8` `f64`, `8x8` `f32`, `4x4` `c64`,
//! `4x8` `c32`) microkernels with SIMD panel packing and L1d/L2 cache blocking.
//! All panel buffers are carved from caller-supplied `&mut MemStack`.

use crate::Accum;
use gemmstone_core::{KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, StackReq};

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;
mod blocked;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_kernels;
mod pack;
pub(crate) mod scatter;

#[cfg(test)]
mod tests;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) const BLOCK_MR: usize = 8;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(super) const BLOCK_MR: usize = 4;

pub(super) const BLOCK_NR: usize = 4;
const BLOCK_KC: usize = 128;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const BLOCK_NC: usize = 128;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
const BLOCK_NC: usize = 64;

/// Zero-cost descriptor bundling element mappers, conjugation flags, scaling, and backend policy
/// for portable GEMM dispatch.
#[derive(Clone, Copy)]
pub(crate) struct MultiplyOps<FA, FB, S> {
    pub map_a: FA,
    pub map_b: FB,
    pub conj_left: bool,
    pub conj_right: bool,
    pub accum: Accum,
    pub alpha: S,
    pub force_scalar: bool,
}

impl<FA: Copy, FB: Copy, S: Copy> MultiplyOps<FA, FB, S> {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
    #[inline(always)]
    fn transposed(self) -> MultiplyOps<FB, FA, S> {
        MultiplyOps {
            map_a: self.map_b,
            map_b: self.map_a,
            conj_left: self.conj_right,
            conj_right: self.conj_left,
            accum: self.accum,
            alpha: self.alpha,
            force_scalar: self.force_scalar,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(super) fn with_force_scalar(mut self, force_scalar: bool) -> Self {
        self.force_scalar = force_scalar;
        self
    }
}

#[inline]
pub(crate) fn scratch_req<S: KernelScalar>(rows: usize, depth: usize, cols: usize) -> StackReq {
    if rows < 4 || cols < 4 || depth < 4 || (rows <= 8 && cols <= 8 && depth <= 4) {
        return StackReq::EMPTY;
    }

    let base = panel_req::<S>(BLOCK_KC, BLOCK_NC);

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if crate::x86::has_avx512f()
        && let Some((mr, nr, block)) = avx512::blocking::<S>()
    {
        let for_orient = |m: usize, k: usize, n: usize| {
            let mc_cap = block.mc.min(m.next_multiple_of(mr)).max(mr);
            let kc_cap = block.kc.min(k).max(1);
            let nc_cap = block.nc.min(n.next_multiple_of(nr)).max(nr);
            avx512::blis_panel_req::<S>(mc_cap, kc_cap, nc_cap)
        };

        return base
            .or(for_orient(rows, depth, cols))
            .or(for_orient(cols, depth, rows));
    }

    base
}

fn panel_req<S: KernelScalar>(kc: usize, nc: usize) -> StackReq {
    let pa = if cfg!(target_arch = "x86_64") {
        StackReq::new_aligned::<[S; 12]>(kc, LANE_ALIGN)
    } else {
        StackReq::new_aligned::<[S; BLOCK_MR]>(kc, LANE_ALIGN)
    };
    let pb = StackReq::new_aligned::<S>(kc * nc, LANE_ALIGN);

    pa.and(pb)
}

/// Compute the starting scalar offset inside the packed `B` panel (`pb_buf`) for micro-panel column
/// offset `j` (a multiple of `NR`) and depth block `kc`.
#[inline(always)]
pub(crate) const fn pb_panel_offset(j: usize, kc: usize) -> usize {
    j * kc
}

#[inline(always)]
pub(crate) fn multiply<A: Copy + 'static, B: Copy + 'static, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    stack: &mut MemStack,
) {
    if output.is_empty() {
        return;
    }

    if left.ncols() == 0 {
        if ops.accum == Accum::Replace {
            let mut output = output;
            output.fill(S::ZERO);
        }

        return;
    }

    // Transpose column-major outputs (`rs == 1, cs != 1`) so hot SIMD epilogues (`AVX-512F` on
    // `x86_64`, `NEON` on `aarch64`) write contiguous unit-column-stride rows.
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
    if !ops.force_scalar && output.strides().0 == 1 && output.strides().1 != 1 {
        multiply_oriented(
            right.transpose(),
            left.transpose(),
            output.into_transpose(),
            ops.transposed(),
            stack,
        );
        return;
    }

    multiply_oriented(left, right, output, ops, stack);
}

#[inline(always)]
fn multiply_oriented<A: Copy + 'static, B: Copy + 'static, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
    stack: &mut MemStack,
) {
    let use_blocked = !(left.nrows() < 4
        || right.ncols() < 4
        || left.ncols() < 4
        || (left.nrows() <= 8 && right.ncols() <= 8 && left.ncols() <= 4));

    if use_blocked {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if !ops.force_scalar && crate::x86::has_avx512f() {
            if avx512::dispatch_blis(left, right, output, ops, stack) {
                return;
            }

            // Unreachable unless caller passed a tiny stack that cannot even hold a single
            // minimal micro-panel; fall through to `basic` below.
            return;
        }

        let req = panel_req::<S>(BLOCK_KC, BLOCK_NC);

        if stack.can_hold(req) {
            blocked::dispatch_blocked::<_, _, _, BLOCK_KC, BLOCK_NC>(
                left, right, output, ops, stack,
            );
            return;
        }

        // The typed convenience API supplies 64 KiB. Smaller panels keep
        // strided products on the packed path even with that budget.
        if stack.can_hold(panel_req::<S>(64, 64)) {
            blocked::dispatch_blocked::<_, _, _, 64, 64>(left, right, output, ops, stack);
            return;
        }
    }

    basic(left, right, output, ops);
}

#[inline(always)]
pub(super) fn basic<A: Copy, B: Copy, S: KernelScalar>(
    left: MatrixView<'_, A>,
    right: MatrixView<'_, B>,
    mut output: MatrixViewMut<'_, S>,
    ops: MultiplyOps<impl Fn(A) -> S + Copy, impl Fn(B) -> S + Copy, S>,
) {
    let a = ops.map_a;
    let b = ops.map_b;
    let accum = ops.accum;
    let alpha = ops.alpha;
    let unit_alpha = alpha == S::ONE;

    if (left.nrows() > 8 || right.ncols() > 8 || left.ncols() > 8)
        && left.ncols() != 0
        && let (Some(av), Some(bv), Some(cv)) = (
            left.as_row_major_slice(),
            right.as_row_major_slice(),
            output.as_row_major_slice_mut(),
        )
    {
        for (av, cv) in av
            .chunks_exact(left.ncols())
            .zip(cv.chunks_exact_mut(right.ncols()))
        {
            if accum == Accum::Replace {
                cv.fill(S::ZERO);
            }

            for (&av, bv) in av.iter().zip(bv.chunks_exact(right.ncols())) {
                let av = if unit_alpha {
                    a(av)
                } else {
                    KernelScalar::mul_fast(alpha, a(av))
                };

                for (cv, &bv) in cv.iter_mut().zip(bv) {
                    *cv = gemmstone_core::Arithmetic::mul_add(av, b(bv), *cv);
                }
            }
        }
    } else if left.strides().0 == 1 && output.strides().0 == 1 && left.nrows() >= 4 {
        let m = left.nrows();
        let k = left.ncols();
        let n = right.ncols();
        let a_ptr = left.as_ptr();
        let a_cs = left.strides().1;
        let c_ptr = output.as_mut_ptr();
        let c_cs = output.strides().1;

        for j in 0..n {
            // SAFETY: `output` has unit row stride and `j < n` grants exclusive access to column `j`.
            let c_col =
                unsafe { core::slice::from_raw_parts_mut(c_ptr.offset((j as isize) * c_cs), m) };

            if accum == Accum::Replace {
                c_col.fill(S::ZERO);
            }

            for p in 0..k {
                let bpj = b(right[(p, j)]);
                let scale = if unit_alpha {
                    bpj
                } else {
                    KernelScalar::mul_fast(alpha, bpj)
                };

                if scale == S::ZERO {
                    continue;
                }

                // SAFETY: `left` has unit row stride and `p < k`.
                let a_col =
                    unsafe { core::slice::from_raw_parts(a_ptr.offset((p as isize) * a_cs), m) };

                for i in 0..m {
                    c_col[i] = gemmstone_core::Arithmetic::mul_add(a(a_col[i]), scale, c_col[i]);
                }
            }
        }
    } else {
        for r in 0..left.nrows() {
            for j in 0..right.ncols() {
                let mut sum = S::ZERO;

                for p in 0..left.ncols() {
                    sum =
                        gemmstone_core::Arithmetic::mul_add(a(left[(r, p)]), b(right[(p, j)]), sum);
                }

                if !unit_alpha {
                    sum = KernelScalar::mul_fast(alpha, sum);
                }

                if accum == Accum::Add {
                    output[(r, j)] += sum;
                } else {
                    output[(r, j)] = sum;
                }
            }
        }
    }
}
