//! Primitive scalar packing, cache-blocked traversal, and Apple SME2/NEON dispatch.
//! All packing and tile scratch is carved from caller-supplied `&mut MemStack`.
#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) mod neon;
#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
mod sme2;

#[cfg(all(
    target_arch = "aarch64",
    not(miri),
    any(test, all(target_os = "macos", feature = "std"))
))]
use neon::{PanelWindow, pack_native_rows, pack_panel};
#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
use sme2::{self as sme, SourceA, SourceB};

use crate::Accum;
#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
use gemmstone_core::LANE_ALIGN;
use gemmstone_core::{KernelReal, MatrixView, MatrixViewMut, MemStack, StackReq};

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
mod wide;

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
mod cached;

#[cfg(any(
    test,
    all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )
))]
mod traversal;

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
pub(crate) fn sme2_available() -> bool {
    sme::sme2_available()
}

pub(crate) fn fp16_fmopa_available() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    {
        sme::fp16_fmopa_available()
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )))]
    {
        false
    }
}

pub(crate) fn bf16_fmopa_available() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    {
        sme::bf16_fmopa_available()
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )))]
    {
        false
    }
}

pub(crate) fn lowprec_gemm_sme2(
    is_bf16: bool,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    {
        sme::lowprec_gemm_sme2(is_bf16, a_bits, b_bits, c, accum, alpha)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )))]
    {
        let _ = (is_bf16, a_bits, b_bits, c, accum, alpha);
        false
    }
}

pub(crate) fn i8_smopa_available() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    {
        sme::i8_smopa_available()
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )))]
    {
        false
    }
}

pub(crate) fn i8_gemm_sme2(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    c: MatrixViewMut<'_, i32>,
    accum: Accum,
) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    {
        sme::i8_gemm_sme2(a, b, c, accum)
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )))]
    {
        let _ = (a, b, c, accum);
        false
    }
}

/// Element mappers, accumulation mode, and scalar multiplier for native real GEMM dispatch.
#[derive(Clone, Copy)]
pub(crate) struct ScalarProduct<FA, FB, S> {
    pub map_a: FA,
    pub map_b: FB,
    pub accum: Accum,
    pub alpha: S,
}

impl<FA: Copy, FB: Copy, S: Copy> ScalarProduct<FA, FB, S> {
    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    #[inline(always)]
    fn transposed(self) -> ScalarProduct<FB, FA, S> {
        ScalarProduct {
            map_a: self.map_b,
            map_b: self.map_a,
            accum: self.accum,
            alpha: self.alpha,
        }
    }
}

/// Output/depth block coordinates for scalar fallback routines.
#[cfg(any(
    test,
    all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )
))]
#[derive(Clone, Copy)]
pub(super) struct Subblock {
    pub ic: usize,
    pub jc: usize,
    pub pc: usize,
    pub mc: usize,
    pub nc: usize,
    pub kc: usize,
}

#[cfg(all(
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
#[derive(Clone, Copy)]
struct BlockCaps {
    kc: usize,
    nb: usize,
    mb: usize,
}

#[cfg(any(
    test,
    all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )
))]
pub(super) fn fallback_subblock<Q: KernelReal, T: KernelReal, S: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    mut output: MatrixViewMut<'_, S>,
    block: Subblock,
    product: ScalarProduct<impl Fn(Q) -> S + Copy, impl Fn(T) -> S + Copy, S>,
) {
    let Subblock {
        ic,
        jc,
        pc,
        mc,
        nc,
        kc,
    } = block;
    let a = product.map_a;
    let b = product.map_b;

    for i in 0..mc {
        for j in 0..nc {
            let mut sum = S::ZERO;

            for p in 0..kc {
                sum = a(left[(ic + i, pc + p)]).mul_add(b(right[(pc + p, jc + j)]), sum);
            }

            let prod = product.alpha * sum;

            match product.accum {
                Accum::Replace => output[(ic + i, jc + j)] = prod,
                Accum::Add => output[(ic + i, jc + j)] += prod,
            }
        }
    }
}

#[cfg(any(
    test,
    all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    )
))]
fn fallback_tiles<const MR: usize, const NR: usize, Q: KernelReal, T: KernelReal, S: KernelReal>(
    left: MatrixView<'_, Q>,
    right: MatrixView<'_, T>,
    tiles: &mut [core::mem::MaybeUninit<[[S; NR]; MR]>],
    block: Subblock,
    product: ScalarProduct<impl Fn(Q) -> S + Copy, impl Fn(T) -> S + Copy, S>,
) {
    let Subblock {
        ic,
        jc,
        pc,
        mc,
        nc,
        kc,
    } = block;
    let a = product.map_a;
    let b = product.map_b;
    let retain = product.accum == Accum::Add;
    let count = nc.div_ceil(NR);
    let row_panels = mc.div_ceil(MR);

    for rp in 0..row_panels {
        let i0 = rp * MR;
        let mr = MR.min(mc - i0);

        for cp in 0..count {
            let j0 = cp * NR;
            let nr = NR.min(nc - j0);
            let panel = rp * count + cp;
            // SAFETY: when `retain == true`, earlier depth blocks initialized `tiles[panel]`;
            // when `retain == false`, `write` initializes the full tile before reading.
            let tile = if retain {
                unsafe { tiles[panel].assume_init_mut() }
            } else {
                tiles[panel].write([[S::ZERO; NR]; MR])
            };

            for i in 0..mr {
                for j in 0..nr {
                    let mut sum = S::ZERO;

                    for p in 0..kc {
                        sum = a(left[(ic + i0 + i, pc + p)])
                            .mul_add(b(right[(pc + p, jc + j0 + j)]), sum);
                    }

                    let prod = product.alpha * sum;

                    if retain {
                        tile[i][j] += prod;
                    } else {
                        tile[i][j] = prod;
                    }
                }
            }
        }
    }
}

/// Connects each supported primitive representation (`f32`, `f64`) to its packers and microkernels.
pub(crate) trait NativeScalar: KernelReal {
    #[cfg(all(
        target_arch = "aarch64",
        not(miri),
        any(test, all(target_os = "macos", feature = "std"))
    ))]
    /// # Safety
    /// See the checked caller in `neon::pack_panel` and the panel contract in `pack_neon`.
    unsafe fn pack<const MR: usize>(
        source: *const Self,
        rs: usize,
        cs: usize,
        rows: usize,
        inner: usize,
        out: *mut Self,
    );

    #[cfg(all(
        target_arch = "aarch64",
        not(miri),
        any(test, all(target_os = "macos", feature = "std"))
    ))]
    /// # Safety
    /// `ptr` must point to `len` initialized writable elements where `len` is a multiple of 4.
    unsafe fn scale_packed(ptr: *mut Self, len: usize, alpha: Self);

    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    #[inline]
    fn wide_scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
        let _ = (rows, depth, cols);
        StackReq::EMPTY
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_os = "macos",
        feature = "std",
        not(miri)
    ))]
    #[inline]
    fn wide_product<Q: KernelReal, T: KernelReal>(
        left: MatrixView<'_, Q>,
        right: MatrixView<'_, T>,
        output: MatrixViewMut<'_, Self>,
        map: impl Fn(Q) -> Self + Copy,
        accum: Accum,
        alpha: Self,
        stack: &mut MemStack,
    ) -> bool {
        let _ = (left, right, output, map, accum, alpha, stack);
        false
    }

    fn scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq;

    fn compute<Q: KernelReal, T: KernelReal>(
        left: MatrixView<'_, Q>,
        right: MatrixView<'_, T>,
        output: MatrixViewMut<'_, Self>,
        product: ScalarProduct<impl Fn(Q) -> Self + Copy, impl Fn(T) -> Self + Copy, Self>,
        stack: &mut MemStack,
    ) -> bool;
}

macro_rules! scalar {
    ($ty:ty, $mr:literal, $nr:literal, $kernel:ident, $packer:ident, $scaler:ident, $scatter:ident, $double:literal; $($extra:item)*) => {
        impl NativeScalar for $ty {
            $($extra)*
            #[cfg(all(
                target_arch = "aarch64",
                not(miri),
                any(test, all(target_os = "macos", feature = "std"))
            ))]
            #[inline]
            unsafe fn pack<const MR: usize>(
                source: *const Self,
                rs: usize,
                cs: usize,
                rows: usize,
                inner: usize,
                out: *mut Self,
            ) {
                // SAFETY: the caller supplies the checked panel contract.
                unsafe {
                    neon::$packer::<MR>(source, rs, cs, rows, inner, out);
                }
            }

            #[cfg(all(
                target_arch = "aarch64",
                not(miri),
                any(test, all(target_os = "macos", feature = "std"))
            ))]
            #[inline]
            unsafe fn scale_packed(ptr: *mut Self, len: usize, alpha: Self) {
                // SAFETY: caller guarantees `len` initialized writable elements in multiples of 4.
                unsafe {
                    neon::$scaler(ptr, len, alpha);
                }
            }

            fn scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
                let port = crate::portable::scratch_req::<$ty>(rows, depth, cols);
                #[cfg(not(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri))))]
                {
                    port
                }
                #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri)))]
                {
                    fn for_orient(m: usize, k: usize, n: usize) -> StackReq {
                        let wide_req = <$ty as NativeScalar>::wide_scratch_req(m, k, n);
                        let direct_req = {
                            let blocks = traversal::DirectBlocks::preferred(m, k, n, n, $double);
                            StackReq::new_aligned::<[$ty; 32]>(blocks.panels(), LANE_ALIGN)
                        };
                        let (kc, nb, mb) = if k <= 32 && n <= 32 {
                            (32, 32 / $nr, 1)
                        } else if k <= 32 && n <= 64 {
                            (32, 64 / $nr, 1)
                        } else if k <= 32 && n <= 128 {
                            if $double && m > 128 {
                                (32, 128 / $nr, 4)
                            } else {
                                (32, 128 / $nr, 1)
                            }
                        } else if k <= 32 {
                            if $double && m > 128 {
                                (32, 256 / $nr, 8)
                            } else {
                                (32, 256 / $nr, 1)
                            }
                        } else if k <= 64 && n <= 64 {
                            (64, 64 / $nr, 2)
                        } else if k <= 128 && n <= 128 {
                            (128, 128 / $nr, 4)
                        } else {
                            (128, 256 / $nr, 8)
                        };
                        let run_req = StackReq::new_aligned::<[$ty; $mr]>(kc * mb, LANE_ALIGN)
                            .and(StackReq::new_aligned::<[$ty; $nr]>(kc * nb, LANE_ALIGN))
                            .and(StackReq::new_aligned::<[[$ty; $nr]; $mr]>(
                                mb * nb,
                                LANE_ALIGN,
                            ));
                        wide_req.or(direct_req).or(run_req)
                    }

                    if rows < $mr / 2 || cols < $nr / 2 || depth < 16 || !sme::available($double) {
                        return port;
                    }

                    port.or(for_orient(rows, depth, cols))
                        .or(for_orient(cols, depth, rows))
                }
            }

            #[inline(always)]
            fn compute<Q: KernelReal, T: KernelReal>(
                left: MatrixView<'_, Q>,
                right: MatrixView<'_, T>,
                output: MatrixViewMut<'_, $ty>,
                product: ScalarProduct<impl Fn(Q) -> Self + Copy, impl Fn(T) -> Self + Copy, Self>,
                stack: &mut MemStack,
            ) -> bool {
                #[cfg(not(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri))))]
                {
                    let ScalarProduct {
                        map_a,
                        map_b,
                        accum,
                        alpha,
                    } = product;
                    let _ = (left, right, output, map_a, map_b, accum, alpha, stack);
                    false
                }
                #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri)))]
                {
                    fn run_req(caps: BlockCaps) -> StackReq {
                        StackReq::new_aligned::<[$ty; $mr]>(caps.kc * caps.mb, LANE_ALIGN)
                            .and(StackReq::new_aligned::<[$ty; $nr]>(caps.kc * caps.nb, LANE_ALIGN))
                            .and(StackReq::new_aligned::<[[$ty; $nr]; $mr]>(
                                caps.mb * caps.nb,
                                LANE_ALIGN,
                            ))
                    }

                    #[inline(never)]
                    fn run<Q: KernelReal, T: KernelReal>(
                        left: MatrixView<'_, Q>,
                        right: MatrixView<'_, T>,
                        mut output: MatrixViewMut<'_, $ty>,
                        product: ScalarProduct<
                            impl Fn(Q) -> $ty + Copy,
                            impl Fn(T) -> $ty + Copy,
                            $ty,
                        >,
                        caps: BlockCaps,
                        stack: &mut MemStack,
                    ) -> bool {
                        let min_caps = BlockCaps {
                            kc: 32,
                            nb: 32 / $nr,
                            mb: 1,
                        };
                        let BlockCaps {
                            kc: kc_cap,
                            nb: nb_cap,
                            mb: mb_cap,
                        } = if stack.can_hold(run_req(caps)) {
                            caps
                        } else if stack.can_hold(run_req(min_caps)) {
                            min_caps
                        } else {
                            return false;
                        };

                        let (pa, stack) =
                            stack.make_aligned_uninit::<[$ty; $mr]>(kc_cap * mb_cap, LANE_ALIGN);
                        let (pb, stack) =
                            stack.make_aligned_uninit::<[$ty; $nr]>(kc_cap * nb_cap, LANE_ALIGN);
                        let (tiles, _) = stack
                            .make_aligned_uninit::<[[$ty; $nr]; $mr]>(mb_cap * nb_cap, LANE_ALIGN);

                        let a = product.map_a;
                        let b = product.map_b;
                        let accum = product.accum;
                        let alpha = product.alpha;
                        let scaled_a = move |x: Q| alpha * a(x);
                        let brs = right.strides().0 as usize;
                        let bcs = right.strides().1 as usize;
                        let b_stride = brs
                            .checked_mul(core::mem::size_of::<$ty>())
                            .and_then(|bytes| bytes.checked_mul(64));
                        let direct_b = bcs == 1
                            && b_stride.is_some()
                            && core::any::TypeId::of::<T>() == core::any::TypeId::of::<$ty>();
                        let b_flags = (if direct_b { b_stride.unwrap() | 4 } else { 0 })
                            | if $double && sme::sme2_available() { 64 } else { 0 };
                        let ars = left.strides().0 as usize;
                        let acs = left.strides().1 as usize;
                        let a_row_bytes = ars.checked_mul(core::mem::size_of::<$ty>());
                        let source_a = matches!(acs, 1 | 3)
                            && a_row_bytes.is_some()
                            && core::any::TypeId::of::<Q>() == core::any::TypeId::of::<$ty>();
                        let b_row_bytes = brs.checked_mul(core::mem::size_of::<$ty>());
                        let source_b = matches!(bcs, 1 | 3)
                            && b_row_bytes.is_some()
                            && core::any::TypeId::of::<T>() == core::any::TypeId::of::<$ty>();
                        let crs = output.strides().0 as usize;
                        let ccs = output.strides().1 as usize;
                        let c_row_bytes = crs.checked_mul(core::mem::size_of::<$ty>());
                        let short_cpu_scatter = $double
                            && left.ncols() <= 32
                            && left.nrows() > 128
                            && right.ncols() > 32
                            && ccs == 3;
                        let stream_scatter =
                            !short_cpu_scatter && matches!(ccs, 1 | 3) && c_row_bytes.is_some();
                        let direct_c = accum == Accum::Replace
                            && !short_cpu_scatter
                            && ccs == 3
                            && left.ncols() <= 32
                            && c_row_bytes.is_some();
                        let row_blocks = left.nrows().div_ceil(mb_cap * $mr);
                        let depth_blocks = left.ncols().div_ceil(kc_cap);
                        let blocks = row_blocks
                            .checked_mul(depth_blocks)
                            .expect("bounded block count");
                        let mut wrote_output = false;

                        for jc in (0..right.ncols()).step_by(nb_cap * $nr) {
                            let nc = (nb_cap * $nr).min(right.ncols() - jc);
                            let count = nc.div_ceil($nr);
                            let retain_c = traversal::retain_c(traversal::Traffic {
                                rows: left.nrows(),
                                depth: left.ncols(),
                                cols: nc,
                                row_blocks,
                                depth_blocks,
                                padded_rows: left.nrows().div_ceil($mr) * $mr,
                                padded_cols: count * $nr,
                                input_bytes: core::mem::size_of::<T>(),
                                scalar_bytes: core::mem::size_of::<$ty>(),
                                b_strides: (brs, bcs),
                                c_strides: (crs, ccs),
                                direct_b,
                            });
                            let mut packed_pc = usize::MAX;

                            for block in 0..blocks {
                                let (ib, pb_index) = if retain_c {
                                    (block / depth_blocks, block % depth_blocks)
                                } else {
                                    (block % row_blocks, block / row_blocks)
                                };
                                let ic = ib * mb_cap * $mr;
                                let pc = pb_index * kc_cap;
                                let mc = (mb_cap * $mr).min(left.nrows() - ic);
                                let kc = kc_cap.min(left.ncols() - pc);
                                let row_panels = mc.div_ceil($mr);
                                let b_descriptor = SourceB {
                                    // SAFETY: pc/jc select the checked B rectangle.
                                    source: unsafe {
                                        right.as_ptr().add(pc * brs + jc * bcs).cast::<$ty>()
                                    },
                                    row_bytes: b_row_bytes.unwrap_or(0),
                                    packed: pb.as_mut_ptr().cast::<$ty>(),
                                    column_stride: bcs,
                                };
                                let mut call_flags = b_flags;
                                let mut used_source_b = false;
                                let right_pointer = if direct_b {
                                    // SAFETY: exact primitive scalar identity with non-negative strides.
                                    unsafe { right.as_ptr().add(pc * brs + jc).cast::<$ty>() }
                                } else if packed_pc != pc && source_b {
                                    packed_pc = pc;
                                    used_source_b = true;
                                    call_flags |= 16;
                                    (&b_descriptor as *const SourceB<$ty>).cast::<$ty>()
                                } else {
                                    if packed_pc != pc {
                                        for j in (0..nc).step_by($nr) {
                                            let start = j / $nr * kc;
                                            pack_panel(
                                                right.transpose(),
                                                PanelWindow {
                                                    row: jc + j,
                                                    depth: pc,
                                                    rows: $nr.min(nc - j),
                                                    inner: kc,
                                                },
                                                &mut pb[start..start + kc],
                                                b,
                                                Some(1.0),
                                            );
                                        }
                                        packed_pc = pc;
                                    }
                                    pb.as_ptr().cast::<$ty>()
                                };
                                let a_descriptor = SourceA {
                                    // SAFETY: ic/pc select a checked logical cell.
                                    source: unsafe {
                                        left.as_ptr().add(ic * ars + pc * acs).cast::<$ty>()
                                    },
                                    row_bytes: a_row_bytes.unwrap_or(0),
                                    packed: pa.as_mut_ptr().cast::<$ty>(),
                                    rows: mc,
                                    column_stride: acs,
                                    alpha,
                                };
                                let left_pointer = if source_a {
                                    call_flags |= 8;
                                    (&a_descriptor as *const SourceA<$ty>).cast::<$ty>()
                                } else {
                                    pack_native_rows(
                                        left,
                                        PanelWindow {
                                            row: ic,
                                            depth: pc,
                                            rows: mc,
                                            inner: kc,
                                        },
                                        pa,
                                        scaled_a,
                                        Some(alpha),
                                    )
                                    .as_ptr()
                                    .cast()
                                };

                                // SAFETY: bounded initialized panels or checked descriptors and
                                // 128-byte-aligned private scratch carved from MemStack.
                                let ok = unsafe {
                                    sme::$kernel(
                                        left_pointer,
                                        right_pointer,
                                        if direct_c {
                                            output
                                                .as_mut_ptr()
                                                .add(ic * crs + jc * ccs)
                                                .cast::<$ty>()
                                        } else {
                                            tiles.as_mut_ptr().cast()
                                        },
                                        kc,
                                        nc,
                                        if direct_c { c_row_bytes.unwrap() } else { 128 },
                                        if direct_c { mc } else { row_panels * $mr },
                                        (if direct_c { 32 } else { 2 })
                                            | call_flags
                                            | usize::from(retain_c && pc != 0),
                                    )
                                };

                                if ok == 0 {
                                    if used_source_b {
                                        packed_pc = usize::MAX;
                                    }

                                    if !wrote_output && (!retain_c || pb_index == 0) {
                                        return false;
                                    }

                                    let subblock = Subblock {
                                        ic,
                                        jc,
                                        pc,
                                        mc,
                                        nc,
                                        kc,
                                    };

                                    if direct_c {
                                        fallback_subblock(
                                            left,
                                            right,
                                            output.reborrow(),
                                            subblock,
                                            ScalarProduct {
                                                accum: Accum::Replace,
                                                ..product
                                            },
                                        );
                                        wrote_output = true;
                                        continue;
                                    }

                                    fallback_tiles::<$mr, $nr, _, _, _>(
                                        left,
                                        right,
                                        tiles,
                                        subblock,
                                        ScalarProduct {
                                            accum: if retain_c && pc != 0 {
                                                Accum::Add
                                            } else {
                                                Accum::Replace
                                            },
                                            ..product
                                        },
                                    );
                                }

                                if direct_c {
                                    wrote_output = true;
                                    continue;
                                }

                                if !retain_c || pb_index + 1 == depth_blocks {
                                    let add_to_c = accum == Accum::Add || (!retain_c && pc != 0);

                                    if stream_scatter {
                                        // SAFETY: successful SME or fallback computation wrote complete dense tiles.
                                        let ok = unsafe {
                                            sme::$scatter(
                                                tiles.as_ptr().cast(),
                                                output
                                                    .as_mut_ptr()
                                                    .add(ic * crs + jc * ccs)
                                                    .cast::<$ty>(),
                                                nc,
                                                c_row_bytes.unwrap(),
                                                mc,
                                                ccs,
                                                usize::from(add_to_c),
                                            )
                                        };

                                        if ok != 0 {
                                            wrote_output = true;
                                            continue;
                                        }
                                    }

                                    // SAFETY: successful call initialized this dense prefix of tiles.
                                    let initialized = unsafe {
                                        core::slice::from_raw_parts(
                                            tiles.as_ptr().cast::<[[$ty; $nr]; $mr]>(),
                                            count * row_panels,
                                        )
                                    };

                                    for (panel, tile) in initialized.iter().enumerate() {
                                        let i = panel / count * $mr;
                                        let j = panel % count * $nr;
                                        crate::portable::scatter::tile(
                                            &mut output,
                                            ic + i,
                                            jc + j,
                                            tile,
                                            $mr.min(mc - i),
                                            $nr.min(nc - j),
                                            add_to_c,
                                        );
                                    }
                                    wrote_output = true;
                                }
                            }
                        }

                        true
                    }

                    #[inline(never)]
                    fn run_direct<Q: KernelReal, T: KernelReal>(
                        left: MatrixView<'_, Q>,
                        right: MatrixView<'_, T>,
                        mut output: MatrixViewMut<'_, $ty>,
                        product: ScalarProduct<
                            impl Fn(Q) -> $ty + Copy,
                            impl Fn(T) -> $ty + Copy,
                            $ty,
                        >,
                        b_flags: usize,
                        stack: &mut MemStack,
                    ) -> bool {
                        let brs = right.strides().0 as usize;
                        let blocks = traversal::DirectBlocks::preferred(
                            left.nrows(), left.ncols(), right.ncols(), brs, $double,
                        );
                        let Some(blocks) = blocks.fitting(|panels| {
                            stack.can_hold(StackReq::new_aligned::<[$ty; 32]>(panels, LANE_ALIGN))
                        }) else {
                            return false;
                        };
                        let kc_cap = blocks.depth;
                        let mc_cap = blocks.rows;
                        let nc_cap = blocks.packed_cols.unwrap_or(right.ncols());
                        let (scratch, stack) =
                            stack.make_aligned_uninit::<[$ty; 32]>(kc_cap * (mc_cap / 32), LANE_ALIGN);
                        let (pb, _) = stack.make_aligned_uninit::<[$ty; 32]>(
                            kc_cap * (blocks.packed_cols.unwrap_or(0) / 32), LANE_ALIGN,
                        );

                        let rs = output.strides().0 as usize;
                        let Some(row_bytes) = rs.checked_mul(core::mem::size_of::<$ty>()) else {
                            return false;
                        };
                        let ars = left.strides().0 as usize;
                        let acs = left.strides().1 as usize;
                        let a = product.map_a;
                        let accum = product.accum;
                        let alpha = product.alpha;
                        let scaled_a = move |x: Q| alpha * a(x);
                        let source_row_bytes = ars.checked_mul(core::mem::size_of::<$ty>());
                        let source_a = matches!(acs, 1 | 3)
                            && source_row_bytes.is_some()
                            && core::any::TypeId::of::<Q>() == core::any::TypeId::of::<$ty>();
                        let mut wrote_output = false;

                        for pc in (0..left.ncols()).step_by(kc_cap) {
                            let kc = kc_cap.min(left.ncols() - pc);
                            let block_accum = if accum == Accum::Add || pc != 0 {
                                Accum::Add
                            } else {
                                Accum::Replace
                            };
                            let acc_flag = usize::from(block_accum == Accum::Add);

                            for jc in (0..right.ncols()).step_by(nc_cap) {
                                let nc = nc_cap.min(right.ncols() - jc);
                                let b_descriptor = SourceB {
                                    // SAFETY: pc/jc select a logical B cell. The caller checked
                                    // both the scalar type and the encoded byte stride.
                                    source: unsafe {
                                        right.as_ptr().add(pc * brs + jc).cast::<$ty>()
                                    },
                                    row_bytes: brs * size_of::<$ty>(),
                                    packed: pb.as_mut_ptr().cast::<$ty>(),
                                    column_stride: 1,
                                };
                                let mut b_packed = false;

                                for ic in (0..left.nrows()).step_by(mc_cap) {
                                    let mc = mc_cap.min(left.nrows() - ic);
                                    let descriptor = SourceA {
                                        // SAFETY: ic/pc select a logical input cell.
                                        source: unsafe {
                                            left.as_ptr().add(ic * ars + pc * acs).cast::<$ty>()
                                        },
                                        row_bytes: source_row_bytes.unwrap_or(0),
                                        packed: scratch.as_mut_ptr().cast::<$ty>(),
                                        rows: mc,
                                        column_stride: acs,
                                        alpha,
                                    };
                                    let (left_pointer, a_flags) = if source_a {
                                        ((&descriptor as *const SourceA<$ty>).cast::<$ty>(), 8)
                                    } else {
                                        (
                                            pack_native_rows(
                                                left,
                                                PanelWindow {
                                                    row: ic,
                                                    depth: pc,
                                                    rows: mc,
                                                    inner: kc,
                                                },
                                                scratch,
                                                scaled_a,
                                                Some(alpha),
                                            )
                                            .as_ptr()
                                            .cast(),
                                            0,
                                        )
                                    };
                                    // The first successful row block packs B before computing. Later
                                    // blocks reuse those panels until the next (pc, jc) rectangle.
                                    let sme2_load_flag = if $double && sme::sme2_available() {
                                        64
                                    } else {
                                        0
                                    };
                                    let (right_pointer, flags) = if blocks.packed_cols.is_none() {
                                        (b_descriptor.source, b_flags)
                                    } else if !b_packed {
                                        (
                                            (&b_descriptor as *const SourceB<$ty>).cast::<$ty>(),
                                            16 | sme2_load_flag,
                                        )
                                    } else {
                                        (b_descriptor.packed.cast_const(), sme2_load_flag)
                                    };

                                    // SAFETY: A and B have disjoint panel storage, rounded up to
                                    // whole 32-lane panels. Direct B and C have unit column stride.
                                    let ok = unsafe {
                                        sme::$kernel(
                                            left_pointer,
                                            right_pointer,
                                            output.as_mut_ptr().add(ic * rs + jc).cast::<$ty>(),
                                            kc,
                                            nc,
                                            row_bytes,
                                            mc,
                                            acc_flag | flags | a_flags,
                                        )
                                    };

                                    if ok == 0 {
                                        if !wrote_output {
                                            return false;
                                        }

                                        fallback_subblock(
                                            left,
                                            right,
                                            output.reborrow(),
                                            Subblock {
                                                ic,
                                                jc,
                                                pc,
                                                mc,
                                                nc,
                                                kc,
                                            },
                                            ScalarProduct {
                                                accum: block_accum,
                                                ..product
                                            },
                                        );
                                    } else {
                                        wrote_output = true;
                                        if blocks.packed_cols.is_some() {
                                            b_packed = true;
                                        }
                                    }
                                }
                            }
                        }

                        true
                    }

                    fn execute<Q: KernelReal, T: KernelReal>(
                        left: MatrixView<'_, Q>,
                        right: MatrixView<'_, T>,
                        mut output: MatrixViewMut<'_, $ty>,
                        product: ScalarProduct<
                            impl Fn(Q) -> $ty + Copy,
                            impl Fn(T) -> $ty + Copy,
                            $ty,
                        >,
                        stack: &mut MemStack,
                    ) -> bool {
                        if <$ty as NativeScalar>::wide_product(
                            left,
                            right,
                            output.reborrow(),
                            product.map_a,
                            product.accum,
                            product.alpha,
                            stack,
                        ) {
                            return true;
                        }

                        if output.strides().1 == 1
                            && right.strides().1 == 1
                            && core::any::TypeId::of::<T>() == core::any::TypeId::of::<$ty>()
                            && let Some(encoded) = (right.strides().0 as usize)
                                .checked_mul(core::mem::size_of::<$ty>())
                                .and_then(|bytes| bytes.checked_mul(64))
                        {
                            let flags = encoded
                                | 4
                                | if $double && sme::sme2_available() { 64 } else { 0 };
                            return run_direct(left, right, output, product, flags, stack);
                        }

                        let (kc, nb, mb) = if left.ncols() <= 32 && right.ncols() <= 32 {
                            (32, 32 / $nr, 1)
                        } else if left.ncols() <= 32 && right.ncols() <= 64 {
                            (32, 64 / $nr, 1)
                        } else if left.ncols() <= 32 && right.ncols() <= 128 {
                            if $double && left.nrows() > 128 && output.strides().1 == 3 {
                                (32, 128 / $nr, 4)
                            } else {
                                (32, 128 / $nr, 1)
                            }
                        } else if left.ncols() <= 32 {
                            if $double && left.nrows() > 128 && output.strides().1 == 3 {
                                (32, 256 / $nr, 8)
                            } else {
                                (32, 256 / $nr, 1)
                            }
                        } else if left.ncols() <= 64 && right.ncols() <= 64 {
                            (64, 64 / $nr, 2)
                        } else if left.ncols() <= 128 && right.ncols() <= 128 {
                            (128, 128 / $nr, 4)
                        } else {
                            (128, 256 / $nr, 8)
                        };

                        run(left, right, output, product, BlockCaps { kc, nb, mb }, stack)
                    }

                    if !left.layout().is_non_negative_strides()
                        || !right.layout().is_non_negative_strides()
                        || !output.layout().is_non_negative_strides()
                        || !product.alpha.is_finite()
                        || left.nrows() < $mr / 2
                        || right.ncols() < $nr / 2
                        || left.ncols() < 16
                        || !sme::available($double)
                    {
                        return false;
                    }

                    if output.strides().0 == 1 {
                        execute(
                            right.transpose(),
                            left.transpose(),
                            output.into_transpose(),
                            product.transposed(),
                            stack,
                        )
                    } else {
                        execute(left, right, output, product, stack)
                    }
                }
            }
        }
    };
}

scalar!(f32, 32, 32, f32_kernel, pack_f32, scale_f32, f32_scatter, false;);
scalar!(f64, 32, 16, f64_kernel, pack_f64, scale_f64, f64_scatter, true;
    #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri)))]
    #[inline]
    fn wide_scratch_req(rows: usize, depth: usize, cols: usize) -> StackReq {
        wide::scratch_req(rows, depth, cols).or(cached::scratch_req(rows, depth, cols))
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos", feature = "std", not(miri)))]
    #[inline]
    fn wide_product<Q: KernelReal, T: KernelReal>(
        left: MatrixView<'_, Q>,
        right: MatrixView<'_, T>,
        output: MatrixViewMut<'_, Self>,
        map: impl Fn(Q) -> Self + Copy,
        accum: Accum,
        alpha: Self,
        stack: &mut MemStack,
    ) -> bool {
        let mut output = output;
        wide::multiply(left, right, output.reborrow(), map, accum, alpha, stack)
            || cached::multiply(left, right, output, accum, alpha, stack)
    }
);

#[cfg(all(
    test,
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
mod wide_tests;

#[cfg(all(
    test,
    target_arch = "aarch64",
    target_os = "macos",
    feature = "std",
    not(miri)
))]
mod cached_tests;

#[cfg(test)]
mod packing_tests;

#[cfg(test)]
mod fallback_tests {
    use super::*;
    use crate::Accum;
    use gemmstone_core::{MatrixView, MatrixViewMut};

    #[test]
    fn per_tile_fallback_under_accum_add_never_double_accumulates() {
        // Simulate tile 0 completing via SME2 and tile 1 falling back per-tile under `Accum::Add`.
        let m = 4;
        let k = 3;
        let n = 4;
        let a_data: Vec<f64> = (0..m * k).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let b_data: Vec<f64> = (0..k * n).map(|i| (i as f64 + 2.0) * 0.25).collect();
        let mut c_data: Vec<f64> = (0..m * n).map(|i| 10.0 + i as f64).collect();
        let mut expected = c_data.clone();

        let a = MatrixView::from_row_major(&a_data, m, k).unwrap();
        let b = MatrixView::from_row_major(&b_data, k, n).unwrap();
        let mut c = MatrixViewMut::from_row_major(&mut c_data, m, n).unwrap();
        let alpha = 1.5_f64;

        // Tile 0 (rows 0..2, cols 0..4) and Tile 1 (rows 2..4, cols 0..4).
        let prod_add = ScalarProduct {
            map_a: |x| x,
            map_b: |x| x,
            accum: Accum::Add,
            alpha,
        };
        fallback_subblock(
            a,
            b,
            c.reborrow(),
            Subblock {
                ic: 0,
                jc: 0,
                pc: 0,
                mc: 2,
                nc: n,
                kc: k,
            },
            prod_add,
        );
        fallback_subblock(
            a,
            b,
            c.reborrow(),
            Subblock {
                ic: 2,
                jc: 0,
                pc: 0,
                mc: 2,
                nc: n,
                kc: k,
            },
            prod_add,
        );

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;

                for p in 0..k {
                    sum += a[(i, p)] * b[(p, j)];
                }

                expected[i * n + j] += alpha * sum;
                assert!(
                    (c_data[i * n + j] - expected[i * n + j]).abs() < 1e-12,
                    "mismatch at ({i}, {j})"
                );
            }
        }

        // Also test `fallback_tiles` with `retain = false` followed by `retain = true`.
        let mut tiles = [core::mem::MaybeUninit::<[[f64; 4]; 4]>::uninit(); 1];
        fallback_tiles::<4, 4, _, _, _>(
            a,
            b,
            &mut tiles,
            Subblock {
                ic: 0,
                jc: 0,
                pc: 0,
                mc: m,
                nc: n,
                kc: 2,
            },
            ScalarProduct {
                accum: Accum::Replace,
                ..prod_add
            },
        );
        fallback_tiles::<4, 4, _, _, _>(
            a,
            b,
            &mut tiles,
            Subblock {
                ic: 0,
                jc: 0,
                pc: 2,
                mc: m,
                nc: n,
                kc: 1,
            },
            prod_add,
        );
        // SAFETY: initialized by `fallback_tiles` with `retain = false` above.
        let tile = unsafe { tiles[0].assume_init() };
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[(i, p)] * b[(p, j)];
                }
                assert!((tile[i][j] - alpha * sum).abs() < 1e-12);
            }
        }
    }
}
