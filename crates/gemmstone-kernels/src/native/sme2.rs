//! Apple `FEAT_SME` / `FEAT_SME2` / `FEAT_SME_F64F64` feature detection, source descriptors,
//! and naked AArch64 streaming-mode assembly microkernels.
#![deny(unsafe_op_in_unsafe_fn)]

use crate::Accum;
use gemmstone_core::{MatrixView, MatrixViewMut};
use std::sync::OnceLock;

/// ABI shared with `sme_f32.s` / `sme_f64.s` when flag bit 3 is set. The source
/// is read only at logical cells; SME initializes the private packed scratch.
/// Descriptor column strides 1 and 3 are handled without reading gap cells.
/// The kernel multiplies by alpha while storing A, skipping arithmetic for +1.
#[repr(C)]
pub(in crate::native) struct SourceA<S> {
    pub(in crate::native) source: *const S,
    pub(in crate::native) row_bytes: usize,
    pub(in crate::native) packed: *mut S,
    pub(in crate::native) rows: usize,
    pub(in crate::native) column_stride: usize,
    pub(in crate::native) alpha: S,
}

// All three assembly kernels load alpha at the same byte offset.
const _: () = {
    assert!(core::mem::offset_of!(SourceA<f32>, alpha) == 40);
    assert!(core::mem::offset_of!(SourceA<f64>, alpha) == 40);
};

/// ABI shared with `sme_f32.s` / `sme_f64.s` when flag bit 4 is set.
#[repr(C)]
pub(in crate::native) struct SourceB<S> {
    pub(in crate::native) source: *const S,
    pub(in crate::native) row_bytes: usize,
    pub(in crate::native) packed: *mut S,
    pub(in crate::native) column_stride: usize,
}

struct Features {
    single: bool,
    double: bool,
    sme2: bool,
    fp16: bool,
    bf16: bool,
}

static FEATURES: OnceLock<Features> = OnceLock::new();

unsafe extern "C" {
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        old: *mut core::ffi::c_void,
        len: *mut usize,
        new: *mut core::ffi::c_void,
        new_len: usize,
    ) -> core::ffi::c_int;
}

fn flag(name: &core::ffi::CStr) -> bool {
    let mut value = 0u32;
    let mut len = core::mem::size_of_val(&value);
    // SAFETY: name is NUL-terminated, value and len are writable for their
    // declared sizes, and a null new pointer requests a read-only query.
    unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u32).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        ) == 0
            && len == 4
            && value == 1
    }
}

fn features() -> &'static Features {
    FEATURES.get_or_init(|| Features {
        single: flag(c"hw.optional.arm.FEAT_SME"),
        double: flag(c"hw.optional.arm.FEAT_SME_F64F64"),
        sme2: flag(c"hw.optional.arm.FEAT_SME2"),
        fp16: flag(c"hw.optional.arm.FEAT_FP16"),
        bf16: flag(c"hw.optional.arm.FEAT_BF16"),
    })
}

pub(in crate::native) fn available(double: bool) -> bool {
    let f = features();
    f.single && (!double || f.double)
}

pub(in crate::native) fn sme2_available() -> bool {
    let f = features();
    f.single && f.double && f.sme2
}

pub(in crate::native) fn fp16_fmopa_available() -> bool {
    let f = features();
    f.single && f.sme2 && f.fp16
}

pub(in crate::native) fn bf16_fmopa_available() -> bool {
    let f = features();
    f.single && f.sme2 && f.bf16
}

pub(in crate::native) fn i8_smopa_available() -> bool {
    let f = features();
    f.single && f.sme2
}

// SAFETY: base C ABI, d8-d15/SP restored, x18/callee GPRs untouched.
// Requires SME2 and SVL=512 with inactive SM/ZA/lazy-save state. Source has
// readable rows*cols logical f64 cells with cs 1 or 3. Destination is a
// disjoint ceil(cols/16)*rows*16 scalar panels; dummy columns are zeroed.
// All pointer arithmetic and complete panel capacity are caller-bounded.
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn pack_b_f64(
    source: *const f64,
    output: *mut f64,
    rows: usize,
    cols: usize,
    source_row_bytes: usize,
    column_stride: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_pack_b_f64.s"), options(raw));
}

// SAFETY: the same base C ABI and inactive-state guards as f64_kernel,
// additionally requiring SME2. Packed A uses 16 lanes; with SourceA a final
// <=8-row panel uses eight lanes and descriptor.rows must equal rows.
// Packed B uses 32 lanes. C is row-contiguous. Only flag bits 0,2,3 and
// encoded B row bytes (6+) are supported; other layout bits decline.
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f64_wide_kernel(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    k: usize,
    cols: usize,
    row_bytes: usize,
    rows: usize,
    flags: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_f64_wide.s"), options(raw));
}

// SAFETY: each function implements the base AArch64 C ABI, restores d8-d15,
// x19-x24 and SP, leaves x18 untouched, and always returns. The
// assembly checks SVL=512 and inactive SM/ZA/TPIDR2 before changing state,
// restores non-streaming state, and reads initialized panels or logical cells.
// Caller supplies k*32 initialized A scalars and ceil(cols/NR)*k*NR
// initialized B scalars (or the direct strided B rectangle when flag bit 2
// is set) and ceil(rows/32) A micro-panels. Flag bit 3 instead supplies a
// SourceA descriptor with column stride 1 or 3 and writable packed scratch
// for ceil(source.rows/32)*k*32 scalars. Flag bit 4 supplies SourceB with
// column stride 1 or 3 and writable ceil(cols/NR)*k*NR scratch instead of
// prepacked B. Bit 5 writes stride-3 C directly with logical masks and
// requires bits 0/1 clear. Bits 6+ encode B row bytes;
// f64 additionally uses bit 6 for SME2 loads and removes that low byte bit
// during decoding (f64 row bytes are always divisible by eight).
// Caller also supplies writable C cells,
// row stride, tile layout flag, and initialized C when accumulating.
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f32_kernel(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    k: usize,
    cols: usize,
    row_bytes: usize,
    rows: usize,
    flags: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_f32.s"), options(raw));
}

#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f64_kernel(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    k: usize,
    cols: usize,
    row_bytes: usize,
    rows: usize,
    flags: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_f64.s"), options(raw));
}

// SAFETY: base C ABI, d8-d15/SP restored, x18/callee GPRs untouched.
// Declines active/dormant SME state before any memory access. Source is a
// dense prefix of initialized complete 32-by-NR tiles. Output is a valid
// logical rows-by-cols rectangle with column stride 1 or 3; initialized
// logical output is required only for accumulation. Masks exclude all gaps.
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f32_scatter(
    tiles: *const f32,
    output: *mut f32,
    cols: usize,
    row_bytes: usize,
    rows: usize,
    column_stride: usize,
    accumulate: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/scatter_f32.s"), options(raw));
}

#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f64_scatter(
    tiles: *const f64,
    output: *mut f64,
    cols: usize,
    row_bytes: usize,
    rows: usize,
    column_stride: usize,
    accumulate: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/scatter_f64.s"), options(raw));
}

// SAFETY: base AArch64 C ABI, restores d8-d15, x19-x24, and SP; leaves x18 untouched.
// Checks SVL=512 and inactive SM/ZA/TPIDR2 before touching state or memory, returning 0
// cleanly if SME state is active/dormant or SVL != 512.
// Caller supplies ceil(rows/32) initialized packed A panels and ceil(cols/32) initialized
// packed B panels (each k_pairs * 64 u16 elements, 128 bytes per k-pair), plus a writable
// row-contiguous (`col_stride == 1`) rows-by-cols f32 C buffer with stride `c_row_bytes`
// (initialized logical cells required when `accumulate != 0`).
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn f16_f32_kernel(
    a_packed: *const u16,
    b_packed: *const u16,
    c: *mut f32,
    k_pairs: usize,
    cols: usize,
    c_row_bytes: usize,
    rows: usize,
    accumulate: usize,
    alpha: f32,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_f16_f32.s"), options(raw));
}

// SAFETY: identical ABI, state-guard, and buffer contract as `f16_f32_kernel`, operating on
// `bf16` input bit patterns via 2-way widening `bfmopa`.
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn bf16_f32_kernel(
    a_packed: *const u16,
    b_packed: *const u16,
    c: *mut f32,
    k_pairs: usize,
    cols: usize,
    c_row_bytes: usize,
    rows: usize,
    accumulate: usize,
    alpha: f32,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_bf16_f32.s"), options(raw));
}

// SAFETY: base AArch64 C ABI, restores d8-d15, x19-x24, and SP; leaves x18 untouched.
// Checks SVL=512 and inactive SM/ZA/TPIDR2 before touching state or memory, returning 0
// cleanly if SME state is active/dormant or SVL != 512.
// Caller supplies ceil(rows/32) initialized packed A panels and ceil(cols/32) initialized
// packed B panels (each k_quads * 128 i8 elements), plus a writable row-contiguous
// (`col_stride == 1`) rows-by-cols i32 C buffer with stride `c_row_bytes` (initialized
// logical cells required when `accumulate != 0`).
#[unsafe(naked)]
pub(in crate::native) unsafe extern "C" fn i8_i32_kernel(
    a_packed: *const i8,
    b_packed: *const i8,
    c: *mut i32,
    k_quads: usize,
    cols: usize,
    c_row_bytes: usize,
    rows: usize,
    accumulate: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("sme2/sme_i8_i32.s"), options(raw));
}

#[repr(C, align(128))]
struct AlignedU16<const N: usize>([core::mem::MaybeUninit<u16>; N]);

#[repr(C, align(128))]
struct AlignedTileF32([[f32; 32]; 32]);

const LOWPREC_MB_PANELS: usize = 2;
const LOWPREC_NB_PANELS: usize = 8;
const LOWPREC_KC_PAIRS: usize = 128;
const LOWPREC_KC: usize = LOWPREC_KC_PAIRS * 2;
const LOWPREC_MC: usize = LOWPREC_MB_PANELS * 32;
const LOWPREC_NC: usize = LOWPREC_NB_PANELS * 32;

/// Pack `mc × kc` elements of `mat[ic..ic+mc, pc..pc+kc]` into `ceil(mc/32)` SME2 2-way
/// widening panels (each `k_pairs * 64` `u16` elements, zero-padded to 32 rows and even `kc`).
///
/// Uses NEON 4×4 `u32` transposition for row-contiguous matrices (`cs == 1`) and NEON `vzip`
/// interleaving for column-contiguous matrices (`rs == 1`), falling back to scalar reads for
/// general strides. Initializes every element in `out[..ceil(mc/32) * k_pairs * 64]`.
fn pack_lowprec_panels(
    mat: MatrixView<'_, u16>,
    ic: usize,
    pc: usize,
    mc: usize,
    kc: usize,
    out: &mut [core::mem::MaybeUninit<u16>],
) {
    use core::arch::aarch64::*;

    let k_pairs = kc.div_ceil(2);
    let row_panels = mc.div_ceil(32);
    let (rs_raw, cs_raw) = mat.strides();

    if cs_raw == 1 && rs_raw >= 0 {
        let rs = rs_raw as usize;
        let full_pairs = kc / 2;
        let full_pairs_4 = full_pairs & !3;
        let base_ptr = mat.as_ptr();
        let dst_base = out.as_mut_ptr().cast::<u16>();

        for rp in 0..row_panels {
            let r_base = ic + rp * 32;
            let mr = (mc - rp * 32).min(32);
            let mr_4 = mr & !3;
            let panel_base = rp * k_pairs * 64;

            // SAFETY: `mat` has unit column stride and non-negative row stride `rs`, with
            // `(r_base + r, pc + k)` strictly in bounds for `r < mr` and `k < kc`. Every
            // `full_pairs_4` step reads 4 contiguous `u32` (8 `u16`) pairs within `kc`.
            unsafe {
                let mut rb = 0usize;

                while rb < mr_4 {
                    let row0 = base_ptr.add((r_base + rb) * rs + pc);
                    let row1 = base_ptr.add((r_base + rb + 1) * rs + pc);
                    let row2 = base_ptr.add((r_base + rb + 2) * rs + pc);
                    let row3 = base_ptr.add((r_base + rb + 3) * rs + pc);

                    let mut kp = 0usize;

                    while kp < full_pairs_4 {
                        let off = 2 * kp;
                        let v0 = vld1q_u32(row0.add(off).cast::<u32>());
                        let v1 = vld1q_u32(row1.add(off).cast::<u32>());
                        let v2 = vld1q_u32(row2.add(off).cast::<u32>());
                        let v3 = vld1q_u32(row3.add(off).cast::<u32>());

                        let t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
                        let t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
                        let t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
                        let t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

                        let c0 = vreinterpretq_u32_u64(vzip1q_u64(t0, t2));
                        let c1 = vreinterpretq_u32_u64(vzip1q_u64(t1, t3));
                        let c2 = vreinterpretq_u32_u64(vzip2q_u64(t0, t2));
                        let c3 = vreinterpretq_u32_u64(vzip2q_u64(t1, t3));

                        let dst = dst_base.add(panel_base + kp * 64 + 2 * rb);
                        vst1q_u32(dst.cast::<u32>(), c0);
                        vst1q_u32(dst.add(64).cast::<u32>(), c1);
                        vst1q_u32(dst.add(128).cast::<u32>(), c2);
                        vst1q_u32(dst.add(192).cast::<u32>(), c3);

                        kp += 4;
                    }

                    while kp < k_pairs {
                        let off = 2 * kp;
                        let has_k1 = off + 1 < kc;
                        let dst = dst_base.add(panel_base + kp * 64 + 2 * rb);

                        for (lane, row_p) in [row0, row1, row2, row3].into_iter().enumerate() {
                            dst.add(2 * lane).write(row_p.add(off).read());
                            dst.add(2 * lane + 1).write(if has_k1 {
                                row_p.add(off + 1).read()
                            } else {
                                0
                            });
                        }

                        kp += 1;
                    }

                    rb += 4;
                }

                for kp in 0..k_pairs {
                    let off = 2 * kp;
                    let has_k1 = off + 1 < kc;
                    let dst = dst_base.add(panel_base + kp * 64);

                    for r in mr_4..mr {
                        let row_p = base_ptr.add((r_base + r) * rs + pc);
                        dst.add(2 * r).write(row_p.add(off).read());
                        dst.add(2 * r + 1).write(if has_k1 {
                            row_p.add(off + 1).read()
                        } else {
                            0
                        });
                    }

                    if mr < 32 {
                        core::ptr::write_bytes(dst.add(2 * mr), 0, 64 - 2 * mr);
                    }
                }
            }
        }

        return;
    }

    if rs_raw == 1 && cs_raw >= 0 {
        let cs = cs_raw as usize;
        let base_ptr = mat.as_ptr();
        let dst_base = out.as_mut_ptr().cast::<u16>();

        for rp in 0..row_panels {
            let r_base = ic + rp * 32;
            let mr = (mc - rp * 32).min(32);
            let mr_8 = mr & !7;
            let panel_base = rp * k_pairs * 64;

            // SAFETY: `mat` has unit row stride and non-negative column stride `cs`, with
            // `(r_base + r, pc + k)` strictly in bounds for `r < mr` and `k < kc`.
            unsafe {
                let zeros = vdupq_n_u16(0);

                for kp in 0..k_pairs {
                    let k0 = pc + 2 * kp;
                    let has_k1 = 2 * kp + 1 < kc;
                    let src0 = base_ptr.add(r_base + k0 * cs);
                    let src1 = if has_k1 { src0.add(cs) } else { src0 };
                    let dst = dst_base.add(panel_base + kp * 64);

                    let mut r = 0usize;

                    while r < mr_8 {
                        let a0 = vld1q_u16(src0.add(r));
                        let a1 = if has_k1 {
                            vld1q_u16(src1.add(r))
                        } else {
                            zeros
                        };
                        let lo = vzip1q_u16(a0, a1);
                        let hi = vzip2q_u16(a0, a1);
                        vst1q_u16(dst.add(2 * r), lo);
                        vst1q_u16(dst.add(2 * r + 8), hi);
                        r += 8;
                    }

                    while r < mr {
                        dst.add(2 * r).write(src0.add(r).read());
                        dst.add(2 * r + 1)
                            .write(if has_k1 { src1.add(r).read() } else { 0 });
                        r += 1;
                    }

                    if mr < 32 {
                        core::ptr::write_bytes(dst.add(2 * mr), 0, 64 - 2 * mr);
                    }
                }
            }
        }

        return;
    }

    for rp in 0..row_panels {
        let r_base = ic + rp * 32;
        let mr = (mc - rp * 32).min(32);
        let panel_base = rp * k_pairs * 64;

        for kp in 0..k_pairs {
            let k0 = pc + 2 * kp;
            let has_k1 = 2 * kp + 1 < kc;
            let k1 = k0 + 1;
            let dst = panel_base + kp * 64;

            for r in 0..mr {
                out[dst + 2 * r].write(mat[(r_base + r, k0)]);
                out[dst + 2 * r + 1].write(if has_k1 { mat[(r_base + r, k1)] } else { 0 });
            }

            if mr < 32 {
                for slot in &mut out[dst + 2 * mr..dst + 64] {
                    slot.write(0);
                }
            }
        }
    }
}

#[inline]
fn pack_lowprec_a_panels(
    a_bits: MatrixView<'_, u16>,
    ic: usize,
    pc: usize,
    mc: usize,
    kc: usize,
    pa: &mut [core::mem::MaybeUninit<u16>],
) {
    pack_lowprec_panels(a_bits, ic, pc, mc, kc, pa);
}

#[inline]
fn pack_lowprec_b_panels(
    b_bits: MatrixView<'_, u16>,
    pc: usize,
    jc: usize,
    kc: usize,
    nc: usize,
    pb: &mut [core::mem::MaybeUninit<u16>],
) {
    pack_lowprec_panels(b_bits.transpose(), jc, pc, nc, kc, pb);
}

type LowPrecKernelFn = unsafe extern "C" fn(
    *const u16,
    *const u16,
    *mut f32,
    usize,
    usize,
    usize,
    usize,
    usize,
    f32,
) -> u32;

fn run_lowprec_direct(
    kernel: LowPrecKernelFn,
    is_bf16: bool,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    mut c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
) -> bool {
    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();
    let c_rs = c.strides().0 as usize;

    let Some(c_row_bytes) = c_rs.checked_mul(core::mem::size_of::<f32>()) else {
        return false;
    };

    let mut pa =
        AlignedU16([core::mem::MaybeUninit::uninit(); LOWPREC_MB_PANELS * LOWPREC_KC_PAIRS * 64]);
    let mut pb =
        AlignedU16([core::mem::MaybeUninit::uninit(); LOWPREC_NB_PANELS * LOWPREC_KC_PAIRS * 64]);
    let mut wrote_output = false;

    for pc in (0..k).step_by(LOWPREC_KC) {
        let kc = LOWPREC_KC.min(k - pc);
        let k_pairs = kc.div_ceil(2);
        let block_accum = if accum == Accum::Add || pc != 0 {
            Accum::Add
        } else {
            Accum::Replace
        };

        for jc in (0..n).step_by(LOWPREC_NC) {
            let nc = LOWPREC_NC.min(n - jc);
            pack_lowprec_b_panels(b_bits, pc, jc, kc, nc, &mut pb.0);

            for ic in (0..m).step_by(LOWPREC_MC) {
                let mc = LOWPREC_MC.min(m - ic);
                pack_lowprec_a_panels(a_bits, ic, pc, mc, kc, &mut pa.0);

                // SAFETY: `c` has unit column stride and non-negative row stride `c_rs`, so
                // `(ic, jc)` lies inside `c` and `mc × nc` logical elements are exclusively
                // writable. `pa` and `pb` hold initialized `ceil(mc/32)` and `ceil(nc/32)`
                // panels of `k_pairs * 64` u16 elements each.
                let ok = unsafe {
                    kernel(
                        pa.0.as_ptr().cast::<u16>(),
                        pb.0.as_ptr().cast::<u16>(),
                        c.as_mut_ptr().add(ic * c_rs + jc),
                        k_pairs,
                        nc,
                        c_row_bytes,
                        mc,
                        usize::from(block_accum == Accum::Add),
                        alpha,
                    )
                };

                if ok == 0 {
                    if !wrote_output {
                        return false;
                    }

                    crate::lowprec::subblock_portable(
                        is_bf16,
                        a_bits,
                        b_bits,
                        c.reborrow(),
                        ic,
                        jc,
                        pc,
                        mc,
                        nc,
                        kc,
                        block_accum,
                        alpha,
                    );
                }

                wrote_output = true;
            }
        }
    }

    true
}

fn run_lowprec_strided(
    kernel: LowPrecKernelFn,
    is_bf16: bool,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    mut c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
) -> bool {
    let (m, k) = a_bits.shape();
    let n = b_bits.ncols();

    let mut pa = AlignedU16([core::mem::MaybeUninit::uninit(); LOWPREC_KC_PAIRS * 64]);
    let mut pb = AlignedU16([core::mem::MaybeUninit::uninit(); LOWPREC_KC_PAIRS * 64]);
    let mut tile = AlignedTileF32([[0.0_f32; 32]; 32]);
    let mut wrote_output = false;

    for ic in (0..m).step_by(32) {
        let mc = (m - ic).min(32);

        for jc in (0..n).step_by(32) {
            let nc = (n - jc).min(32);

            for pc in (0..k).step_by(LOWPREC_KC) {
                let kc = LOWPREC_KC.min(k - pc);
                let k_pairs = kc.div_ceil(2);
                pack_lowprec_a_panels(a_bits, ic, pc, mc, kc, &mut pa.0);
                pack_lowprec_b_panels(b_bits, pc, jc, kc, nc, &mut pb.0);

                // SAFETY: `tile.0` is a 64-byte-aligned contiguous 32x32 f32 buffer (`row_bytes = 128`),
                // and `pa`/`pb` contain one initialized 32-lane panel of `k_pairs * 64` u16 elements.
                let ok = unsafe {
                    kernel(
                        pa.0.as_ptr().cast::<u16>(),
                        pb.0.as_ptr().cast::<u16>(),
                        tile.0.as_mut_ptr().cast::<f32>(),
                        k_pairs,
                        nc,
                        128,
                        mc,
                        usize::from(pc != 0),
                        1.0_f32,
                    )
                };

                if ok == 0 {
                    if !wrote_output && pc == 0 {
                        return false;
                    }

                    let mut tile_view =
                        MatrixViewMut::from_row_major(tile.0.as_flattened_mut(), 32, 32)
                            .expect("32x32 tile layout");
                    let tile_sub = tile_view.slice_mut(0..mc, 0..nc).expect("subtile bounds");

                    crate::lowprec::subblock_portable(
                        is_bf16,
                        a_bits,
                        b_bits,
                        tile_sub,
                        ic,
                        jc,
                        pc,
                        mc,
                        nc,
                        kc,
                        if pc == 0 { Accum::Replace } else { Accum::Add },
                        1.0_f32,
                    );
                }
            }

            for r in 0..mc {
                for j in 0..nc {
                    let val = alpha * tile.0[r][j];

                    match accum {
                        Accum::Replace => c[(ic + r, jc + j)] = val,
                        Accum::Add => c[(ic + r, jc + j)] += val,
                    }
                }
            }

            wrote_output = true;
        }
    }

    true
}

/// Safe entry point dispatching FP16/BF16 widening GEMM to Apple Silicon SME2 `FMOPA`/`BFMOPA`.
/// Returns `true` if the SME2 kernel completed the product, or `false` if unavailable or declined.
pub(in crate::native) fn lowprec_gemm_sme2(
    is_bf16: bool,
    a_bits: MatrixView<'_, u16>,
    b_bits: MatrixView<'_, u16>,
    c: MatrixViewMut<'_, f32>,
    accum: Accum,
    alpha: f32,
) -> bool {
    if !alpha.is_finite() {
        return false;
    }

    let available = if is_bf16 {
        bf16_fmopa_available()
    } else {
        fp16_fmopa_available()
    };

    if !available {
        return false;
    }

    let kernel: LowPrecKernelFn = if is_bf16 {
        bf16_f32_kernel
    } else {
        f16_f32_kernel
    };

    let (c_rs, c_cs) = c.strides();

    if c_cs == 1 && c_rs >= 0 {
        run_lowprec_direct(kernel, is_bf16, a_bits, b_bits, c, accum, alpha)
    } else if c_rs == 1 && c_cs >= 0 {
        run_lowprec_direct(
            kernel,
            is_bf16,
            b_bits.transpose(),
            a_bits.transpose(),
            c.into_transpose(),
            accum,
            alpha,
        )
    } else {
        run_lowprec_strided(kernel, is_bf16, a_bits, b_bits, c, accum, alpha)
    }
}

#[repr(C, align(128))]
struct AlignedI8<const N: usize>([core::mem::MaybeUninit<i8>; N]);

#[repr(C, align(128))]
struct AlignedTileI32([[i32; 32]; 32]);

const INT8_MB_PANELS: usize = 2;
const INT8_NB_PANELS: usize = 8;
const INT8_KC_QUADS: usize = 128;
const INT8_KC: usize = INT8_KC_QUADS * 4;
const INT8_MC: usize = INT8_MB_PANELS * 32;
const INT8_NC: usize = INT8_NB_PANELS * 32;

/// Pack `mc × kc` elements of `mat[ic..ic+mc, pc..pc+kc]` into `ceil(mc/32)` SME2 4-way
/// widening INT8 panels (each `k_quads * 128` `i8` elements, zero-padded to 32 rows and 4-aligned `kc`).
fn pack_i8_panels(
    mat: MatrixView<'_, i8>,
    ic: usize,
    pc: usize,
    mc: usize,
    kc: usize,
    out: &mut [core::mem::MaybeUninit<i8>],
) {
    use core::arch::aarch64::*;

    let k_quads = kc.div_ceil(4);
    let row_panels = mc.div_ceil(32);
    let (rs_raw, cs_raw) = mat.strides();

    if cs_raw == 1 && rs_raw >= 0 {
        let rs = rs_raw as usize;
        let full_quads = kc / 4;
        let full_quads_4 = full_quads & !3;
        let base_ptr = mat.as_ptr();
        let dst_base = out.as_mut_ptr().cast::<i8>();

        for rp in 0..row_panels {
            let r_base = ic + rp * 32;
            let mr = (mc - rp * 32).min(32);
            let mr_4 = mr & !3;
            let panel_base = rp * k_quads * 128;

            // SAFETY: `mat` has unit column stride and non-negative row stride `rs`, with
            // `(r_base + r, pc + k)` strictly in bounds for `r < mr` and `k < kc`. Every
            // `full_quads_4` step reads 4 contiguous `u32` (16 `i8`) quads within `kc`.
            unsafe {
                let mut rb = 0usize;

                while rb < mr_4 {
                    let row0 = base_ptr.add((r_base + rb) * rs + pc);
                    let row1 = base_ptr.add((r_base + rb + 1) * rs + pc);
                    let row2 = base_ptr.add((r_base + rb + 2) * rs + pc);
                    let row3 = base_ptr.add((r_base + rb + 3) * rs + pc);

                    let mut kq = 0usize;

                    while kq < full_quads_4 {
                        let off = 4 * kq;
                        let v0 = vld1q_u32(row0.add(off).cast::<u32>());
                        let v1 = vld1q_u32(row1.add(off).cast::<u32>());
                        let v2 = vld1q_u32(row2.add(off).cast::<u32>());
                        let v3 = vld1q_u32(row3.add(off).cast::<u32>());

                        let t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
                        let t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
                        let t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
                        let t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

                        let c0 = vreinterpretq_u32_u64(vzip1q_u64(t0, t2));
                        let c1 = vreinterpretq_u32_u64(vzip1q_u64(t1, t3));
                        let c2 = vreinterpretq_u32_u64(vzip2q_u64(t0, t2));
                        let c3 = vreinterpretq_u32_u64(vzip2q_u64(t1, t3));

                        let dst = dst_base.add(panel_base + kq * 128 + 4 * rb);
                        vst1q_u32(dst.cast::<u32>(), c0);
                        vst1q_u32(dst.add(128).cast::<u32>(), c1);
                        vst1q_u32(dst.add(256).cast::<u32>(), c2);
                        vst1q_u32(dst.add(384).cast::<u32>(), c3);

                        kq += 4;
                    }

                    while kq < k_quads {
                        let off = 4 * kq;
                        let rem = (kc - off).min(4);
                        let dst = dst_base.add(panel_base + kq * 128 + 4 * rb);

                        for (lane, row_p) in [row0, row1, row2, row3].into_iter().enumerate() {
                            for t in 0..4 {
                                dst.add(4 * lane + t).write(if t < rem {
                                    row_p.add(off + t).read()
                                } else {
                                    0
                                });
                            }
                        }

                        kq += 1;
                    }

                    rb += 4;
                }

                for kq in 0..k_quads {
                    let off = 4 * kq;
                    let rem = (kc - off).min(4);
                    let dst = dst_base.add(panel_base + kq * 128);

                    for r in mr_4..mr {
                        let row_p = base_ptr.add((r_base + r) * rs + pc);

                        for t in 0..4 {
                            dst.add(4 * r + t).write(if t < rem {
                                row_p.add(off + t).read()
                            } else {
                                0
                            });
                        }
                    }

                    if mr < 32 {
                        core::ptr::write_bytes(dst.add(4 * mr), 0, 128 - 4 * mr);
                    }
                }
            }
        }

        return;
    }

    if rs_raw == 1 && cs_raw >= 0 {
        let cs = cs_raw as usize;
        let base_ptr = mat.as_ptr();
        let dst_base = out.as_mut_ptr().cast::<i8>();

        for rp in 0..row_panels {
            let r_base = ic + rp * 32;
            let mr = (mc - rp * 32).min(32);
            let mr_16 = mr & !15;
            let panel_base = rp * k_quads * 128;

            // SAFETY: `mat` has unit row stride and non-negative column stride `cs`, with
            // `(r_base + r, pc + k)` strictly in bounds for `r < mr` and `k < kc`.
            unsafe {
                let zeros = vdupq_n_s8(0);

                for kq in 0..k_quads {
                    let off = 4 * kq;
                    let rem = (kc - off).min(4);
                    let k0 = pc + off;
                    let src0 = base_ptr.add(r_base + k0 * cs);
                    let src1 = if rem > 1 { src0.add(cs) } else { src0 };
                    let src2 = if rem > 2 { src0.add(2 * cs) } else { src0 };
                    let src3 = if rem > 3 { src0.add(3 * cs) } else { src0 };
                    let dst = dst_base.add(panel_base + kq * 128);

                    let mut r = 0usize;

                    while r < mr_16 {
                        let c0 = vld1q_s8(src0.add(r));
                        let c1 = if rem > 1 {
                            vld1q_s8(src1.add(r))
                        } else {
                            zeros
                        };
                        let c2 = if rem > 2 {
                            vld1q_s8(src2.add(r))
                        } else {
                            zeros
                        };
                        let c3 = if rem > 3 {
                            vld1q_s8(src3.add(r))
                        } else {
                            zeros
                        };

                        let z01_lo = vreinterpretq_s16_s8(vzip1q_s8(c0, c1));
                        let z01_hi = vreinterpretq_s16_s8(vzip2q_s8(c0, c1));
                        let z23_lo = vreinterpretq_s16_s8(vzip1q_s8(c2, c3));
                        let z23_hi = vreinterpretq_s16_s8(vzip2q_s8(c2, c3));

                        let q0 = vreinterpretq_s8_s16(vzip1q_s16(z01_lo, z23_lo));
                        let q1 = vreinterpretq_s8_s16(vzip2q_s16(z01_lo, z23_lo));
                        let q2 = vreinterpretq_s8_s16(vzip1q_s16(z01_hi, z23_hi));
                        let q3 = vreinterpretq_s8_s16(vzip2q_s16(z01_hi, z23_hi));

                        vst1q_s8(dst.add(4 * r), q0);
                        vst1q_s8(dst.add(4 * r + 16), q1);
                        vst1q_s8(dst.add(4 * r + 32), q2);
                        vst1q_s8(dst.add(4 * r + 48), q3);

                        r += 16;
                    }

                    while r < mr {
                        dst.add(4 * r).write(src0.add(r).read());
                        dst.add(4 * r + 1)
                            .write(if rem > 1 { src1.add(r).read() } else { 0 });
                        dst.add(4 * r + 2)
                            .write(if rem > 2 { src2.add(r).read() } else { 0 });
                        dst.add(4 * r + 3)
                            .write(if rem > 3 { src3.add(r).read() } else { 0 });
                        r += 1;
                    }

                    if mr < 32 {
                        core::ptr::write_bytes(dst.add(4 * mr), 0, 128 - 4 * mr);
                    }
                }
            }
        }

        return;
    }

    for rp in 0..row_panels {
        let r_base = ic + rp * 32;
        let mr = (mc - rp * 32).min(32);
        let panel_base = rp * k_quads * 128;

        for kq in 0..k_quads {
            let off = 4 * kq;
            let rem = (kc - off).min(4);
            let k0 = pc + off;
            let dst = panel_base + kq * 128;

            for r in 0..mr {
                for t in 0..4 {
                    out[dst + 4 * r + t].write(if t < rem {
                        mat[(r_base + r, k0 + t)]
                    } else {
                        0
                    });
                }
            }

            if mr < 32 {
                for slot in &mut out[dst + 4 * mr..dst + 128] {
                    slot.write(0);
                }
            }
        }
    }
}

fn run_i8_direct(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
) -> bool {
    let (m, k) = a.shape();
    let n = b.ncols();
    let c_rs = c.strides().0 as usize;

    let Some(c_row_bytes) = c_rs.checked_mul(core::mem::size_of::<i32>()) else {
        return false;
    };

    let mut pa =
        AlignedI8([core::mem::MaybeUninit::uninit(); INT8_MB_PANELS * INT8_KC_QUADS * 128]);
    let mut pb =
        AlignedI8([core::mem::MaybeUninit::uninit(); INT8_NB_PANELS * INT8_KC_QUADS * 128]);
    let mut wrote_output = false;

    for pc in (0..k).step_by(INT8_KC) {
        let kc = INT8_KC.min(k - pc);
        let k_quads = kc.div_ceil(4);
        let block_accum = if accum == Accum::Add || pc != 0 {
            Accum::Add
        } else {
            Accum::Replace
        };

        for jc in (0..n).step_by(INT8_NC) {
            let nc = INT8_NC.min(n - jc);
            pack_i8_panels(b.transpose(), jc, pc, nc, kc, &mut pb.0);

            for ic in (0..m).step_by(INT8_MC) {
                let mc = INT8_MC.min(m - ic);
                pack_i8_panels(a, ic, pc, mc, kc, &mut pa.0);

                // SAFETY: `c` has unit column stride and non-negative row stride `c_rs`, so
                // `(ic, jc)` lies inside `c` and `mc × nc` logical elements are exclusively
                // writable. `pa` and `pb` hold initialized `ceil(mc/32)` and `ceil(nc/32)`
                // panels of `k_quads * 128` i8 elements each.
                let ok = unsafe {
                    i8_i32_kernel(
                        pa.0.as_ptr().cast::<i8>(),
                        pb.0.as_ptr().cast::<i8>(),
                        c.as_mut_ptr().add(ic * c_rs + jc),
                        k_quads,
                        nc,
                        c_row_bytes,
                        mc,
                        usize::from(block_accum == Accum::Add),
                    )
                };

                if ok == 0 {
                    if !wrote_output {
                        return false;
                    }

                    crate::int8::subblock_i8_portable(
                        a,
                        b,
                        c.reborrow(),
                        ic,
                        jc,
                        pc,
                        mc,
                        nc,
                        kc,
                        block_accum,
                    );
                }

                wrote_output = true;
            }
        }
    }

    true
}

fn run_i8_strided(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    mut c: MatrixViewMut<'_, i32>,
    accum: Accum,
) -> bool {
    let (m, k) = a.shape();
    let n = b.ncols();

    let mut pa = AlignedI8([core::mem::MaybeUninit::uninit(); INT8_KC_QUADS * 128]);
    let mut pb = AlignedI8([core::mem::MaybeUninit::uninit(); INT8_KC_QUADS * 128]);
    let mut tile = AlignedTileI32([[0i32; 32]; 32]);
    let mut wrote_output = false;

    for ic in (0..m).step_by(32) {
        let mc = (m - ic).min(32);

        for jc in (0..n).step_by(32) {
            let nc = (n - jc).min(32);

            for pc in (0..k).step_by(INT8_KC) {
                let kc = INT8_KC.min(k - pc);
                let k_quads = kc.div_ceil(4);
                pack_i8_panels(a, ic, pc, mc, kc, &mut pa.0);
                pack_i8_panels(b.transpose(), jc, pc, nc, kc, &mut pb.0);

                // SAFETY: `tile.0` is a 128-byte-aligned contiguous 32x32 i32 buffer (`row_bytes = 128`),
                // and `pa`/`pb` hold one initialized 32-lane panel of `k_quads * 128` i8 elements.
                let ok = unsafe {
                    i8_i32_kernel(
                        pa.0.as_ptr().cast::<i8>(),
                        pb.0.as_ptr().cast::<i8>(),
                        tile.0.as_mut_ptr().cast::<i32>(),
                        k_quads,
                        nc,
                        128,
                        mc,
                        usize::from(pc != 0),
                    )
                };

                if ok == 0 {
                    if !wrote_output && pc == 0 {
                        return false;
                    }

                    if let Ok(mut tile_view) =
                        MatrixViewMut::from_row_major(tile.0.as_flattened_mut(), 32, 32)
                        && let Ok(tile_sub) = tile_view.slice_mut(0..mc, 0..nc)
                    {
                        crate::int8::subblock_i8_portable(
                            a,
                            b,
                            tile_sub,
                            ic,
                            jc,
                            pc,
                            mc,
                            nc,
                            kc,
                            if pc == 0 { Accum::Replace } else { Accum::Add },
                        );
                    }
                }
            }

            for r in 0..mc {
                for j in 0..nc {
                    let val = tile.0[r][j];

                    match accum {
                        Accum::Replace => c[(ic + r, jc + j)] = val,
                        Accum::Add => c[(ic + r, jc + j)] = c[(ic + r, jc + j)].wrapping_add(val),
                    }
                }
            }

            wrote_output = true;
        }
    }

    true
}

/// Safe entry point dispatching signed `INT8 × INT8 -> INT32` GEMM to Apple Silicon SME2 `SMOPA`.
/// Returns `true` if the SME2 kernel completed the product, or `false` if unavailable or declined.
pub(in crate::native) fn i8_gemm_sme2(
    a: MatrixView<'_, i8>,
    b: MatrixView<'_, i8>,
    c: MatrixViewMut<'_, i32>,
    accum: Accum,
) -> bool {
    if !i8_smopa_available() {
        return false;
    }

    let (c_rs, c_cs) = c.strides();

    if c_cs == 1 && c_rs >= 0 {
        run_i8_direct(a, b, c, accum)
    } else if c_rs == 1 && c_cs >= 0 {
        run_i8_direct(b.transpose(), a.transpose(), c.into_transpose(), accum)
    } else {
        run_i8_strided(a, b, c, accum)
    }
}

#[cfg(test)]
mod tests {
    use super::{SourceA, SourceB};

    macro_rules! check {
        ($name:ident,$ty:ty,$mr:literal,$nr:literal,$kernel:ident,$double:literal) => {
            #[test]
            fn $name() {
                fn one<const CAP: usize>() {
                    let k = CAP;
                    let a: Vec<$ty> = (0..k * $mr).map(|i| (i % 29) as $ty / 17.0 - 0.5).collect();
                    let b: Vec<$ty> = (0..k * $nr).map(|i| (i % 31) as $ty / 19.0 - 0.5).collect();
                    let mut c = vec![123456.0 as $ty; $mr * $nr + 2];
                    // SAFETY: complete packed panels and a full writable tile.
                    assert_eq!(
                        unsafe {
                            super::$kernel(
                                a.as_ptr(),
                                b.as_ptr(),
                                c[1..].as_mut_ptr(),
                                k,
                                $nr,
                                128,
                                $mr,
                                2,
                            )
                        },
                        1
                    );
                    assert_eq!(c[0], 123456.0);
                    assert_eq!(c[$mr * $nr + 1], 123456.0);
                    for r in 0..$mr {
                        for j in 0..$nr {
                            let mut expected = 0.0f64;
                            let mut magnitude = 0.0f64;
                            for p in 0..k {
                                let term = a[p * $mr + r] as f64 * b[p * $nr + j] as f64;
                                expected += term;
                                magnitude += term.abs();
                            }
                            let bound = 8.0 * <$ty>::EPSILON as f64 * k.max(1) as f64 * magnitude;
                            assert!((c[1 + r * $nr + j] as f64 - expected).abs() <= bound);
                        }
                    }
                }

                if !super::available($double) {
                    return;
                }

                one::<0>();
                one::<1>();
                one::<31>();
                one::<129>();
                one::<257>();

                let k = 3;
                let a: Vec<$ty> = (0..5 * $mr).map(|i| i as $ty * 0.125).collect();
                let mut b = vec![0.0 as $ty; 4 * 5 * $nr];
                for panel in 0..3 {
                    for p in 0..k {
                        for col in 0..$nr {
                            b[(panel * k + p) * $nr + col] = (panel + p + col + 1) as $ty * 0.25;
                        }
                    }
                }
                let mut c = vec![123456.0 as $ty; 4 * $mr * $nr + 2];
                let aa: &[[$ty; $mr]; 5] = a.as_chunks::<$mr>().0.try_into().unwrap();
                let bb: &[[[$ty; $nr]; 5]; 4] = b
                    .as_chunks::<$nr>()
                    .0
                    .as_chunks::<5>()
                    .0
                    .try_into()
                    .unwrap();
                {
                    let cc: &mut [[[$ty; $nr]; $mr]; 4] = c[1..1 + 4 * $mr * $nr]
                        .as_chunks_mut::<$nr>()
                        .0
                        .as_chunks_mut::<$mr>()
                        .0
                        .try_into()
                        .unwrap();
                    // SAFETY: full typed arrays, k<=5 and panel count<=4.
                    assert_eq!(
                        unsafe {
                            super::$kernel(
                                aa.as_ptr().cast(),
                                bb.as_ptr().cast(),
                                cc.as_mut_ptr().cast(),
                                k,
                                0,
                                128,
                                $mr,
                                2,
                            )
                        },
                        1
                    );
                    assert!(cc.iter().flatten().flatten().all(|&x| x == 123456.0));
                    assert_eq!(
                        unsafe {
                            super::$kernel(
                                aa.as_ptr().cast(),
                                bb.as_ptr().cast(),
                                cc.as_mut_ptr().cast(),
                                k,
                                3 * $nr,
                                128,
                                $mr,
                                2,
                            )
                        },
                        1
                    );
                }
                for panel in 0..3 {
                    for row in 0..$mr {
                        for col in 0..$nr {
                            let expected: $ty = (0..k)
                                .map(|p| a[p * $mr + row] * b[(panel * k + p) * $nr + col])
                                .sum();
                            assert_eq!(c[1 + (panel * $mr + row) * $nr + col], expected);
                        }
                    }
                }
                assert_eq!(c[0], 123456.0);
                assert!(c[1 + 3 * $mr * $nr..].iter().all(|&x| x == 123456.0));
            }
        };
    }
    check!(f32_panels_and_canaries, f32, 32, 32, f32_kernel, false);
    check!(f64_panels_and_canaries, f64, 32, 16, f64_kernel, true);

    macro_rules! direct {
        ($name:ident, $ty:ty, $nr:literal, $kernel:ident, $double:literal) => {
            #[test]
            fn $name() {
                if !super::available($double) {
                    return;
                }
                let a = core::array::from_fn::<_, 5, _>(|p| {
                    core::array::from_fn::<_, 32, _>(|r| (p + r + 1) as $ty * 0.125)
                });
                let mut b = [[[0.0 as $ty; $nr]; 5]; 3];
                let flat = b.as_flattened_mut();
                for panel in 0..3 {
                    for p in 0..3 {
                        for j in 0..$nr {
                            flat[panel * 3 + p][j] = (panel * $nr + j + p + 1) as $ty * 0.25;
                        }
                    }
                }
                for m in [0, 1, 7, 8, 15, 16, 17, 31, 32] {
                    for n in [
                        0,
                        1,
                        $nr / 2 - 1,
                        $nr / 2,
                        $nr / 2 + 1,
                        $nr - 1,
                        $nr,
                        $nr + 1,
                        2 * $nr + 1,
                    ] {
                        let ld = n + 7;
                        let mut c = vec![123456.0 as $ty; 33 * ld + 2];
                        for accumulate in [false, true] {
                            // SAFETY: k=3<=5; at most 3 packed B panels;
                            // selected m-by-n output is writable, with row
                            // padding. Existing logical C is initialized for beta=1.
                            assert_eq!(
                                unsafe {
                                    super::$kernel(
                                        a.as_ptr().cast(),
                                        b.as_ptr().cast(),
                                        c[1..].as_mut_ptr(),
                                        3,
                                        n,
                                        ld * core::mem::size_of::<$ty>(),
                                        m,
                                        usize::from(accumulate),
                                    )
                                },
                                1
                            );
                            for (index, &value) in c.iter().enumerate() {
                                let logical =
                                    index > 0 && index - 1 < m * ld && (index - 1) % ld < n;
                                if logical {
                                    let r = (index - 1) / ld;
                                    let j = (index - 1) % ld;
                                    let expected: $ty =
                                        (0..3).map(|p| a[p][r] * (j + p + 1) as $ty * 0.25).sum();
                                    assert_eq!(
                                        value,
                                        expected * if accumulate { 2.0 } else { 1.0 }
                                    );
                                } else {
                                    assert_eq!(value, 123456.0);
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    direct!(
        f32_masked_direct_output_and_accumulation,
        f32,
        32,
        f32_kernel,
        false
    );
    direct!(
        f64_masked_direct_output_and_accumulation,
        f64,
        16,
        f64_kernel,
        true
    );

    macro_rules! source_a {
        ($name:ident, $ty:ty, $nr:literal, $kernel:ident, $double:literal) => {
            #[test]
            fn $name() {
                if !super::available($double) {
                    return;
                }
                for m in [1usize, 3, 8, 16, 17, 31, 32, 33, 65, 67, 128] {
                    for k in [0usize, 1, 7, 8, 15, 16, 17, 31, 33, 129, 257] {
                        for (broadcast, cs, alpha) in [
                            (false, 1, 1.0),
                            (true, 1, 1.0),
                            (false, 3, 1.0),
                            (true, 3, 1.0),
                            (false, 1, -0.75),
                            (false, 3, 1.125),
                            (true, 3, -1.0),
                        ] {
                            let lda = if broadcast { 0 } else { k * cs + 7 };
                            let length = if k == 0 {
                                0
                            } else {
                                (m - 1) * lda + k.saturating_sub(1) * cs + 1
                            };
                            let mut a = vec![<$ty>::NAN; length];
                            for r in 0..m {
                                for p in 0..k {
                                    a[r * lda + p * cs] = ((r + p) % 19) as $ty * 0.125 - 1.0;
                                }
                            }
                            let n = $nr + 3;
                            let ldb = n + 5;
                            let mut b = vec![<$ty>::NAN; k * ldb];
                            for p in 0..k {
                                for j in 0..n {
                                    b[p * ldb + j] = ((p + j) % 23) as $ty * 0.125 - 1.0;
                                }
                            }
                            let count = m.div_ceil(32) * k * 32;
                            let mut packed = vec![123456.0 as $ty; count + 2];
                            let descriptor = SourceA {
                                source: a.as_ptr(),
                                row_bytes: lda * core::mem::size_of::<$ty>(),
                                packed: packed[1..].as_mut_ptr(),
                                rows: m,
                                column_stride: cs,
                                alpha,
                            };
                            let ldc = n + 7;
                            let mut c = vec![123456.0 as $ty; m * ldc + 2];
                            for accumulate in [false, true] {
                                // SAFETY: descriptor selects only the m-by-k A
                                // rectangle and private ceil(m/32)*k*32 scratch;
                                // direct B/C masks exclude all padding and tails.
                                assert_eq!(
                                    unsafe {
                                        super::$kernel(
                                            (&descriptor as *const SourceA<$ty>).cast(),
                                            b.as_ptr(),
                                            c[1..].as_mut_ptr(),
                                            k,
                                            n,
                                            ldc * core::mem::size_of::<$ty>(),
                                            m,
                                            8 | 4
                                                | (ldb * core::mem::size_of::<$ty>() * 64)
                                                | usize::from(accumulate),
                                        )
                                    },
                                    1
                                );
                                for (i, &actual) in c.iter().enumerate() {
                                    if i > 0 && i - 1 < m * ldc && (i - 1) % ldc < n {
                                        let r = (i - 1) / ldc;
                                        let j = (i - 1) % ldc;
                                        let expected: $ty = (0..k)
                                            .map(|p| alpha * a[r * lda + p * cs] * b[p * ldb + j])
                                            .sum();
                                        assert_eq!(
                                            actual,
                                            expected * if accumulate { 2.0 } else { 1.0 },
                                            "m={m} k={k} r={r} j={j}"
                                        );
                                    } else {
                                        assert_eq!(actual, 123456.0);
                                    }
                                }
                            }
                            assert_eq!(packed[0], 123456.0);
                            assert_eq!(packed[count + 1], 123456.0);
                            for panel in 0..m.div_ceil(32) {
                                for p in 0..k {
                                    for lane in 0..32 {
                                        let row = (panel * 32 + lane).min(m - 1);
                                        assert_eq!(
                                            packed[1 + (panel * k + p) * 32 + lane].to_bits(),
                                            (alpha * a[row * lda + p * cs]).to_bits()
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    source_a!(
        f32_source_transpose_tails_and_canaries,
        f32,
        32,
        f32_kernel,
        false
    );
    source_a!(
        f64_source_transpose_tails_and_canaries,
        f64,
        16,
        f64_kernel,
        true
    );

    macro_rules! direct_sparse {
        ($name:ident, $ty:ty, $nr:literal, $kernel:ident, $double:literal) => {
            #[test]
            fn $name() {
                if !super::available($double) {
                    return;
                }
                for m in [0usize, 1, 17, 31, 32, 33, 65] {
                    for k in [0usize, 1, 7, 16, 31, 32] {
                        for n in [0usize, 1, $nr - 1, $nr, $nr + 1, 2 * $nr + 3] {
                            let a = vec![0.25 as $ty; m.div_ceil(32) * k * 32];
                            let mut b = vec![0.0 as $ty; n.div_ceil($nr) * k * $nr];
                            for panel in 0..n.div_ceil($nr) {
                                for p in 0..k {
                                    for lane in 0..$nr {
                                        b[(panel * k + p) * $nr + lane] =
                                            ((panel * $nr + lane + p) % 23) as $ty * 0.125;
                                    }
                                }
                            }
                            let ld = 3 * n + 7;
                            let mut c = vec![123456.0 as $ty; m * ld + 2];
                            // SAFETY: complete initialized A/B panels; disjoint
                            // m*n logical output at column stride 3. Masks exclude
                            // all gap/tail cells and the surrounding canaries.
                            assert_eq!(
                                unsafe {
                                    super::$kernel(
                                        a.as_ptr(),
                                        b.as_ptr(),
                                        c[1..].as_mut_ptr(),
                                        k,
                                        n,
                                        ld * core::mem::size_of::<$ty>(),
                                        m,
                                        32,
                                    )
                                },
                                1
                            );
                            for (i, &actual) in c.iter().enumerate() {
                                if i > 0
                                    && i - 1 < m * ld
                                    && (i - 1) % ld < 3 * n
                                    && ((i - 1) % ld).is_multiple_of(3)
                                {
                                    let j = (i - 1) % ld / 3;
                                    let expected: $ty =
                                        (0..k).map(|p| 0.25 * ((j + p) % 23) as $ty * 0.125).sum();
                                    assert_eq!(actual, expected);
                                } else {
                                    assert_eq!(actual, 123456.0);
                                }
                            }
                            for invalid in [33usize, 34] {
                                let before = c.clone();
                                // SAFETY: valid buffers; unsupported flag
                                // combinations must decline before any writes.
                                assert_eq!(
                                    unsafe {
                                        super::$kernel(
                                            a.as_ptr(),
                                            b.as_ptr(),
                                            c[1..].as_mut_ptr(),
                                            k,
                                            n,
                                            ld * core::mem::size_of::<$ty>(),
                                            m,
                                            invalid,
                                        )
                                    },
                                    0
                                );
                                assert_eq!(c, before);
                            }
                        }
                    }
                }
            }
        };
    }
    direct_sparse!(
        f32_direct_sparse_masks_and_rejection,
        f32,
        32,
        f32_kernel,
        false
    );
    direct_sparse!(
        f64_direct_sparse_masks_and_rejection,
        f64,
        16,
        f64_kernel,
        true
    );

    macro_rules! streaming_scatter {
        ($name:ident, $ty:ty, $nr:literal, $kernel:ident, $double:literal) => {
            #[test]
            fn $name() {
                if !super::available($double) {
                    return;
                }
                for m in [0usize, 1, 17, 31, 32, 33, 65] {
                    for n in [0usize, 1, $nr - 1, $nr, $nr + 1, 2 * $nr + 3] {
                        let columns = n.div_ceil($nr);
                        let mut tiles = vec![<$ty>::NAN; m.div_ceil(32) * columns * 32 * $nr];
                        for r in 0..m {
                            for j in 0..n {
                                tiles[((r / 32 * columns + j / $nr) * 32 + r % 32) * $nr
                                    + j % $nr] = (r + j + 1) as $ty * 0.125;
                            }
                        }
                        for cs in [1usize, 3] {
                            let ld = n * cs + 7;
                            let mut c = vec![123456.0 as $ty; m * ld + 2];
                            for accumulate in [false, true] {
                                // SAFETY: complete source tiles and a disjoint
                                // logical m*n output; masks exclude every gap.
                                assert_eq!(
                                    unsafe {
                                        super::$kernel(
                                            tiles.as_ptr(),
                                            c[1..].as_mut_ptr(),
                                            n,
                                            ld * core::mem::size_of::<$ty>(),
                                            m,
                                            cs,
                                            usize::from(accumulate),
                                        )
                                    },
                                    1
                                );
                                for (i, &actual) in c.iter().enumerate() {
                                    if i > 0
                                        && i - 1 < m * ld
                                        && (i - 1) % ld < n * cs
                                        && ((i - 1) % ld).is_multiple_of(cs)
                                    {
                                        let r = (i - 1) / ld;
                                        let j = (i - 1) % ld / cs;
                                        assert_eq!(
                                            actual,
                                            (r + j + 1) as $ty
                                                * 0.125
                                                * if accumulate { 2.0 } else { 1.0 }
                                        );
                                    } else {
                                        assert_eq!(actual, 123456.0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    streaming_scatter!(
        f32_streaming_scatter_masks_and_accumulation,
        f32,
        32,
        f32_scatter,
        false
    );
    streaming_scatter!(
        f64_streaming_scatter_masks_and_accumulation,
        f64,
        16,
        f64_scatter,
        true
    );

    macro_rules! source_b {
        ($name:ident, $ty:ty, $nr:literal, $kernel:ident, $double:literal) => {
            #[test]
            fn $name() {
                if !super::available($double) {
                    return;
                }
                for k in [0usize, 1, 15, 16, 17, 33, 129, 257] {
                    for n in [0usize, 1, $nr - 1, $nr, $nr + 1, 2 * $nr + 3] {
                        for (broadcast, cs) in [(false, 1), (true, 1), (false, 3), (true, 3)] {
                            let ld = if broadcast { 0 } else { n * cs + 7 };
                            let mut b = vec![<$ty>::NAN; k * ld + n * cs];
                            for p in 0..k {
                                for j in 0..n {
                                    b[p * ld + j * cs] = ((p + j) % 23) as $ty * 0.125 - 1.0;
                                }
                            }
                            let count = n.div_ceil($nr) * k * $nr;
                            let mut packed = vec![123456.0 as $ty; count + 2];
                            let a = vec![0.25 as $ty; k * 32];
                            let mut c = vec![<$ty>::NAN; n.div_ceil($nr) * 32 * $nr];
                            let descriptor = SourceB {
                                source: b.as_ptr(),
                                row_bytes: ld * core::mem::size_of::<$ty>(),
                                packed: packed[1..].as_mut_ptr(),
                                column_stride: cs,
                            };
                            // SAFETY: full packed A, checked B descriptor with
                            // exactly count writable scalars, and complete C tiles.
                            assert_eq!(
                                unsafe {
                                    super::$kernel(
                                        a.as_ptr(),
                                        (&descriptor as *const SourceB<$ty>).cast(),
                                        c.as_mut_ptr(),
                                        k,
                                        n,
                                        128,
                                        32,
                                        2 | 16,
                                    )
                                },
                                1
                            );
                            assert_eq!(packed[0], 123456.0);
                            assert_eq!(packed[count + 1], 123456.0);
                            for panel in 0..n.div_ceil($nr) {
                                for p in 0..k {
                                    for lane in 0..$nr {
                                        let j = panel * $nr + lane;
                                        let expected = if j < n { b[p * ld + j * cs] } else { 0.0 };
                                        assert_eq!(
                                            packed[1 + (panel * k + p) * $nr + lane].to_bits(),
                                            expected.to_bits()
                                        );
                                    }
                                }
                            }
                            for j in 0..n {
                                let expected: $ty = (0..k).map(|p| 0.25 * b[p * ld + j * cs]).sum();
                                for r in 0..32 {
                                    assert_eq!(c[(j / $nr * 32 + r) * $nr + j % $nr], expected);
                                }
                            }
                        }
                    }
                }
            }
        };
    }
    source_b!(
        f32_source_b_panels_tails_and_canaries,
        f32,
        32,
        f32_kernel,
        false
    );
    source_b!(
        f64_source_b_panels_tails_and_canaries,
        f64,
        16,
        f64_kernel,
        true
    );

    // SAFETY: base C ABI, LR/SP and d8-d15 restored on all exits. The called
    // function receives the original four arguments and valid full panels.
    #[unsafe(naked)]
    unsafe extern "C" fn preserve_registers(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        k: usize,
    ) -> u32 {
        core::arch::naked_asm!(
            "sub sp, sp, #80", "str x30, [sp]",
            "stp d8, d9, [sp, #16]", "stp d10, d11, [sp, #32]",
            "stp d12, d13, [sp, #48]", "stp d14, d15, [sp, #64]",
            "fmov d8, #1.0", "fmov d9, #2.0", "fmov d10, #3.0", "fmov d11, #4.0",
            "fmov d12, #5.0", "fmov d13, #6.0", "fmov d14, #7.0", "fmov d15, #8.0",
            "mov x4, #32", "mov x5, #128", "mov x6, #32", "mov x7, #2", "bl {kernel}", "cbz w0, 7f",
            "fmov d0, #1.0", "fcmp d8, d0", "b.ne 7f",
            "fmov d0, #2.0", "fcmp d9, d0", "b.ne 7f",
            "fmov d0, #3.0", "fcmp d10, d0", "b.ne 7f",
            "fmov d0, #4.0", "fcmp d11, d0", "b.ne 7f",
            "fmov d0, #5.0", "fcmp d12, d0", "b.ne 7f",
            "fmov d0, #6.0", "fcmp d13, d0", "b.ne 7f",
            "fmov d0, #7.0", "fcmp d14, d0", "b.ne 7f",
            "fmov d0, #8.0", "fcmp d15, d0", "b.ne 7f",
            "mov w0, #1", "b 8f", "7:", "mov w0, #0", "8:",
            "ldp d8, d9, [sp, #16]", "ldp d10, d11, [sp, #32]",
            "ldp d12, d13, [sp, #48]", "ldp d14, d15, [sp, #64]",
            "ldr x30, [sp]", "add sp, sp, #80", "ret", kernel=sym super::f32_kernel,
        );
    }

    // SAFETY: the wrapper establishes private ZA state only around the call,
    // then disables it and restores LR/SP. It never enters streaming mode.
    #[unsafe(naked)]
    unsafe extern "C" fn reject_live_za(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        k: usize,
    ) -> u32 {
        core::arch::naked_asm!(
            ".arch_extension sme", "str x30, [sp, #-16]!", "smstart za",
            "mov x4, #32", "mov x5, #128", "mov x6, #32", "mov x7, #2", "bl {kernel}", "smstop za", "ldr x30, [sp], #16", "ret",
            kernel=sym super::f32_kernel,
        );
    }

    #[test]
    fn base_abi_registers_and_live_za_guard() {
        if !super::available(false) {
            return;
        }
        let a = [1.0f32; 32];
        let b = [2.0f32; 32];
        let mut c = vec![99.0f32; 1024];
        // SAFETY: wrappers and kernel have one complete depth-1 tile.
        assert_eq!(
            unsafe { preserve_registers(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 1) },
            1
        );
        assert!(c.iter().all(|&v| v == 2.0));
        c.fill(99.0);
        assert_eq!(
            unsafe { reject_live_za(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 1) },
            0
        );
        assert!(c.iter().all(|&v| v == 99.0));
        assert_eq!(
            unsafe { super::f32_kernel(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 1, 32, 128, 32, 2) },
            1
        );
    }

    #[test]
    fn f16_and_bf16_sme2_kernels_respect_canaries_tails_and_live_za_guard() {
        // SAFETY: preserves d8-d15 across f16_f32_kernel and confirms they are untouched.
        #[unsafe(naked)]
        unsafe extern "C" fn preserve_regs_f16(
            a: *const u16,
            b: *const u16,
            c: *mut f32,
            k_pairs: usize,
        ) -> u32 {
            core::arch::naked_asm!(
                "sub sp, sp, #80",
                "str x30, [sp]",
                "stp d8, d9, [sp, #16]",
                "stp d10, d11, [sp, #32]",
                "stp d12, d13, [sp, #48]",
                "stp d14, d15, [sp, #64]",
                "fmov d8, #1.0",
                "fmov d9, #2.0",
                "fmov d10, #3.0",
                "fmov d11, #4.0",
                "fmov d12, #5.0",
                "fmov d13, #6.0",
                "fmov d14, #7.0",
                "fmov d15, #8.0",
                "mov x4, #32",
                "mov x5, #128",
                "mov x6, #32",
                "mov x7, #0",
                "fmov s0, #2.0",
                "bl {kernel}",
                "cbz w0, 7f",
                "fmov d0, #1.0", "fcmp d8, d0", "b.ne 7f",
                "fmov d0, #2.0", "fcmp d9, d0", "b.ne 7f",
                "fmov d0, #3.0", "fcmp d10, d0", "b.ne 7f",
                "fmov d0, #4.0", "fcmp d11, d0", "b.ne 7f",
                "fmov d0, #5.0", "fcmp d12, d0", "b.ne 7f",
                "fmov d0, #6.0", "fcmp d13, d0", "b.ne 7f",
                "fmov d0, #7.0", "fcmp d14, d0", "b.ne 7f",
                "fmov d0, #8.0", "fcmp d15, d0", "b.ne 7f",
                "mov w0, #1",
                "b 8f",
                "7:",
                "mov w0, #0",
                "8:",
                "ldp d8, d9, [sp, #16]",
                "ldp d10, d11, [sp, #32]",
                "ldp d12, d13, [sp, #48]",
                "ldp d14, d15, [sp, #64]",
                "ldr x30, [sp]",
                "add sp, sp, #80",
                "ret",
                kernel = sym super::f16_f32_kernel,
            );
        }

        // SAFETY: enters ZA-only state around the kernel call to confirm immediate decline.
        #[unsafe(naked)]
        unsafe extern "C" fn reject_live_za_f16(
            a: *const u16,
            b: *const u16,
            c: *mut f32,
            k_pairs: usize,
        ) -> u32 {
            core::arch::naked_asm!(
                ".arch_extension sme",
                "str x30, [sp, #-16]!",
                "smstart za",
                "mov x4, #32",
                "mov x5, #128",
                "mov x6, #32",
                "mov x7, #0",
                "fmov s0, #1.0",
                "bl {kernel}",
                "smstop za",
                "ldr x30, [sp], #16",
                "ret",
                kernel = sym super::f16_f32_kernel,
            );
        }

        // SAFETY: enters ZA-only state around the kernel call to confirm immediate decline.
        #[unsafe(naked)]
        unsafe extern "C" fn reject_live_za_bf16(
            a: *const u16,
            b: *const u16,
            c: *mut f32,
            k_pairs: usize,
        ) -> u32 {
            core::arch::naked_asm!(
                ".arch_extension sme",
                "str x30, [sp, #-16]!",
                "smstart za",
                "mov x4, #32",
                "mov x5, #128",
                "mov x6, #32",
                "mov x7, #0",
                "fmov s0, #1.0",
                "bl {kernel}",
                "smstop za",
                "ldr x30, [sp], #16",
                "ret",
                kernel = sym super::bf16_f32_kernel,
            );
        }

        for is_bf16 in [false, true] {
            let avail = if is_bf16 {
                super::bf16_fmopa_available()
            } else {
                super::fp16_fmopa_available()
            };

            if !avail {
                continue;
            }

            let one_bits = if is_bf16 {
                crate::lowprec::f32_to_bf16_bits(1.0)
            } else {
                crate::lowprec::f32_to_f16_bits(1.0)
            };

            // Live ZA guard + register preservation test
            let a_unit = [one_bits; 64];
            let b_unit = [one_bits; 64];
            let mut c_guard = vec![777.0_f32; 32 * 32];
            if !is_bf16 {
                // SAFETY: valid depth-1 panels and writable 32x32 tile.
                let ok_regs = unsafe {
                    preserve_regs_f16(a_unit.as_ptr(), b_unit.as_ptr(), c_guard.as_mut_ptr(), 1)
                };
                assert_eq!(ok_regs, 1, "f16_f32_kernel must preserve d8-d15");
                assert!(c_guard.iter().all(|&v| v == 4.0));
                c_guard.fill(777.0);
            }
            // SAFETY: valid depth-1 panels and writable 32x32 tile.
            let ok = unsafe {
                if is_bf16 {
                    reject_live_za_bf16(a_unit.as_ptr(), b_unit.as_ptr(), c_guard.as_mut_ptr(), 1)
                } else {
                    reject_live_za_f16(a_unit.as_ptr(), b_unit.as_ptr(), c_guard.as_mut_ptr(), 1)
                }
            };
            assert_eq!(ok, 0, "live ZA state must decline without touching C");
            assert!(c_guard.iter().all(|&v| v == 777.0));

            // Masked tail + canary test over edge shapes (including m <= 16, m > 16, n <= 16, n > 16, odd k)
            let encode = if is_bf16 {
                crate::lowprec::f32_to_bf16_bits
            } else {
                crate::lowprec::f32_to_f16_bits
            };
            let decode = if is_bf16 {
                crate::lowprec::bf16_bits_to_f32
            } else {
                crate::lowprec::f16_bits_to_f32
            };
            let kernel: super::LowPrecKernelFn = if is_bf16 {
                super::bf16_f32_kernel
            } else {
                super::f16_f32_kernel
            };

            for m in [1usize, 7, 16, 17, 31, 32, 33] {
                for n in [1usize, 15, 16, 17, 31, 32, 33] {
                    for k in [1usize, 2, 3, 19] {
                        let a_raw: Vec<u16> = (0..m * k)
                            .map(|i| encode((((i * 7 + 1) % 15) as f32 - 7.0) * 0.25))
                            .collect();
                        let b_raw: Vec<u16> = (0..k * n)
                            .map(|i| encode((((i * 5 + 3) % 13) as f32 - 6.0) * 0.25))
                            .collect();
                        let a_view = super::MatrixView::from_row_major(&a_raw, m, k).unwrap();
                        let b_view = super::MatrixView::from_row_major(&b_raw, k, n).unwrap();

                        let k_pairs = k.div_ceil(2);
                        let mut pa =
                            vec![core::mem::MaybeUninit::uninit(); m.div_ceil(32) * k_pairs * 64];
                        let mut pb =
                            vec![core::mem::MaybeUninit::uninit(); n.div_ceil(32) * k_pairs * 64];
                        super::pack_lowprec_a_panels(a_view, 0, 0, m, k, &mut pa);
                        super::pack_lowprec_b_panels(b_view, 0, 0, k, n, &mut pb);

                        let ld = n + 5;
                        let canary = 123456.0_f32;
                        let mut c_buf = vec![canary; m * ld + 2];

                        for (accum, alpha) in [(0usize, 1.0_f32), (1usize, -1.5_f32)] {
                            // SAFETY: pa/pb hold complete initialized panels; c_buf[1..] holds
                            // m rows with stride ld >= n, surrounded by canaries.
                            let status = unsafe {
                                kernel(
                                    pa.as_ptr().cast::<u16>(),
                                    pb.as_ptr().cast::<u16>(),
                                    c_buf[1..].as_mut_ptr(),
                                    k_pairs,
                                    n,
                                    ld * core::mem::size_of::<f32>(),
                                    m,
                                    accum,
                                    alpha,
                                )
                            };
                            assert_eq!(status, 1);

                            for (idx, &actual) in c_buf.iter().enumerate() {
                                let logical = idx > 0 && idx - 1 < m * ld && (idx - 1) % ld < n;
                                if logical {
                                    let r = (idx - 1) / ld;
                                    let j = (idx - 1) % ld;
                                    let dot: f32 = (0..k)
                                        .map(|p| {
                                            decode(a_raw[r * k + p]) * decode(b_raw[p * n + j])
                                        })
                                        .sum();
                                    let expected =
                                        if accum == 0 { dot } else { dot + (-1.5 * dot) };
                                    assert!(
                                        (actual - expected).abs() < 1e-4,
                                        "is_bf16={is_bf16} m={m} n={n} k={k} accum={accum} ({r},{j}): actual={actual} expected={expected}"
                                    );
                                } else {
                                    assert_eq!(
                                        actual, canary,
                                        "canary corrupted at idx={idx} (m={m} n={n} ld={ld})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
