//! Apple `FEAT_SME` / `FEAT_SME2` / `FEAT_SME_F64F64` feature detection, source descriptors,
//! and naked AArch64 streaming-mode assembly microkernels.
#![deny(unsafe_op_in_unsafe_fn)]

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

pub(in crate::native) fn available(double: bool) -> bool {
    let f = FEATURES.get_or_init(|| Features {
        single: flag(c"hw.optional.arm.FEAT_SME"),
        double: flag(c"hw.optional.arm.FEAT_SME_F64F64"),
        sme2: flag(c"hw.optional.arm.FEAT_SME2"),
    });
    f.single && (!double || f.double)
}

pub(in crate::native) fn sme2_available() -> bool {
    available(true) && FEATURES.get().expect("initialized features").sme2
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
}
