//! Hardware checks for the 16-by-32 f64 kernel and compact source tails.
use super::{SourceA, sme};

#[test]
fn packed_and_source_panels_preserve_tails_and_canaries() {
    if !sme::sme2_available() {
        return;
    }
    for m in [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, 65, 67] {
        for k in [0usize, 1, 7, 16, 17, 31, 32, 33, 129, 257] {
            for n in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 67] {
                for (broadcast, cs) in [(false, 1), (false, 3), (true, 3)] {
                    let ars = if broadcast { 0 } else { k * cs + 5 };
                    let brs = n + 7;
                    let crs = n + 11;
                    let mut a = vec![f64::NAN; m * ars + k * cs + 1];
                    let mut b = vec![f64::NAN; k * brs + n + 1];
                    for r in 0..m {
                        for p in 0..k {
                            a[r * ars + p * cs] = ((r * 3 + p) % 19) as f64 * 0.125 - 1.0;
                        }
                    }
                    for p in 0..k {
                        for j in 0..n {
                            b[p * brs + j] = ((p + j * 3) % 23) as f64 * 0.125 - 1.0;
                        }
                    }
                    let expected: Vec<_> = (0..m)
                        .flat_map(|r| {
                            let a = &a;
                            let b = &b;
                            (0..n).map(move |j| {
                                (0..k)
                                    .map(|p| a[r * ars + p * cs] * b[p * brs + j])
                                    .sum::<f64>()
                            })
                        })
                        .collect();
                    for (source, alpha) in [(false, 1.0), (true, 1.0), (true, -0.75)] {
                        let mut pa = vec![123456.0; m.div_ceil(16) * k * 16 + 2];
                        let mut pb = vec![0.0; n.div_ceil(32) * k * 32];
                        if !source {
                            for r in (0..m).step_by(16) {
                                for p in 0..k {
                                    for lane in 0..16 {
                                        pa[1 + (r / 16 * k + p) * 16 + lane] =
                                            a[(r + lane).min(m - 1) * ars + p * cs];
                                    }
                                }
                            }
                        }
                        for j in (0..n).step_by(32) {
                            for p in 0..k {
                                for lane in 0..32 {
                                    pb[(j / 32 * k + p) * 32 + lane] =
                                        b[p * brs + (j + lane).min(n - 1)];
                                }
                            }
                        }
                        let descriptor = SourceA {
                            source: a.as_ptr(),
                            row_bytes: ars * 8,
                            packed: pa[1..].as_mut_ptr(),
                            rows: m,
                            column_stride: cs,
                            alpha,
                        };
                        let a_pointer = if source {
                            (&descriptor as *const SourceA<f64>).cast()
                        } else {
                            pa[1..].as_ptr()
                        };
                        for direct_b in [false, true] {
                            let mut c = vec![123456.0; m * crs + 2];
                            for accumulate in [false, true] {
                                let flags = (usize::from(source) * 8)
                                    | if direct_b { 4 | (brs * 8 * 64) } else { 0 }
                                    | usize::from(accumulate);
                                // SAFETY: complete packed panels or a checked
                                // source descriptor; direct B/C select only their
                                // logical rectangles. Surrounding gaps stay private.
                                let ok = unsafe {
                                    sme::f64_wide_kernel(
                                        a_pointer,
                                        if direct_b { b.as_ptr() } else { pb.as_ptr() },
                                        c[1..].as_mut_ptr(),
                                        k,
                                        n,
                                        crs * 8,
                                        m,
                                        flags,
                                    )
                                };
                                assert_eq!(ok, 1);
                                for (i, &value) in c.iter().enumerate() {
                                    if i > 0 && i - 1 < m * crs && (i - 1) % crs < n {
                                        let r = (i - 1) / crs;
                                        let j = (i - 1) % crs;
                                        assert_eq!(
                                            value,
                                            alpha
                                                * expected[r * n + j]
                                                * if accumulate { 2.0 } else { 1.0 }
                                        );
                                    } else {
                                        assert_eq!(value, 123456.0);
                                    }
                                }
                            }
                        }
                        if source && m > 0 && n > 0 {
                            let mut at = 1;
                            for r in (0..m).step_by(16) {
                                let actual = 16.min(m - r);
                                let lanes = if actual <= 8 { 8 } else { 16 };
                                for p in 0..k {
                                    for lane in 0..lanes {
                                        let expected =
                                            alpha * a[(r + lane.min(actual - 1)) * ars + p * cs];
                                        assert_eq!(pa[at].to_bits(), expected.to_bits());
                                        at += 1;
                                    }
                                }
                            }
                            assert!(pa[at..].iter().all(|&v| v == 123456.0));
                        }
                        assert_eq!(pa[0], 123456.0);
                    }
                }
            }
        }
    }
}

#[test]
fn source_packing_preserves_arbitrary_scalar_bits() {
    if !sme::sme2_available() {
        return;
    }
    let bits = [
        0,
        1,
        1 << 63,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_1234_5678,
        0x3ff0_0000_0000_0001,
    ];
    for m in [1usize, 3, 8, 9, 16, 17, 33] {
        for k in [1usize, 7, 17] {
            for cs in [1usize, 3] {
                let rs = k * cs + 5;
                let mut a = vec![f64::NAN; m * rs];
                for r in 0..m {
                    for p in 0..k {
                        a[r * rs + p * cs] = f64::from_bits(bits[(r + p) % bits.len()]);
                    }
                }
                let mut pa = vec![123456.0; m.div_ceil(16) * k * 16 + 2];
                let b = vec![0.0; k * 32];
                let mut c = vec![0.0; m * 32];
                let descriptor = SourceA {
                    source: a.as_ptr(),
                    row_bytes: rs * 8,
                    packed: pa[1..].as_mut_ptr(),
                    rows: m,
                    column_stride: cs,
                    alpha: 1.0,
                };
                // SAFETY: valid source rectangle, bounded private packing, full B/C rows.
                assert_eq!(
                    unsafe {
                        sme::f64_wide_kernel(
                            (&descriptor as *const SourceA<f64>).cast(),
                            b.as_ptr(),
                            c.as_mut_ptr(),
                            k,
                            32,
                            256,
                            m,
                            8,
                        )
                    },
                    1
                );
                let mut at = 1;
                for r in (0..m).step_by(16) {
                    let actual = 16.min(m - r);
                    let lanes = if actual <= 8 { 8 } else { 16 };
                    for p in 0..k {
                        for lane in 0..lanes {
                            assert_eq!(
                                pa[at].to_bits(),
                                a[(r + lane.min(actual - 1)) * rs + p * cs].to_bits()
                            );
                            at += 1;
                        }
                    }
                }
                assert_eq!(pa[0], 123456.0);
                assert!(pa[at..].iter().all(|&v| v == 123456.0));
            }
        }
    }
}

#[test]
fn unsupported_layout_flags_decline_before_writes() {
    if !sme::sme2_available() {
        return;
    }
    let mut c = [123456.0; 16 * 32];
    for flags in [2usize, 16, 32, 34, 48] {
        // SAFETY: the unsupported layout is rejected before pointer dereference;
        // dangling inputs prove that the guard does not attempt to read panels.
        assert_eq!(
            unsafe {
                sme::f64_wide_kernel(
                    core::ptr::dangling(),
                    core::ptr::dangling(),
                    c.as_mut_ptr(),
                    32,
                    32,
                    256,
                    16,
                    flags,
                )
            },
            0
        );
        assert!(c.iter().all(|&v| v == 123456.0));
    }
}

// SAFETY: base C ABI; caller state saved/restored around deliberate register
// patterns. Full packed panels are passed to the checked wide-kernel symbol.
#[unsafe(naked)]
unsafe extern "C" fn preserved_registers(
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    k: usize,
) -> u32 {
    core::arch::naked_asm!(
        ".arch_extension sme",
        "sub sp, sp, #128", "str x30, [sp]", "str x18, [sp, #8]",
        "stp d8, d9, [sp, #16]", "stp d10, d11, [sp, #32]",
        "stp d12, d13, [sp, #48]", "stp d14, d15, [sp, #64]",
        "stp x19, x20, [sp, #80]", "stp x21, x22, [sp, #96]", "stp x23, x24, [sp, #112]",
        "fmov d8, #1.0", "fmov d9, #2.0", "fmov d10, #3.0", "fmov d11, #4.0",
        "fmov d12, #5.0", "fmov d13, #6.0", "fmov d14, #7.0", "fmov d15, #8.0",
        "mov x19, #19", "mov x20, #20", "mov x21, #21", "mov x22, #22", "mov x23, #23", "mov x24, #24",
        "mov x4, #32", "mov x5, #256", "mov x6, #16", "mov x7, #0", "bl {kernel}",
        "cbz w0, 7f", "mrs x9, SVCR", "cbnz x9, 7f",
        "ldr x9, [sp, #8]", "cmp x18, x9", "b.ne 7f",
        "cmp x19, #19", "b.ne 7f", "cmp x20, #20", "b.ne 7f",
        "cmp x21, #21", "b.ne 7f", "cmp x22, #22", "b.ne 7f",
        "cmp x23, #23", "b.ne 7f", "cmp x24, #24", "b.ne 7f",
        "fmov d0, #1.0", "fcmp d8, d0", "b.ne 7f", "fmov d0, #2.0", "fcmp d9, d0", "b.ne 7f",
        "fmov d0, #3.0", "fcmp d10, d0", "b.ne 7f", "fmov d0, #4.0", "fcmp d11, d0", "b.ne 7f",
        "fmov d0, #5.0", "fcmp d12, d0", "b.ne 7f", "fmov d0, #6.0", "fcmp d13, d0", "b.ne 7f",
        "fmov d0, #7.0", "fcmp d14, d0", "b.ne 7f", "fmov d0, #8.0", "fcmp d15, d0", "b.ne 7f",
        "mov w0, #1", "b 8f", "7:", "smstop", "mov w0, #0", "8:",
        "ldp d8, d9, [sp, #16]", "ldp d10, d11, [sp, #32]",
        "ldp d12, d13, [sp, #48]", "ldp d14, d15, [sp, #64]",
        "ldp x19, x20, [sp, #80]", "ldp x21, x22, [sp, #96]", "ldp x23, x24, [sp, #112]",
        "ldr x30, [sp]", "add sp, sp, #128", "ret",
        kernel = sym super::sme::f64_wide_kernel,
    );
}

// SAFETY: changes only private ZA state, saves LR/SP, and leaves SM disabled.
#[unsafe(naked)]
unsafe extern "C" fn live_za_declines(a: *const f64, b: *const f64, c: *mut f64, k: usize) -> u32 {
    core::arch::naked_asm!(
        ".arch_extension sme", "str x30, [sp, #-16]!", "smstart za",
        "mov x4, #32", "mov x5, #256", "mov x6, #16", "mov x7, #0", "bl {kernel}",
        "mrs x9, SVCR", "cmp x9, #2", "cset w9, eq", "smstop za",
        "cbnz w0, 7f", "mov w0, w9", "b 8f", "7:", "mov w0, #0", "8:",
        "ldr x30, [sp], #16", "ret", kernel = sym super::sme::f64_wide_kernel,
    );
}

#[test]
fn base_abi_and_live_za_guard() {
    if !sme::sme2_available() {
        return;
    }
    let a = [1.0; 16 * 16];
    let b = [2.0; 16 * 32];
    let mut c = [123456.0; 16 * 32];
    // SAFETY: full initialized packed panels and disjoint writable C.
    assert_eq!(
        unsafe { preserved_registers(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 16) },
        1
    );
    assert!(c.iter().all(|&v| v == 32.0));
    c.fill(123456.0);
    // SAFETY: the wrapper tests rejection while preserving the caller's ZA state.
    assert_eq!(
        unsafe { live_za_declines(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 16) },
        1
    );
    assert!(c.iter().all(|&v| v == 123456.0));
}

#[test]
fn streaming_source_a_preserves_tails_canaries_and_guards() {
    if !sme::sme2_available() {
        return;
    }

    // Invalid flag combinations (bit 6 without bit 3, or bit 6 with `cs != 1`) must
    // decline cleanly before writing `C`.
    let mut c_guard = [123456.0; 16 * 32];
    let a_dummy = [1.0; 16 * 16 * 3];
    let mut pa_dummy = [123456.0; 16 * 16];
    let b_dummy = [2.0; 16 * 32];

    let bad_cs_desc = SourceA {
        source: a_dummy.as_ptr(),
        row_bytes: 16 * 3 * 8,
        packed: pa_dummy.as_mut_ptr(),
        rows: 16,
        column_stride: 3,
        alpha: 1.0,
    };

    // SAFETY: bit 6 without bit 3 is rejected before reading inputs.
    assert_eq!(
        unsafe {
            sme::f64_wide_kernel(
                core::ptr::dangling(),
                core::ptr::dangling(),
                c_guard.as_mut_ptr(),
                16,
                32,
                256,
                16,
                64,
            )
        },
        0
    );

    // SAFETY: valid descriptor with `column_stride == 3` must be rejected by bit-6 guard.
    assert_eq!(
        unsafe {
            sme::f64_wide_kernel(
                (&bad_cs_desc as *const SourceA<f64>).cast(),
                b_dummy.as_ptr(),
                c_guard.as_mut_ptr(),
                16,
                32,
                256,
                16,
                8 | 64,
            )
        },
        0
    );

    assert!(c_guard.iter().all(|&v| v == 123456.0));
    assert!(pa_dummy.iter().all(|&v| v == 123456.0));

    for m in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 33, 65, 67] {
        for k in [0usize, 1, 7, 16, 17, 129, 257] {
            for n in [0usize, 1, 8, 15, 16, 31, 32, 33, 67] {
                let ars = k + 5;
                let brs = n + 7;
                let crs = n + 11;

                let mut a = vec![f64::NAN; m * ars + k + 1];
                let mut b = vec![f64::NAN; k * brs + n + 1];

                for r in 0..m {
                    for p in 0..k {
                        a[r * ars + p] = ((r * 5 + p * 3) % 19) as f64 * 0.125 - 1.0;
                    }
                }

                for p in 0..k {
                    for j in 0..n {
                        b[p * brs + j] = ((p * 2 + j * 3) % 23) as f64 * 0.125 - 1.0;
                    }
                }

                let expected: Vec<f64> = (0..m)
                    .flat_map(|r| {
                        let a = &a;
                        let b = &b;
                        (0..n).map(move |j| {
                            (0..k).map(|p| a[r * ars + p] * b[p * brs + j]).sum::<f64>()
                        })
                    })
                    .collect();

                let mut pb = vec![0.0; n.div_ceil(32) * k * 32];
                for j in (0..n).step_by(32) {
                    for p in 0..k {
                        for lane in 0..32 {
                            pb[(j / 32 * k + p) * 32 + lane] = b[p * brs + (j + lane).min(n - 1)];
                        }
                    }
                }

                for alpha in [1.0, -0.75] {
                    // Single 16-row panel buffer (`16 * k`) plus leading/trailing canaries.
                    let mut pa = vec![123456.0; k * 16 + 2];
                    let descriptor = SourceA {
                        source: a.as_ptr(),
                        row_bytes: ars * 8,
                        packed: pa[1..].as_mut_ptr(),
                        rows: m,
                        column_stride: 1,
                        alpha,
                    };

                    for direct_b in [false, true] {
                        let mut c = vec![123456.0; m * crs + 2];

                        for accumulate in [false, true] {
                            let flags = 8
                                | 64
                                | if direct_b { 4 | (brs * 8 * 64) } else { 0 }
                                | usize::from(accumulate);

                            // SAFETY: `pa[1..1 + 16*k]` holds one 16-row panel reused across
                            // all row panels in streaming mode; B and C cover `[0..k) x [0..n)`
                            // and `[0..m) x [0..n)`.
                            let ok = unsafe {
                                sme::f64_wide_kernel(
                                    (&descriptor as *const SourceA<f64>).cast(),
                                    if direct_b { b.as_ptr() } else { pb.as_ptr() },
                                    c[1..].as_mut_ptr(),
                                    k,
                                    n,
                                    crs * 8,
                                    m,
                                    flags,
                                )
                            };

                            assert_eq!(ok, 1);

                            for (i, &value) in c.iter().enumerate() {
                                if i > 0 && i - 1 < m * crs && (i - 1) % crs < n {
                                    let r = (i - 1) / crs;
                                    let j = (i - 1) % crs;
                                    assert_eq!(
                                        value,
                                        alpha
                                            * expected[r * n + j]
                                            * if accumulate { 2.0 } else { 1.0 }
                                    );
                                } else {
                                    assert_eq!(value, 123456.0);
                                }
                            }
                        }
                    }

                    assert_eq!(pa[0], 123456.0);
                    assert_eq!(pa[k * 16 + 1], 123456.0);
                }
            }
        }
    }
}
