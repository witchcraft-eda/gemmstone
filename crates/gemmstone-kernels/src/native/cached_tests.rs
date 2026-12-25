//! Logical-cell and bit-pattern checks for the reusable B-strip packer.
use super::sme;

// SAFETY: base ABI; enters/leaves SM with ZA disabled. Mode transitions clear
// SIMD/SVE registers, so d8-d15 must be saved even for a predicate-only helper.
// Arm SME Programmer's Guide, p.46:
// https://documentation-service.arm.com/static/664f013638084307512bb30c
// Caller checks SME2 and supplies an inactive streaming context.
#[unsafe(naked)]
unsafe extern "C" fn clear_operand_predicates() {
    core::arch::naked_asm!(
        ".arch_extension sme",
        "sub sp, sp, #64",
        "stp d8, d9, [sp]",
        "stp d10, d11, [sp, #16]",
        "stp d12, d13, [sp, #32]",
        "stp d14, d15, [sp, #48]",
        "smstart sm",
        "pfalse p11.b",
        "pfalse p12.b",
        "smstop sm",
        "ldp d8, d9, [sp]",
        "ldp d10, d11, [sp, #16]",
        "ldp d12, d13, [sp, #32]",
        "ldp d14, d15, [sp, #48]",
        "add sp, sp, #64",
        "ret",
    );
}

#[test]
fn grouped_loads_initialize_predicates_for_every_column_panel() {
    if !sme::sme2_available() {
        return;
    }
    for m in [17usize, 32, 33, 65] {
        for n in [1usize, 7, 8, 15, 16, 17, 33] {
            let k = 17;
            let a = vec![0.5; m.div_ceil(32) * k * 32];
            let mut b = vec![0.0; n.div_ceil(16) * k * 16];
            for j in 0..n {
                for p in 0..k {
                    b[(j / 16 * k + p) * 16 + j % 16] = (j + p) as f64 / 4.0;
                }
            }
            for cs in [1usize, 3] {
                let ld = n * cs + 7;
                let mut c = vec![123456.0; m * ld + 2];
                // SAFETY: inactive SM, initialized A/B panels, and the entire
                // logical output rectangle is writable between canaries.
                unsafe {
                    clear_operand_predicates();
                    assert_eq!(
                        sme::f64_kernel(
                            a.as_ptr(),
                            b.as_ptr(),
                            c[1..].as_mut_ptr(),
                            k,
                            n,
                            ld * 8,
                            m,
                            64 | if cs == 3 { 32 } else { 0 }
                        ),
                        1
                    );
                }
                for (i, &actual) in c.iter().enumerate() {
                    if i > 0
                        && i - 1 < m * ld
                        && (i - 1) % ld < n * cs
                        && ((i - 1) % ld).is_multiple_of(cs)
                    {
                        let j = (i - 1) % ld / cs;
                        let expected: f64 = (0..k).map(|p| (j + p) as f64 / 8.0).sum();
                        assert_eq!(actual, expected);
                    } else {
                        assert_eq!(actual, 123456.0);
                    }
                }
            }
        }
    }
}

#[test]
fn panel_packing_initializes_dummy_columns_and_preserves_bits() {
    if !sme::sme2_available() {
        return;
    }
    let bits = [0, 1, 1 << 63, 0x7ff0_0000_0000_0000, 0x7ff8_0000_1234_5678];
    for k in [0usize, 1, 7, 129, 512, 513] {
        for n in [0usize, 1, 7, 8, 15, 16, 17, 31, 33, 129, 224] {
            for (broadcast, cs) in [(false, 1usize), (false, 3), (true, 3)] {
                let rs = if broadcast { 0 } else { n * cs + 7 };
                let mut source = vec![f64::NAN; k * rs + n * cs + 1];
                for p in 0..k {
                    for j in 0..n {
                        source[p * rs + j * cs] = f64::from_bits(bits[(p + j) % bits.len()]);
                    }
                }
                let count = n.div_ceil(16) * k * 16;
                let mut packed = vec![123456.0; count + 2];
                // SAFETY: source contains the logical rectangle, and packed
                // contains exactly the full panels plus surrounding canaries.
                assert_eq!(
                    unsafe {
                        sme::pack_b_f64(source.as_ptr(), packed[1..].as_mut_ptr(), k, n, rs * 8, cs)
                    },
                    1
                );
                assert_eq!(packed[0], 123456.0);
                assert_eq!(packed[count + 1], 123456.0);
                for panel in 0..n.div_ceil(16) {
                    for p in 0..k {
                        for lane in 0..16 {
                            let j = panel * 16 + lane;
                            let expected = if j < n {
                                source[p * rs + j * cs].to_bits()
                            } else {
                                0
                            };
                            assert_eq!(packed[1 + (panel * k + p) * 16 + lane].to_bits(), expected);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_packing_strides_decline_before_accessing_memory() {
    if !sme::sme2_available() {
        return;
    }
    let mut out = [123456.0; 64];
    for cs in [0, 2, 4] {
        // SAFETY: unsupported strides decline without dereferencing source.
        assert_eq!(
            unsafe { sme::pack_b_f64(core::ptr::dangling(), out.as_mut_ptr(), 2, 16, 512, cs) },
            0
        );
        assert!(out.iter().all(|&v| v == 123456.0));
    }
}

// SAFETY: base ABI; caller state is saved/restored around deliberate patterns.
// The source has 3 rows of 17 stride-3 cells; destination has two full panels.
#[unsafe(naked)]
unsafe extern "C" fn check_packer_registers(source: *const f64, packed: *mut f64) -> u32 {
    core::arch::naked_asm!(
        ".arch_extension sme", "sub sp, sp, #112", "str x30, [sp]", "str x18, [sp, #8]",
        "stp x0, x1, [sp, #96]",
        "stp d8, d9, [sp, #16]", "stp d10, d11, [sp, #32]",
        "stp d12, d13, [sp, #48]", "stp d14, d15, [sp, #64]",
        "stp x19, x20, [sp, #80]", "mov x19, #19", "mov x20, #20",
        "fmov d8, #1.0", "fmov d9, #2.0", "fmov d10, #3.0", "fmov d11, #4.0",
        "fmov d12, #5.0", "fmov d13, #6.0", "fmov d14, #7.0", "fmov d15, #8.0",
        // Check the predicate-reset helper's ABI as well as the packer's.
        "bl {clear}", "ldp x0, x1, [sp, #96]",
        "mov x2, #3", "mov x3, #17", "mov x4, #464", "mov x5, #3", "bl {kernel}",
        "cbz w0, 7f", "mrs x9, SVCR", "cbnz x9, 7f",
        "ldr x9, [sp, #8]", "cmp x18, x9", "b.ne 7f",
        "cmp x19, #19", "b.ne 7f", "cmp x20, #20", "b.ne 7f",
        "fmov d0, #1.0", "fcmp d8, d0", "b.ne 7f", "fmov d0, #2.0", "fcmp d9, d0", "b.ne 7f",
        "fmov d0, #3.0", "fcmp d10, d0", "b.ne 7f", "fmov d0, #4.0", "fcmp d11, d0", "b.ne 7f",
        "fmov d0, #5.0", "fcmp d12, d0", "b.ne 7f", "fmov d0, #6.0", "fcmp d13, d0", "b.ne 7f",
        "fmov d0, #7.0", "fcmp d14, d0", "b.ne 7f", "fmov d0, #8.0", "fcmp d15, d0", "b.ne 7f",
        "mov w0, #1", "b 8f", "7:", "smstop", "mov w0, #0", "8:",
        "ldp d8, d9, [sp, #16]", "ldp d10, d11, [sp, #32]",
        "ldp d12, d13, [sp, #48]", "ldp d14, d15, [sp, #64]",
        "ldp x19, x20, [sp, #80]", "ldr x30, [sp]", "add sp, sp, #112", "ret",
        clear = sym clear_operand_predicates,
        kernel = sym sme::pack_b_f64,
    );
}

// SAFETY: private ZA state is entered and left; LR/SP are saved/restored.
#[unsafe(naked)]
unsafe extern "C" fn packer_live_za_declines(source: *const f64, packed: *mut f64) -> u32 {
    core::arch::naked_asm!(
        ".arch_extension sme", "str x30, [sp, #-16]!", "smstart za",
        "mov x2, #3", "mov x3, #17", "mov x4, #464", "mov x5, #3", "bl {kernel}",
        "mrs x9, SVCR", "cmp x9, #2", "cset w9, eq", "smstop za",
        "cbnz w0, 7f", "mov w0, w9", "b 8f", "7:", "mov w0, #0", "8:",
        "ldr x30, [sp], #16", "ret", kernel = sym sme::pack_b_f64,
    );
}

#[test]
fn packer_preserves_base_abi_and_declines_live_za() {
    if !sme::sme2_available() {
        return;
    }
    let source = [2.0; 3 * 58];
    let mut packed = [123456.0; 96];
    // SAFETY: the complete readable and writable rectangles match the wrappers.
    assert_eq!(
        unsafe { check_packer_registers(source.as_ptr(), packed.as_mut_ptr()) },
        1
    );
    packed.fill(123456.0);
    // SAFETY: the wrapper verifies rejection without changing the caller's ZA.
    assert_eq!(
        unsafe { packer_live_za_declines(source.as_ptr(), packed.as_mut_ptr()) },
        1
    );
    assert!(packed.iter().all(|&value| value == 123456.0));
}
