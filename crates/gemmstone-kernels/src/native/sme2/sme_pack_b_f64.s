// Bit-preserving f64 B packing into private scratch, SVL=512.
// x0 source, x1 destination, x2 rows, x3 columns, x4 source row bytes,
// x5 source column stride (1 or 3). Output is K-major 16-lane panels,
// including zero-initialized dummy columns. No gap source cells are read.
// Base C ABI; no ZA use. SME2 is required for grouped loads/stores.
.arch_extension sme
.arch_extension sme2
    cmp x5, #1
    b.eq 91f
    cmp x5, #3
    b.ne 90f
91:
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cbz x2, 80f
    cbz x3, 80f
    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    ptrue p0.d
    ptrue pn12.d
    cmp x5, #1
    b.eq 1f
    adr x14, 100f
    ldr p8, [x14]
    ldr p9, [x14, #1, mul vl]
    ldr p10, [x14, #2, mul vl]
    index z28.d, #0, #3
    mov z29.d, z28.d
    sub z29.d, z29.d, #16
1:
    mov x8, x0
    mov x9, x1
    mov x10, x3
    lsl x17, x5, #7
2:
    whilelo pn11.d, xzr, x10, vlx2
    cmp x5, #1
    b.eq 3f
    add x14, x10, x10, lsl #1
    mov x15, #0
    whilelo p1.d, x15, x14
    and p1.b, p0/z, p1.b, p8.b
    mov x15, #8
    whilelo p2.d, x15, x14
    and p2.b, p0/z, p2.b, p9.b
    mov x15, #16
    whilelo p3.d, x15, x14
    and p3.b, p0/z, p3.b, p10.b
    mov x15, #24
    whilelo p4.d, x15, x14
    and p4.b, p0/z, p4.b, p8.b
    mov x15, #32
    whilelo p5.d, x15, x14
    and p5.b, p0/z, p5.b, p9.b
    mov x15, #40
    whilelo p6.d, x15, x14
    and p6.b, p0/z, p6.b, p10.b
3:
    mov x11, x2
    mov x12, x8
    mov x13, x9
4:
    cmp x5, #1
    b.ne 5f
    ld1d {z0.d-z1.d}, pn11/z, [x12]
    b 6f
5:
    ld1d {z10.d}, p1/z, [x12]
    ld1d {z11.d}, p2/z, [x12, #1, mul vl]
    ld1d {z12.d}, p3/z, [x12, #2, mul vl]
    ld1d {z13.d}, p4/z, [x12, #3, mul vl]
    ld1d {z14.d}, p5/z, [x12, #4, mul vl]
    ld1d {z15.d}, p6/z, [x12, #5, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    tbl z1.d, {z13.d, z14.d}, z28.d
    tbl z16.d, {z15.d}, z29.d
    orr z1.d, z1.d, z16.d
6:
    st1d {z0.d-z1.d}, pn12, [x13]
    add x12, x12, x4
    add x13, x13, #128
    subs x11, x11, #1
    b.ne 4b
    add x8, x8, x17
    add x9, x9, x2, lsl #7
    subs x10, x10, #16
    b.gt 2b
    smstop sm
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    add sp, sp, #64
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
.p2align 3
100:
    .quad 0x0001000001000001
    .quad 0x0100000100000100
    .quad 0x0000010000010000
