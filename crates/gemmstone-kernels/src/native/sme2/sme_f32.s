// Private base-C-ABI SME kernel, SVL=512 bits only.
// x0: consecutive K-major A panels (32 lanes each), or SourceA descriptor.
// x1: consecutive K-major B panels, direct B origin, or SourceB descriptor.
// x2: C origin, x3: K, x4: columns, x5: C row stride in bytes,
// x6: total rows, x7: flags (bit 0 accumulate, bit 1 packed C tiles,
// bit 2 direct B, bit 3 SourceA, bit 4 SourceB; bit 5 direct stride-3 C (beta=0); bits 6+ hold B row bytes).
// SourceA: source, row bytes, packed pointer, logical rows, column stride, alpha.
// SourceB: source, row bytes, packed pointer, column stride.
// Descriptors support column strides 1 and 3. Stride 3 uses masked loads,
// excluding every gap cell, followed by bit-preserving table permutations.
// Row-contiguous A is transposed in ZA before computing C. Only logical source
// cells are loaded; missing panel rows replicate the final valid source row.
// Packed C uses 4096-byte tiles and 128-byte rows; direct C advances
// 128 bytes per column panel. Predicates limit every output memory access.
// Decline active/dormant ZA state before touching inputs or output.
.arch_extension sme
    tbz x7, #5, 85f
    tst x7, #3
    b.ne 90f
85:
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cbz x4, 80f
    cbz x6, 80f
    sub sp, sp, #112
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    stp x23, x24, [sp, #96]
    mov x19, x4
    mov x20, x6
    mov x22, x0
    mov x23, x1
    mov x24, x2
    lsl x21, x3, #7
    mov x14, x5
    mov x16, x7
    mov x5, x3
    lsl x8, x3, #7
    tbz x16, #2, 82f
    mov x8, #128
82:
    smstart
    ptrue p0.s
    ptrue p3.s
    ptrue p4.s
    mov x9, #1
    tbz x16, #3, 182f
    ldr x9, [x22, #32]
182:
    tbnz x16, #5, 183f
    cmp x9, #3
    b.eq 183f
    tbz x16, #4, 184f
    ldr x0, [x23, #24]
    cmp x0, #3
    b.ne 184f
183:
    adr x0, 100f
    ldr p8, [x0]
    ldr p9, [x0, #1, mul vl]
    ldr p10, [x0, #2, mul vl]
    index z28.s, #0, #3
    mov z29.d, z28.d
    sub z29.s, z29.s, #32
    tbz x16, #5, 184f
    adr x0, 101f
    ld1w {z20.s}, p0/z, [x0, #0, mul vl]
    ld1w {z21.s}, p0/z, [x0, #1, mul vl]
    ld1w {z22.s}, p0/z, [x0, #2, mul vl]
    ld1w {z23.s}, p0/z, [x0, #3, mul vl]
    ld1w {z24.s}, p0/z, [x0, #4, mul vl]
    ld1w {z25.s}, p0/z, [x0, #5, mul vl]
184:
    // Pack source A into private K-major scratch before computing C.
    tbz x16, #3, 49f
    // Broadcast alpha in z31. For +1, x15 is zero and packing preserves
    // every source bit. Otherwise scale the transposed values before storing.
    ldr w15, [x22, #40]
    dup z31.s, w15
    mov w17, #0x3f800000
    eor w15, w15, w17
    ldr x4, [x22, #24]
    ldp x0, x1, [x22]
    ldr x22, [x22, #16]
    cbz x5, 49f
    mov x2, x0
    mov x3, x22
    mov x13, #16
30:
    cmp x4, #16
    b.le 60f
    mov x6, #0
31:
    mul x7, x6, x9
    add x7, x2, x7, lsl #2
    mov x10, x4
    whilelo p5.s, x6, x5
    cmp x9, #1
    b.eq 185f
    sub x11, x5, x6
    add x0, x11, x11, lsl #1
    mov x17, #0
    whilelo p5.s, x17, x0
    and p5.b, p0/z, p5.b, p8.b
    mov x17, #16
    whilelo p6.s, x17, x0
    and p6.b, p0/z, p6.b, p9.b
    mov x17, #32
    whilelo p7.s, x17, x0
    and p7.b, p0/z, p7.b, p10.b
185:
    mov w12, #0
40:
    cmp x9, #1
    b.ne 140f
    ld1w {za0h.s[w12, 0]}, p5/z, [x7]
    b 150f
140:
    ld1w {z10.s}, p5/z, [x7]
    ld1w {z11.s}, p6/z, [x7, #1, mul vl]
    ld1w {z12.s}, p7/z, [x7, #2, mul vl]
    tbl z0.s, {z10.s, z11.s}, z28.s
    tbl z16.s, {z12.s}, z29.s
    orr z0.d, z0.d, z16.d
    mova za0h.s[w12, 0], p0/m, z0.s
150:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #16
    b.ne 40b
    mov w12, #0
41:
    cmp x9, #1
    b.ne 141f
    ld1w {za1h.s[w12, 0]}, p5/z, [x7]
    b 151f
141:
    ld1w {z10.s}, p5/z, [x7]
    ld1w {z11.s}, p6/z, [x7, #1, mul vl]
    ld1w {z12.s}, p7/z, [x7, #2, mul vl]
    tbl z0.s, {z10.s, z11.s}, z28.s
    tbl z16.s, {z12.s}, z29.s
    orr z0.d, z0.d, z16.d
    mova za1h.s[w12, 0], p0/m, z0.s
151:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #16
    b.ne 41b
    add x7, x3, x6, lsl #7
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
    // Keep the scale check out of both full-panel store loops.
    cbnz x15, 97f
32:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st1w {z0.s}, p0, [x7]
    st1w {z1.s}, p0, [x7, #1, mul vl]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 32b
    b 98f
97:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st1w {z0.s}, p0, [x7]
    st1w {z1.s}, p0, [x7, #1, mul vl]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 97b
98:
    add x6, x6, #16
    cmp x6, x5
    b.lo 31b
    add x2, x2, x1, lsl #5
    add x3, x3, x21
    subs x4, x4, #32
    b.gt 30b
    b 49f
    // A short final row panel uses one ZA tile and clamps its table
    // indices, initializing every packed dummy lane without loading dummy rows.
60:
    index z26.s, #0, #1
    sub x17, x4, #1
    dup z27.s, w17
    umin z26.s, p0/m, z26.s, z27.s
    mov x6, #0
61:
    mul x7, x6, x9
    add x7, x2, x7, lsl #2
    whilelo p5.s, x6, x5
    cmp x9, #1
    b.eq 62f
    sub x11, x5, x6
    add x0, x11, x11, lsl #1
    mov x17, #0
    whilelo p5.s, x17, x0
    and p5.b, p0/z, p5.b, p8.b
    mov x17, #16
    whilelo p6.s, x17, x0
    and p6.b, p0/z, p6.b, p9.b
    mov x17, #32
    whilelo p7.s, x17, x0
    and p7.b, p0/z, p7.b, p10.b
62:
    mov x10, x4
    mov w12, #0
63:
    cmp x9, #1
    b.ne 64f
    ld1w {za0h.s[w12, 0]}, p5/z, [x7]
    b 65f
64:
    ld1w {z10.s}, p5/z, [x7]
    ld1w {z11.s}, p6/z, [x7, #1, mul vl]
    ld1w {z12.s}, p7/z, [x7, #2, mul vl]
    tbl z0.s, {z10.s, z11.s}, z28.s
    tbl z16.s, {z12.s}, z29.s
    orr z0.d, z0.d, z16.d
    mova za0h.s[w12, 0], p0/m, z0.s
65:
    add x7, x7, x1
    add w12, w12, #1
    subs x10, x10, #1
    b.ne 63b
    add x7, x3, x6, lsl #7
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
66:
    mova z0.s, p0/m, za0v.s[w12, 0]
    tbl z0.s, {z0.s}, z26.s
    cbz x15, 98f
    fmul z0.s, z0.s, z31.s
98:
    tbl z1.s, {z0.s}, z27.s
    st1w {z0.s}, p0, [x7]
    st1w {z1.s}, p0, [x7, #1, mul vl]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 66b
    add x6, x6, #16
    cmp x6, x5
    b.lo 61b
49:
    mov x15, #128
    tbz x16, #5, 86f
    mov x15, #384
86:
    tbz x16, #1, 81f
    mov x15, #4096
81:
    tbz x16, #4, 20f
    ldp x2, x1, [x23]
    ldr x9, [x23, #24]
    ldr x23, [x23, #16]
    cbz x5, 20f
    mov x3, x23
    mov x4, x19
50:
    whilelo p1.s, xzr, x4
    mov x17, #16
    whilelo p2.s, x17, x4
    cmp x9, #1
    b.eq 51f
    add x0, x4, x4, lsl #1
    mov x17, #0
    whilelo p1.s, x17, x0
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #16
    whilelo p2.s, x17, x0
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #32
    whilelo p3.s, x17, x0
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #48
    whilelo p4.s, x17, x0
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #64
    whilelo p5.s, x17, x0
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #80
    whilelo p6.s, x17, x0
    and p6.b, p0/z, p6.b, p10.b
51:
    mov x7, x2
    mov x6, x5
52:
    cmp x9, #1
    b.ne 53f
    ld1w {z2.s}, p1/z, [x7]
    ld1w {z3.s}, p2/z, [x7, #1, mul vl]
    b 54f
53:
    ld1w {z10.s}, p1/z, [x7]
    ld1w {z11.s}, p2/z, [x7, #1, mul vl]
    ld1w {z12.s}, p3/z, [x7, #2, mul vl]
    ld1w {z13.s}, p4/z, [x7, #3, mul vl]
    ld1w {z14.s}, p5/z, [x7, #4, mul vl]
    ld1w {z15.s}, p6/z, [x7, #5, mul vl]
    tbl z2.s, {z10.s, z11.s}, z28.s
    tbl z16.s, {z12.s}, z29.s
    orr z2.d, z2.d, z16.d
    tbl z3.s, {z13.s, z14.s}, z28.s
    tbl z16.s, {z15.s}, z29.s
    orr z3.d, z3.d, z16.d
54:
    st1w {z2.s}, p0, [x3]
    st1w {z3.s}, p0, [x3, #1, mul vl]
    add x3, x3, #128
    add x7, x7, x1
    subs x6, x6, #1
    b.ne 52b
    add x2, x2, x9, lsl #7
    subs x4, x4, #32
    b.gt 50b
20:
    ptrue p3.s
    ptrue p4.s
    mov x9, #32
    cmp x20, x9
    csel x13, x20, x9, lo
    mov x4, x19
    mov x6, x22
    mov x7, x23
    mov x10, x24
7:
    zero {za}
    whilelo p1.s, xzr, x4
    mov x17, #16
    whilelo p2.s, x17, x4
    tbnz x16, #1, 84f
    mov p3.b, p1.b
    mov p4.b, p2.b
84:
    tbz x16, #0, 11f
    mov x2, x10
    mov x11, x13
    mov w12, #0
13:
    ld1w {za0h.s[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1w {za1h.s[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #16
    b.ne 13b
    mov w12, #0
14:
    ld1w {za2h.s[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1w {za3h.s[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #16
    b.ne 14b
11:
    mov x9, #128
    tbz x16, #2, 83f
    lsr x9, x16, #6
83:
    mov x0, x6
    mov x1, x7
    mov x3, x5
    cbz x3, 2f
    cmp x13, #16
    b.le 70f
1:
    ld1w {z0.s}, p0/z, [x0]
    ld1w {z1.s}, p0/z, [x0, #1, mul vl]
    ld1w {z2.s}, p1/z, [x1]
    ld1w {z3.s}, p2/z, [x1, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z3.s
    fmopa za2.s, p0/m, p0/m, z1.s, z2.s
    fmopa za3.s, p0/m, p0/m, z1.s, z3.s
    addvl x0, x0, #2
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 1b
    b 2f
    // Direct output may end with fewer rows than one ZA tile. Compute only
    // its first pair of tiles; all packed A lanes remain initialized.
70:
    ld1w {z0.s}, p0/z, [x0]
    ld1w {z2.s}, p1/z, [x1]
    ld1w {z3.s}, p2/z, [x1, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z3.s
    addvl x0, x0, #2
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 70b
2:
    tbz x16, #5, 87f
    add x0, x4, x4, lsl #1
    mov x17, #0
    whilelo p1.s, x17, x0
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #16
    whilelo p2.s, x17, x0
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #32
    whilelo p3.s, x17, x0
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #48
    whilelo p4.s, x17, x0
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #64
    whilelo p5.s, x17, x0
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #80
    whilelo p6.s, x17, x0
    and p6.b, p0/z, p6.b, p10.b
87:
    mov x2, x10
    mov x11, x13
    mov w12, #0
3:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    tbz x16, #5, 88f
    tbl z10.s, {z0.s, z1.s}, z20.s
    tbl z11.s, {z0.s, z1.s}, z21.s
    tbl z12.s, {z0.s, z1.s}, z22.s
    tbl z13.s, {z0.s, z1.s}, z23.s
    tbl z14.s, {z0.s, z1.s}, z24.s
    tbl z15.s, {z0.s, z1.s}, z25.s
    st1w {z10.s}, p1, [x2]
    st1w {z11.s}, p2, [x2, #1, mul vl]
    st1w {z12.s}, p3, [x2, #2, mul vl]
    st1w {z13.s}, p4, [x2, #3, mul vl]
    st1w {z14.s}, p5, [x2, #4, mul vl]
    st1w {z15.s}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1w {z0.s}, p3, [x2]
    add x17, x2, #64
    st1w {z1.s}, p4, [x17]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #16
    b.ne 3b
    mov w12, #0
4:
    mova z0.s, p0/m, za2h.s[w12, 0]
    mova z1.s, p0/m, za3h.s[w12, 0]
    tbz x16, #5, 88f
    tbl z10.s, {z0.s, z1.s}, z20.s
    tbl z11.s, {z0.s, z1.s}, z21.s
    tbl z12.s, {z0.s, z1.s}, z22.s
    tbl z13.s, {z0.s, z1.s}, z23.s
    tbl z14.s, {z0.s, z1.s}, z24.s
    tbl z15.s, {z0.s, z1.s}, z25.s
    st1w {z10.s}, p1, [x2]
    st1w {z11.s}, p2, [x2, #1, mul vl]
    st1w {z12.s}, p3, [x2, #2, mul vl]
    st1w {z13.s}, p4, [x2, #3, mul vl]
    st1w {z14.s}, p5, [x2, #4, mul vl]
    st1w {z15.s}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1w {z0.s}, p3, [x2]
    add x17, x2, #64
    st1w {z1.s}, p4, [x17]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #16
    b.ne 4b
12:
    add x7, x7, x8
    add x10, x10, x15
    subs x4, x4, #32
    b.gt 7b
    add x22, x22, x21
    tbnz x16, #1, 21f
    add x24, x24, x14, lsl #5
    b 22f
21:
    add x9, x19, #31
    lsr x9, x9, #5
    add x24, x24, x9, lsl #12
22:
    subs x20, x20, #32
    b.gt 20b
    smstop
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x23, x24, [sp, #96]
    add sp, sp, #112
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret

.p2align 3
100:
    .quad 0x1001001001001001
    .quad 0x0100100100100100
    .quad 0x0010010010010010
101:
    .long 0,0,0,1,1,1,2,2,2,3,3,3,4,4,4,5
    .long 5,5,6,6,6,7,7,7,8,8,8,9,9,9,10,10
    .long 10,11,11,11,12,12,12,13,13,13,14,14,14,15,15,15
    .long 16,16,16,17,17,17,18,18,18,19,19,19,20,20,20,21
    .long 21,21,22,22,22,23,23,23,24,24,24,25,25,25,26,26
    .long 26,27,27,27,28,28,28,29,29,29,30,30,30,31,31,31
