// Private base-C-ABI SME kernel, SVL=512 bits only.
// x0: consecutive K-major A panels (32 lanes each), or SourceA descriptor.
// x1: consecutive K-major B panels, direct B origin, or SourceB descriptor.
// x2: C origin, x3: K, x4: columns, x5: C row stride in bytes,
// x6: total rows, x7: flags (bit 0 accumulate, bit 1 packed C tiles,
// bit 2 direct B, bit 3 SourceA, bit 4 SourceB, bit 5 stride-3 C (beta=0),
// bit 6 SME2 operand loads; bits 6+ encode B row bytes (always even).
// The decoder removes flag bit 6 from the otherwise zero low bit of row bytes.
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
.arch_extension sme-f64f64
.arch_extension sme2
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
    lsl x21, x3, #8
    mov x14, x5
    mov x16, x7
    mov x5, x3
    lsl x8, x3, #7
    tbz x16, #2, 82f
    mov x8, #128
82:
    smstart
    ptrue p0.d
    ptrue p3.d
    ptrue p4.d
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
    index z28.d, #0, #3
    mov z29.d, z28.d
    sub z29.d, z29.d, #16
    tbz x16, #5, 184f
    adr x0, 101f
    ld1d {z20.d}, p0/z, [x0, #0, mul vl]
    ld1d {z21.d}, p0/z, [x0, #1, mul vl]
    ld1d {z22.d}, p0/z, [x0, #2, mul vl]
    ld1d {z23.d}, p0/z, [x0, #3, mul vl]
    ld1d {z24.d}, p0/z, [x0, #4, mul vl]
    ld1d {z25.d}, p0/z, [x0, #5, mul vl]
184:
    // Pack source A into private K-major scratch before computing C.
    tbz x16, #3, 49f
    // Broadcast alpha in z31. For +1, x15 is zero and packing preserves
    // every source bit. Otherwise scale the transposed values before storing.
    ldr x15, [x22, #40]
    dup z31.d, x15
    mov x17, #0x3ff0000000000000
    eor x15, x15, x17
    ldr x4, [x22, #24]
    ldp x0, x1, [x22]
    ldr x22, [x22, #16]
    cbz x5, 49f
    mov x2, x0
    mov x3, x22
    mov x13, #8
30:
    cmp x4, #8
    b.le 60f
    mov x6, #0
31:
    mul x7, x6, x9
    add x7, x2, x7, lsl #3
    mov x10, x4
    whilelo p5.d, x6, x5
    cmp x9, #1
    b.eq 185f
    sub x11, x5, x6
    add x0, x11, x11, lsl #1
    mov x17, #0
    whilelo p5.d, x17, x0
    and p5.b, p0/z, p5.b, p8.b
    mov x17, #8
    whilelo p6.d, x17, x0
    and p6.b, p0/z, p6.b, p9.b
    mov x17, #16
    whilelo p7.d, x17, x0
    and p7.b, p0/z, p7.b, p10.b
185:
    mov w12, #0
40:
    cmp x9, #1
    b.ne 140f
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    b 150f
140:
    ld1d {z10.d}, p5/z, [x7]
    ld1d {z11.d}, p6/z, [x7, #1, mul vl]
    ld1d {z12.d}, p7/z, [x7, #2, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    mova za0h.d[w12, 0], p0/m, z0.d
150:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 40b
    mov w12, #0
41:
    cmp x9, #1
    b.ne 141f
    ld1d {za1h.d[w12, 0]}, p5/z, [x7]
    b 151f
141:
    ld1d {z10.d}, p5/z, [x7]
    ld1d {z11.d}, p6/z, [x7, #1, mul vl]
    ld1d {z12.d}, p7/z, [x7, #2, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    mova za1h.d[w12, 0], p0/m, z0.d
151:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 41b
    mov w12, #0
42:
    cmp x9, #1
    b.ne 142f
    ld1d {za2h.d[w12, 0]}, p5/z, [x7]
    b 152f
142:
    ld1d {z10.d}, p5/z, [x7]
    ld1d {z11.d}, p6/z, [x7, #1, mul vl]
    ld1d {z12.d}, p7/z, [x7, #2, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    mova za2h.d[w12, 0], p0/m, z0.d
152:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 42b
    mov w12, #0
43:
    cmp x9, #1
    b.ne 143f
    ld1d {za3h.d[w12, 0]}, p5/z, [x7]
    b 153f
143:
    ld1d {z10.d}, p5/z, [x7]
    ld1d {z11.d}, p6/z, [x7, #1, mul vl]
    ld1d {z12.d}, p7/z, [x7, #2, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    mova za3h.d[w12, 0], p0/m, z0.d
153:
    subs x10, x10, #1
    csel x17, x1, xzr, hi
    csel x10, x10, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 43b
    add x7, x3, x6, lsl #8
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
    // Keep the scale check out of both full-panel store loops.
    cbnz x15, 97f
32:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    mova z2.d, p0/m, za2v.d[w12, 0]
    mova z3.d, p0/m, za3v.d[w12, 0]
    st1d {z0.d}, p0, [x7]
    st1d {z1.d}, p0, [x7, #1, mul vl]
    st1d {z2.d}, p0, [x7, #2, mul vl]
    st1d {z3.d}, p0, [x7, #3, mul vl]
    add x7, x7, #256
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 32b
    b 98f
97:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    mova z2.d, p0/m, za2v.d[w12, 0]
    mova z3.d, p0/m, za3v.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    fmul z2.d, z2.d, z31.d
    fmul z3.d, z3.d, z31.d
    st1d {z0.d}, p0, [x7]
    st1d {z1.d}, p0, [x7, #1, mul vl]
    st1d {z2.d}, p0, [x7, #2, mul vl]
    st1d {z3.d}, p0, [x7, #3, mul vl]
    add x7, x7, #256
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 97b
98:
    add x6, x6, #8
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
    index z26.d, #0, #1
    sub x17, x4, #1
    dup z27.d, x17
    umin z26.d, p0/m, z26.d, z27.d
    mov x6, #0
61:
    mul x7, x6, x9
    add x7, x2, x7, lsl #3
    whilelo p5.d, x6, x5
    cmp x9, #1
    b.eq 62f
    sub x11, x5, x6
    add x0, x11, x11, lsl #1
    mov x17, #0
    whilelo p5.d, x17, x0
    and p5.b, p0/z, p5.b, p8.b
    mov x17, #8
    whilelo p6.d, x17, x0
    and p6.b, p0/z, p6.b, p9.b
    mov x17, #16
    whilelo p7.d, x17, x0
    and p7.b, p0/z, p7.b, p10.b
62:
    mov x10, x4
    mov w12, #0
63:
    cmp x9, #1
    b.ne 64f
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    b 65f
64:
    ld1d {z10.d}, p5/z, [x7]
    ld1d {z11.d}, p6/z, [x7, #1, mul vl]
    ld1d {z12.d}, p7/z, [x7, #2, mul vl]
    tbl z0.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z0.d, z0.d, z16.d
    mova za0h.d[w12, 0], p0/m, z0.d
65:
    add x7, x7, x1
    add w12, w12, #1
    subs x10, x10, #1
    b.ne 63b
    add x7, x3, x6, lsl #8
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
66:
    mova z0.d, p0/m, za0v.d[w12, 0]
    tbl z0.d, {z0.d}, z26.d
    cbz x15, 98f
    fmul z0.d, z0.d, z31.d
98:
    tbl z1.d, {z0.d}, z27.d
    st1d {z0.d}, p0, [x7]
    st1d {z1.d}, p0, [x7, #1, mul vl]
    st1d {z1.d}, p0, [x7, #2, mul vl]
    st1d {z1.d}, p0, [x7, #3, mul vl]
    add x7, x7, #256
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 66b
    add x6, x6, #8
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
    whilelo p1.d, xzr, x4
    mov x17, #8
    whilelo p2.d, x17, x4
    cmp x9, #1
    b.eq 51f
    add x0, x4, x4, lsl #1
    mov x17, #0
    whilelo p1.d, x17, x0
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #8
    whilelo p2.d, x17, x0
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #16
    whilelo p3.d, x17, x0
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #24
    whilelo p4.d, x17, x0
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #32
    whilelo p5.d, x17, x0
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #40
    whilelo p6.d, x17, x0
    and p6.b, p0/z, p6.b, p10.b
51:
    mov x7, x2
    mov x6, x5
52:
    cmp x9, #1
    b.ne 53f
    ld1d {z2.d}, p1/z, [x7]
    ld1d {z3.d}, p2/z, [x7, #1, mul vl]
    b 54f
53:
    ld1d {z10.d}, p1/z, [x7]
    ld1d {z11.d}, p2/z, [x7, #1, mul vl]
    ld1d {z12.d}, p3/z, [x7, #2, mul vl]
    ld1d {z13.d}, p4/z, [x7, #3, mul vl]
    ld1d {z14.d}, p5/z, [x7, #4, mul vl]
    ld1d {z15.d}, p6/z, [x7, #5, mul vl]
    tbl z2.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z2.d, z2.d, z16.d
    tbl z3.d, {z13.d, z14.d}, z28.d
    tbl z16.d, {z15.d}, z29.d
    orr z3.d, z3.d, z16.d
54:
    st1d {z2.d}, p0, [x3]
    st1d {z3.d}, p0, [x3, #1, mul vl]
    add x3, x3, #128
    add x7, x7, x1
    subs x6, x6, #1
    b.ne 52b
    add x2, x2, x9, lsl #7
    subs x4, x4, #16
    b.gt 50b
20:
    ptrue p3.d
    ptrue p4.d
    mov x9, #32
    cmp x20, x9
    csel x13, x20, x9, lo
    mov x4, x19
    mov x6, x22
    mov x7, x23
    mov x10, x24
7:
    zero {za}
    tbz x16, #6, 76f
    ptrue pn12.d
    whilelo pn11.d, xzr, x4, vlx2
76:
    whilelo p1.d, xzr, x4
    mov x17, #8
    whilelo p2.d, x17, x4
    tbnz x16, #1, 84f
    mov p3.b, p1.b
    mov p4.b, p2.b
84:
    tbz x16, #0, 11f
    mov x2, x10
    mov x11, x13
    mov w12, #0
13:
    ld1d {za0h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za1h.d[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 13b
    mov w12, #0
14:
    ld1d {za2h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za3h.d[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 14b
    mov w12, #0
15:
    ld1d {za4h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za5h.d[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 15b
    mov w12, #0
16:
    ld1d {za6h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za7h.d[w12, 0]}, p2/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 16b
11:
    mov x9, #128
    tbz x16, #2, 83f
    lsr x9, x16, #6
    bic x9, x9, #1
83:
    mov x0, x6
    mov x1, x7
    mov x3, x5
    cbz x3, 2f
    cmp x13, #8
    b.le 70f
    tbnz x16, #6, 77f
1:
    ld1d {z0.d}, p0/z, [x0]
    ld1d {z1.d}, p0/z, [x0, #1, mul vl]
    ld1d {z2.d}, p0/z, [x0, #2, mul vl]
    ld1d {z3.d}, p0/z, [x0, #3, mul vl]
    ld1d {z4.d}, p1/z, [x1]
    ld1d {z5.d}, p2/z, [x1, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
    addvl x0, x0, #4
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 1b
    b 2f
77:
    ld1d {z0.d-z3.d}, pn12/z, [x0]
    ld1d {z4.d-z5.d}, pn11/z, [x1]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
    addvl x0, x0, #4
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 77b
    b 2f
    // Direct output may end with fewer rows than one ZA tile. Compute only
    // its first pair of tiles; all packed A lanes remain initialized.
70:
    ld1d {z0.d}, p0/z, [x0]
    ld1d {z4.d}, p1/z, [x1]
    ld1d {z5.d}, p2/z, [x1, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    addvl x0, x0, #4
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 70b
2:
    tbz x16, #5, 87f
    add x0, x4, x4, lsl #1
    mov x17, #0
    whilelo p1.d, x17, x0
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #8
    whilelo p2.d, x17, x0
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #16
    whilelo p3.d, x17, x0
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #24
    whilelo p4.d, x17, x0
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #32
    whilelo p5.d, x17, x0
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #40
    whilelo p6.d, x17, x0
    and p6.b, p0/z, p6.b, p10.b
87:
    mov x2, x10
    mov x11, x13
    mov w12, #0
3:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    tbz x16, #5, 88f
    tbl z10.d, {z0.d, z1.d}, z20.d
    tbl z11.d, {z0.d, z1.d}, z21.d
    tbl z12.d, {z0.d, z1.d}, z22.d
    tbl z13.d, {z0.d, z1.d}, z23.d
    tbl z14.d, {z0.d, z1.d}, z24.d
    tbl z15.d, {z0.d, z1.d}, z25.d
    st1d {z10.d}, p1, [x2]
    st1d {z11.d}, p2, [x2, #1, mul vl]
    st1d {z12.d}, p3, [x2, #2, mul vl]
    st1d {z13.d}, p4, [x2, #3, mul vl]
    st1d {z14.d}, p5, [x2, #4, mul vl]
    st1d {z15.d}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1d {z0.d}, p3, [x2]
    st1d {z1.d}, p4, [x2, #1, mul vl]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 3b
    mov w12, #0
4:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    tbz x16, #5, 88f
    tbl z10.d, {z0.d, z1.d}, z20.d
    tbl z11.d, {z0.d, z1.d}, z21.d
    tbl z12.d, {z0.d, z1.d}, z22.d
    tbl z13.d, {z0.d, z1.d}, z23.d
    tbl z14.d, {z0.d, z1.d}, z24.d
    tbl z15.d, {z0.d, z1.d}, z25.d
    st1d {z10.d}, p1, [x2]
    st1d {z11.d}, p2, [x2, #1, mul vl]
    st1d {z12.d}, p3, [x2, #2, mul vl]
    st1d {z13.d}, p4, [x2, #3, mul vl]
    st1d {z14.d}, p5, [x2, #4, mul vl]
    st1d {z15.d}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1d {z0.d}, p3, [x2]
    st1d {z1.d}, p4, [x2, #1, mul vl]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 4b
    mov w12, #0
5:
    mova z0.d, p0/m, za4h.d[w12, 0]
    mova z1.d, p0/m, za5h.d[w12, 0]
    tbz x16, #5, 88f
    tbl z10.d, {z0.d, z1.d}, z20.d
    tbl z11.d, {z0.d, z1.d}, z21.d
    tbl z12.d, {z0.d, z1.d}, z22.d
    tbl z13.d, {z0.d, z1.d}, z23.d
    tbl z14.d, {z0.d, z1.d}, z24.d
    tbl z15.d, {z0.d, z1.d}, z25.d
    st1d {z10.d}, p1, [x2]
    st1d {z11.d}, p2, [x2, #1, mul vl]
    st1d {z12.d}, p3, [x2, #2, mul vl]
    st1d {z13.d}, p4, [x2, #3, mul vl]
    st1d {z14.d}, p5, [x2, #4, mul vl]
    st1d {z15.d}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1d {z0.d}, p3, [x2]
    st1d {z1.d}, p4, [x2, #1, mul vl]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 5b
    mov w12, #0
6:
    mova z0.d, p0/m, za6h.d[w12, 0]
    mova z1.d, p0/m, za7h.d[w12, 0]
    tbz x16, #5, 88f
    tbl z10.d, {z0.d, z1.d}, z20.d
    tbl z11.d, {z0.d, z1.d}, z21.d
    tbl z12.d, {z0.d, z1.d}, z22.d
    tbl z13.d, {z0.d, z1.d}, z23.d
    tbl z14.d, {z0.d, z1.d}, z24.d
    tbl z15.d, {z0.d, z1.d}, z25.d
    st1d {z10.d}, p1, [x2]
    st1d {z11.d}, p2, [x2, #1, mul vl]
    st1d {z12.d}, p3, [x2, #2, mul vl]
    st1d {z13.d}, p4, [x2, #3, mul vl]
    st1d {z14.d}, p5, [x2, #4, mul vl]
    st1d {z15.d}, p6, [x2, #5, mul vl]
    b 89f
88:
    st1d {z0.d}, p3, [x2]
    st1d {z1.d}, p4, [x2, #1, mul vl]
89:
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 6b
12:
    add x7, x7, x8
    add x10, x10, x15
    subs x4, x4, #16
    b.gt 7b
    add x22, x22, x21
    tbnz x16, #1, 21f
    add x24, x24, x14, lsl #5
    b 22f
21:
    add x9, x19, #15
    lsr x9, x9, #4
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
    .quad 0x0001000001000001
    .quad 0x0100000100000100
    .quad 0x0000010000010000
101:
    .quad 0,0,0,1,1,1,2,2
    .quad 2,3,3,3,4,4,4,5
    .quad 5,5,6,6,6,7,7,7
    .quad 8,8,8,9,9,9,10,10
    .quad 10,11,11,11,12,12,12,13
    .quad 13,13,14,14,14,15,15,15
