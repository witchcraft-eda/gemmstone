// Private f64 SME kernel, 16-by-32 tiles, SVL=512, base AArch64 C ABI.
// x0: K-major 16-lane packed A, or SourceA when flag bit 3 is set.
// SourceA fields: source, row bytes, private packed scratch, actual rows, cs, alpha.
// cs is 1 or 3. Full panels use K*16 scalars. A final <=8-row source panel
// uses K*8 scalars instead; all eight lanes replicate the last valid row.
// Scratch capacity ceil(rows/16)*K*16 is sufficient; unused capacity is untouched.
// x1: K-major 32-lane B panels, or row-contiguous B when flag bit 2 is set.
// x2: row-contiguous C, x3: K, x4: N, x5: C row bytes, x6: M.
// x7: bit 0 accumulate, bit 2 direct B, bit 3 SourceA, bit 6 streaming SourceA
// (packs one 16-row panel at a time into a single K*16 scratch buffer inside one
// smstart/smstop; requires bit 3); bits 7+ (with bit 6 masked off) encode B row bytes.
// Bits 1,4,5 are unsupported and decline before changing state or memory.
.arch_extension sme
.arch_extension sme-f64f64
.arch_extension sme2
    mov x9, #50
    tst x7, x9
    b.ne 90f
    // Streaming SourceA (bit 6) requires SourceA (bit 3) and unit A column stride.
    tbz x7, #6, 85f
    tbz x7, #3, 90f
    ldr x9, [x0, #32]
    cmp x9, #1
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
    mov x5, x3
    mov x16, x7
    lsl x8, x3, #8
    tbz x16, #2, 82f
    mov x8, #256
82:
    smstart
    ptrue p0.d
    ptrue pn12.d
    mov x9, #1
    tbz x16, #3, 184f
    ldr x9, [x22, #32]
    cmp x9, #3
    b.ne 184f
    adr x0, 100f
    ldr p8, [x0]
    ldr p9, [x0, #1, mul vl]
    ldr p10, [x0, #2, mul vl]
    index z28.d, #0, #3
    mov z29.d, z28.d
    sub z29.d, z29.d, #16
184:
    // Pack source A into private K-major scratch before computing C.
    tbz x16, #3, 49f
    // Broadcast alpha in z31. For +1, x15 is zero and packing preserves
    // every source bit. Otherwise scale the transposed values before storing.
    ldr x15, [x22, #40]
    dup z31.d, x15
    mov x17, #0x3ff0000000000000
    eor x15, x15, x17
    tbnz x16, #6, 48f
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
    cmp x9, #1
    b.ne 35f
    cmp x4, #16
    b.lo 35f
    // Fast unrolled path: contiguous A rows (`cs == 1`) with a full 16-row panel.
    mov x6, #0
36:
    add x7, x2, x6, lsl #3
    whilelo p5.d, x6, x5
    mov w12, #0
361:
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    add x7, x7, x1
    ld1d {za0h.d[w12, 1]}, p5/z, [x7]
    add x7, x7, x1
    add w12, w12, #2
    cmp w12, #8
    b.ne 361b
    mov w12, #0
362:
    ld1d {za1h.d[w12, 0]}, p5/z, [x7]
    add x7, x7, x1
    ld1d {za1h.d[w12, 1]}, p5/z, [x7]
    add x7, x7, x1
    add w12, w12, #2
    cmp w12, #8
    b.ne 362b
    add x7, x3, x6, lsl #7
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
    cbnz x15, 38f
    cmp x11, #8
    b.ne 37f
363:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    mova z2.d, p0/m, za0v.d[w12, 1]
    mova z3.d, p0/m, za1v.d[w12, 1]
    st1d {z0.d-z1.d}, pn12, [x7]
    st1d {z2.d-z3.d}, pn12, [x7, #2, mul vl]
    add x7, x7, #256
    add w12, w12, #2
    cmp w12, #8
    b.ne 363b
    b 39f
37:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 37b
    b 39f
38:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 38b
39:
    add x6, x6, #8
    cmp x6, x5
    b.lo 36b
    add x2, x2, x1, lsl #4
    add x3, x3, x21
    subs x4, x4, #16
    b.gt 30b
    b 49f
35:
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
    add x7, x3, x6, lsl #7
    sub x11, x5, x6
    cmp x11, x13
    csel x11, x11, x13, lo
    mov w12, #0
    // Keep the scale check out of both full-panel store loops.
    cbnz x15, 97f
32:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 32b
    b 98f
97:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 97b
98:
    add x6, x6, #8
    cmp x6, x5
    b.lo 31b
    add x2, x2, x1, lsl #4
    add x3, x3, x21
    subs x4, x4, #16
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
    add x7, x3, x6, lsl #6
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
    st1d {z0.d}, p0, [x7]
    add x7, x7, #64
    add w12, w12, #1
    subs x11, x11, #1
    b.ne 66b
    add x6, x6, #8
    cmp x6, x5
    b.lo 61b
    b 49f
    // Streaming SourceA (bit 6): save source pointer and row bytes on stack.
    // per 16-row panel so packed A never advances). Store source_ptr at [sp, #-16]! -> use
    // stack slot instead? We have x21 free (never advances A), and can read [x22] directly!
    // Wait: keep descriptor pointer in x21, packed scratch pointer in x22, and advance a local
    // source pointer on the stack or in x21? Actually x22 holds packed pointer, x21 holds
    // current source row pointer, and source_row_bytes is read from [sp] if we save it, OR
    // keep descriptor in x21 (read row_bytes from [x21, #8]) and advance x22? Even simpler:
    // keep SourceA descriptor pointer in x21, and use a 16-byte stack frame for (cur_src, row_bytes)!
48:
    // Not shifting SP (keep unwinding simple): load packed pointer into x22, keep descriptor
    // pointer in x21; only cs==1 is used on streaming path (caller checks cs==1 & rows==M).
    // We load cur_src in x2 and advance it across outer loop iterations? Outer loop only uses
    // x19 (N), x20 (M rem), x22 (packed A), x23 (B), x24 (C cur), x14 (C stride), x5 (K), x16 (flags).
    // x15 is alpha-flag (non-zero if alpha != 1), x21 is free! Let's put cur_src in x24? No, x24 is C.
    // Put alpha-flag in bit 7? No! Put (cur_src, a_row_bytes, alpha_ne_1) in [sp, #-32] (we restore sp!).
    sub sp, sp, #32
    ldp x0, x1, [x22]
    ldr x22, [x22, #16]
    stp x0, x1, [sp]
    str x15, [sp, #16]
    b 49f
49:
    // Compute B row stride x9 once outside both loops (mask out bit 6 streaming flag).
    mov x9, #256
    tbz x16, #2, 83f
    lsr x9, x16, #6
    bic x9, x9, #1
83:
    // Outer loop over 16-row panels of A (keeps each 16xK A panel hot in L1D across all B strips).
    mov x6, x22
    mov x15, x24
20:
    mov x13, #16
    cmp x20, x13
    csel x13, x20, x13, lo
    tbz x16, #6, 200f
    // Streaming SourceA: pack just these `x13` (<=16) rows into `x22` (L1D-resident!)
    cbz x5, 200f
    ldp x2, x1, [sp]
    ldr x10, [sp, #16]
    mov x3, x22
    mov x4, x13
    mov x11, #8
    cmp x4, #8
    b.le 260f
    cmp x4, #16
    b.lo 235f
    // Full 16-row cs==1 streaming pack directly into L1D-hot `x22`.
    mov x0, #0
236:
    add x7, x2, x0, lsl #3
    whilelo p5.d, x0, x5
    mov w12, #0
2361:
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    add x7, x7, x1
    ld1d {za0h.d[w12, 1]}, p5/z, [x7]
    add x7, x7, x1
    add w12, w12, #2
    cmp w12, #8
    b.ne 2361b
    mov w12, #0
2362:
    ld1d {za1h.d[w12, 0]}, p5/z, [x7]
    add x7, x7, x1
    ld1d {za1h.d[w12, 1]}, p5/z, [x7]
    add x7, x7, x1
    add w12, w12, #2
    cmp w12, #8
    b.ne 2362b
    add x7, x3, x0, lsl #7
    sub x4, x5, x0
    cmp x4, x11
    csel x4, x4, x11, lo
    mov w12, #0
    cbnz x10, 238f
    cmp x4, #8
    b.ne 237f
2363:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    mova z2.d, p0/m, za0v.d[w12, 1]
    mova z3.d, p0/m, za1v.d[w12, 1]
    st1d {z0.d-z1.d}, pn12, [x7]
    st1d {z2.d-z3.d}, pn12, [x7, #2, mul vl]
    add x7, x7, #256
    add w12, w12, #2
    cmp w12, #8
    b.ne 2363b
    b 239f
237:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 237b
    b 239f
238:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 238b
239:
    add x0, x0, #8
    cmp x0, x5
    b.lo 236b
    add x2, x2, x1, lsl #4
    str x2, [sp]
    b 200f
235:
    // 9..15 tail rows (cs==1)
    mov x0, #0
2350:
    add x7, x2, x0, lsl #3
    mov x4, x13
    whilelo p5.d, x0, x5
    mov w12, #0
2351:
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    subs x4, x4, #1
    csel x17, x1, xzr, hi
    csel x4, x4, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 2351b
    mov w12, #0
2352:
    ld1d {za1h.d[w12, 0]}, p5/z, [x7]
    subs x4, x4, #1
    csel x17, x1, xzr, hi
    csel x4, x4, xzr, hs
    add x7, x7, x17
    add w12, w12, #1
    cmp w12, #8
    b.ne 2352b
    add x7, x3, x0, lsl #7
    sub x4, x5, x0
    cmp x4, x11
    csel x4, x4, x11, lo
    mov w12, #0
    cbnz x10, 2354f
2353:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 2353b
    b 2355f
2354:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st1d {z0.d-z1.d}, pn12, [x7]
    add x7, x7, #128
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 2354b
2355:
    add x0, x0, #8
    cmp x0, x5
    b.lo 2350b
    b 200f
260:
    // 1..8 tail rows (cs==1)
    index z26.d, #0, #1
    sub x17, x13, #1
    dup z27.d, x17
    umin z26.d, p0/m, z26.d, z27.d
    mov x0, #0
261:
    add x7, x2, x0, lsl #3
    whilelo p5.d, x0, x5
    mov x4, x13
    mov w12, #0
263:
    ld1d {za0h.d[w12, 0]}, p5/z, [x7]
    add x7, x7, x1
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 263b
    add x7, x3, x0, lsl #6
    sub x4, x5, x0
    cmp x4, x11
    csel x4, x4, x11, lo
    mov w12, #0
266:
    mova z0.d, p0/m, za0v.d[w12, 0]
    tbl z0.d, {z0.d}, z26.d
    cbz x10, 267f
    fmul z0.d, z0.d, z31.d
267:
    st1d {z0.d}, p0, [x7]
    add x7, x7, #64
    add w12, w12, #1
    subs x4, x4, #1
    b.ne 266b
    add x0, x0, #8
    cmp x0, x5
    b.lo 261b
200:
    mov x4, x19
    mov x7, x23
    mov x10, x15
7:
    zero {za}
    whilelo pn8.d, xzr, x4, vlx4
    tbz x16, #0, 11f
    mov x17, #0
    whilelo p1.d, x17, x4
    mov x17, #8
    whilelo p2.d, x17, x4
    mov x17, #16
    whilelo p3.d, x17, x4
    mov x17, #24
    whilelo p4.d, x17, x4
    mov x2, x10
    mov x11, x13
    mov w12, #0
13:
    ld1d {za0h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za1h.d[w12, 0]}, p2/z, [x17]
    add x17, x2, #128
    ld1d {za2h.d[w12, 0]}, p3/z, [x17]
    add x17, x2, #192
    ld1d {za3h.d[w12, 0]}, p4/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 13b
    mov w12, #0
14:
    ld1d {za4h.d[w12, 0]}, p1/z, [x2]
    add x17, x2, #64
    ld1d {za5h.d[w12, 0]}, p2/z, [x17]
    add x17, x2, #128
    ld1d {za6h.d[w12, 0]}, p3/z, [x17]
    add x17, x2, #192
    ld1d {za7h.d[w12, 0]}, p4/z, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 11f
    add w12, w12, #1
    cmp w12, #8
    b.ne 14b
11:
    mov x0, x6
    mov x1, x7
    mov x3, x5
    cbz x3, 2f
    mov x17, #128
    cmp x13, #8
    b.gt 10f
    tbz x16, #3, 70f
    mov x17, #64
    b 70f
10:
    // Software-pipelined 2x-unrolled inner loop for full >8-row panels.
    // Preserves strict sequential k = 0..K-1 reduction order.
    ld1d {z0.d-z1.d}, pn12/z, [x0]
    ld1d {z4.d-z7.d}, pn8/z, [x1]
    add x0, x0, x17
    add x1, x1, x9
    subs x3, x3, #1
    b.eq 18f
    b 15f
.p2align 6
1:
    ld1d {z0.d-z1.d}, pn12/z, [x0]
    ld1d {z4.d-z7.d}, pn8/z, [x1]
    fmopa za0.d, p0/m, p0/m, z2.d, z16.d
    fmopa za1.d, p0/m, p0/m, z2.d, z17.d
    fmopa za2.d, p0/m, p0/m, z2.d, z18.d
    fmopa za3.d, p0/m, p0/m, z2.d, z19.d
    fmopa za4.d, p0/m, p0/m, z3.d, z16.d
    fmopa za5.d, p0/m, p0/m, z3.d, z17.d
    fmopa za6.d, p0/m, p0/m, z3.d, z18.d
    fmopa za7.d, p0/m, p0/m, z3.d, z19.d
    add x0, x0, x17
    add x1, x1, x9
    subs x3, x3, #1
    b.eq 18f
15:
    ld1d {z2.d-z3.d}, pn12/z, [x0]
    ld1d {z16.d-z19.d}, pn8/z, [x1]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z0.d, z6.d
    fmopa za3.d, p0/m, p0/m, z0.d, z7.d
    fmopa za4.d, p0/m, p0/m, z1.d, z4.d
    fmopa za5.d, p0/m, p0/m, z1.d, z5.d
    fmopa za6.d, p0/m, p0/m, z1.d, z6.d
    fmopa za7.d, p0/m, p0/m, z1.d, z7.d
    add x0, x0, x17
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 1b
    fmopa za0.d, p0/m, p0/m, z2.d, z16.d
    fmopa za1.d, p0/m, p0/m, z2.d, z17.d
    fmopa za2.d, p0/m, p0/m, z2.d, z18.d
    fmopa za3.d, p0/m, p0/m, z2.d, z19.d
    fmopa za4.d, p0/m, p0/m, z3.d, z16.d
    fmopa za5.d, p0/m, p0/m, z3.d, z17.d
    fmopa za6.d, p0/m, p0/m, z3.d, z18.d
    fmopa za7.d, p0/m, p0/m, z3.d, z19.d
    b 2f
18:
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z0.d, z6.d
    fmopa za3.d, p0/m, p0/m, z0.d, z7.d
    fmopa za4.d, p0/m, p0/m, z1.d, z4.d
    fmopa za5.d, p0/m, p0/m, z1.d, z5.d
    fmopa za6.d, p0/m, p0/m, z1.d, z6.d
    fmopa za7.d, p0/m, p0/m, z1.d, z7.d
    b 2f
70:
    ld1d {z0.d}, p0/z, [x0]
    ld1d {z4.d-z7.d}, pn8/z, [x1]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z0.d, z6.d
    fmopa za3.d, p0/m, p0/m, z0.d, z7.d
    add x0, x0, x17
    add x1, x1, x9
    subs x3, x3, #1
    b.ne 70b
2:
    mov x2, x10
    mov x11, x13
    mov w12, #0
    cmp x11, #16
    b.ne 3f
    // 2x-unrolled full 16-row C tile store (zero row-count checks).
301:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    mova z0.d, p0/m, za0h.d[w12, 1]
    mova z1.d, p0/m, za1h.d[w12, 1]
    mova z2.d, p0/m, za2h.d[w12, 1]
    mova z3.d, p0/m, za3h.d[w12, 1]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    add w12, w12, #2
    cmp w12, #8
    b.ne 301b
    mov w12, #0
302:
    mova z0.d, p0/m, za4h.d[w12, 0]
    mova z1.d, p0/m, za5h.d[w12, 0]
    mova z2.d, p0/m, za6h.d[w12, 0]
    mova z3.d, p0/m, za7h.d[w12, 0]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    mova z0.d, p0/m, za4h.d[w12, 1]
    mova z1.d, p0/m, za5h.d[w12, 1]
    mova z2.d, p0/m, za6h.d[w12, 1]
    mova z3.d, p0/m, za7h.d[w12, 1]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    add w12, w12, #2
    cmp w12, #8
    b.ne 302b
    b 12f
3:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 3b
    mov w12, #0
4:
    mova z0.d, p0/m, za4h.d[w12, 0]
    mova z1.d, p0/m, za5h.d[w12, 0]
    mova z2.d, p0/m, za6h.d[w12, 0]
    mova z3.d, p0/m, za7h.d[w12, 0]
    st1d {z0.d-z3.d}, pn8, [x2]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #8
    b.ne 4b
12:
    add x7, x7, x8
    add x10, x10, #256
    subs x4, x4, #32
    b.gt 7b
    tbnz x16, #6, 120f
    add x6, x6, x21
120:
    add x15, x15, x14, lsl #4
    subs x20, x20, #16
    b.gt 20b
    tbz x16, #6, 121f
    add sp, sp, #32
121:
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
