// Private base-C-ABI SME2 BF16->FP32 2-way widening BFMOPA kernel, SVL=512 bits only.
// Computes C = alpha * A * B (accumulate == 0) or C += alpha * A * B (accumulate != 0)
// using 2x2 ZA tiles (za0.s..za3.s = 32x32 f32 output tile per panel pair).
//
// Arguments:
//   x0: packed A panels (ceil(rows/32) panels, each k_pairs * 128 bytes:
//       first 64B = rows 0..16 interleaved [a(r,2p), a(r,2p+1)],
//       next  64B = rows 16..32 interleaved [a(r,2p), a(r,2p+1)]).
//   x1: packed B panels (ceil(cols/32) panels, each k_pairs * 128 bytes:
//       first 64B = cols 0..16 interleaved [b(2p,j), b(2p+1,j)],
//       next  64B = cols 16..32 interleaved [b(2p,j), b(2p+1,j)]).
//   x2: row-contiguous C origin (col_stride == 1), f32.
//   x3: k_pairs = ceil(K / 2).
//   x4: logical columns N.
//   x5: C row stride in bytes.
//   x6: logical rows M.
//   x7: accumulate flag (0 = replace, nonzero = add into C).
//   s0: alpha (f32).
//
// Decline active/dormant SME state or SVL != 512 before touching inputs or output.
.arch_extension sme
.arch_extension sme2
.arch_extension bf16
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cbz x4, 80f
    cbz x6, 80f
    fmov w15, s0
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
    lsl x21, x3, #7
    mov x22, x0
    mov x23, x1
    mov x24, x2
    mov x14, x5
    mov x5, x3
    mov x16, x7
    smstart
    ptrue p0.s
    ptrue p5.h
    ptrue pn12.h
    dup z31.s, w15
    mov w17, #0x3f800000
    eor w15, w15, w17
20:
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
    mov x0, x6
    mov x1, x7
    mov x3, x5
    cbz x3, 2f
    cmp x13, #16
    b.le 70f
    cmp x3, #2
    b.lo 1f
10:
    ld1h {z0.h-z1.h}, pn12/z, [x0]
    ld1h {z2.h-z3.h}, pn12/z, [x1]
    ld1h {z4.h-z5.h}, pn12/z, [x0, #2, mul vl]
    ld1h {z6.h-z7.h}, pn12/z, [x1, #2, mul vl]
    bfmopa za0.s, p5/m, p5/m, z0.h, z2.h
    bfmopa za1.s, p5/m, p5/m, z0.h, z3.h
    bfmopa za2.s, p5/m, p5/m, z1.h, z2.h
    bfmopa za3.s, p5/m, p5/m, z1.h, z3.h
    bfmopa za0.s, p5/m, p5/m, z4.h, z6.h
    bfmopa za1.s, p5/m, p5/m, z4.h, z7.h
    bfmopa za2.s, p5/m, p5/m, z5.h, z6.h
    bfmopa za3.s, p5/m, p5/m, z5.h, z7.h
    addvl x0, x0, #4
    addvl x1, x1, #4
    sub x3, x3, #2
    cmp x3, #2
    b.hs 10b
    cbz x3, 2f
1:
    ld1h {z0.h-z1.h}, pn12/z, [x0]
    ld1h {z2.h-z3.h}, pn12/z, [x1]
    bfmopa za0.s, p5/m, p5/m, z0.h, z2.h
    bfmopa za1.s, p5/m, p5/m, z0.h, z3.h
    bfmopa za2.s, p5/m, p5/m, z1.h, z2.h
    bfmopa za3.s, p5/m, p5/m, z1.h, z3.h
    addvl x0, x0, #2
    addvl x1, x1, #2
    subs x3, x3, #1
    b.ne 1b
    b 2f
70:
    ld1h {z0.h}, p5/z, [x0]
    ld1h {z2.h-z3.h}, pn12/z, [x1]
    bfmopa za0.s, p5/m, p5/m, z0.h, z2.h
    bfmopa za1.s, p5/m, p5/m, z0.h, z3.h
    addvl x0, x0, #2
    addvl x1, x1, #2
    subs x3, x3, #1
    b.ne 70b
2:
    mov x2, x10
    mov x11, x13
    mov w12, #0
3:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    cbz w15, 31f
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
31:
    cbz x16, 32f
    ld1w {z4.s}, p1/z, [x2]
    add x17, x2, #64
    ld1w {z5.s}, p2/z, [x17]
    fadd z0.s, z0.s, z4.s
    fadd z1.s, z1.s, z5.s
32:
    st1w {z0.s}, p1, [x2]
    add x17, x2, #64
    st1w {z1.s}, p2, [x17]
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
    cbz w15, 41f
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
41:
    cbz x16, 42f
    ld1w {z4.s}, p1/z, [x2]
    add x17, x2, #64
    ld1w {z5.s}, p2/z, [x17]
    fadd z0.s, z0.s, z4.s
    fadd z1.s, z1.s, z5.s
42:
    st1w {z0.s}, p1, [x2]
    add x17, x2, #64
    st1w {z1.s}, p2, [x17]
    add x2, x2, x14
    subs x11, x11, #1
    b.eq 12f
    add w12, w12, #1
    cmp w12, #16
    b.ne 4b
12:
    add x7, x7, x21
    add x10, x10, #128
    subs x4, x4, #32
    b.gt 7b
    add x22, x22, x21
    add x24, x24, x14, lsl #5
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
