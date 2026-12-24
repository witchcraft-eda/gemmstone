// Private base-C-ABI streaming scatter, SVL=512 bits only.
// x0 packed C tiles, x1 output, x2 columns, x3 row bytes, x4 rows,
// x5 column stride (1 or 3), x6 accumulate. Only logical cells are accessed.
.arch_extension sme
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cbz x2, 80f
    cbz x4, 80f
    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart sm
    ptrue p0.s
    lsl x7, x5, #7
    cmp x5, #1
    b.eq 1f
    adr x14, 100f
    ldr p8, [x14]
    ldr p9, [x14, #1, mul vl]
    ldr p10, [x14, #2, mul vl]
    adr x14, 101f
    ld1w {z20.s}, p0/z, [x14, #0, mul vl]
    ld1w {z21.s}, p0/z, [x14, #1, mul vl]
    ld1w {z22.s}, p0/z, [x14, #2, mul vl]
    ld1w {z23.s}, p0/z, [x14, #3, mul vl]
    ld1w {z24.s}, p0/z, [x14, #4, mul vl]
    ld1w {z25.s}, p0/z, [x14, #5, mul vl]
    index z28.s, #0, #3
    mov z29.d, z28.d
    sub z29.s, z29.s, #32
1:
    mov x17, #32
    cmp x4, x17
    csel x10, x4, x17, lo
    mov x8, x2
    mov x9, x1
2:
    whilelo p1.s, xzr, x8
    mov x17, #16
    whilelo p2.s, x17, x8
    cmp x5, #1
    b.eq 3f
    add x14, x8, x8, lsl #1
    mov x17, #0
    whilelo p1.s, x17, x14
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #16
    whilelo p2.s, x17, x14
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #32
    whilelo p3.s, x17, x14
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #48
    whilelo p4.s, x17, x14
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #64
    whilelo p5.s, x17, x14
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #80
    whilelo p6.s, x17, x14
    and p6.b, p0/z, p6.b, p10.b
3:
    mov x11, x0
    mov x12, x9
    mov x13, x10
4:
    ld1w {z0.s}, p0/z, [x11]
    ld1w {z1.s}, p0/z, [x11, #1, mul vl]
    cbz x6, 6f
    cmp x5, #1
    b.ne 5f
    ld1w {z2.s}, p1/z, [x12]
    ld1w {z3.s}, p2/z, [x12, #1, mul vl]
    b 55f
5:
    ld1w {z10.s}, p1/z, [x12]
    ld1w {z11.s}, p2/z, [x12, #1, mul vl]
    ld1w {z12.s}, p3/z, [x12, #2, mul vl]
    ld1w {z13.s}, p4/z, [x12, #3, mul vl]
    ld1w {z14.s}, p5/z, [x12, #4, mul vl]
    ld1w {z15.s}, p6/z, [x12, #5, mul vl]
    tbl z2.s, {z10.s, z11.s}, z28.s
    tbl z16.s, {z12.s}, z29.s
    orr z2.d, z2.d, z16.d
    tbl z3.s, {z13.s, z14.s}, z28.s
    tbl z16.s, {z15.s}, z29.s
    orr z3.d, z3.d, z16.d
55:
    fadd z0.s, z0.s, z2.s
    fadd z1.s, z1.s, z3.s
6:
    cmp x5, #1
    b.ne 7f
    st1w {z0.s}, p1, [x12]
    st1w {z1.s}, p2, [x12, #1, mul vl]
    b 8f
7:
    tbl z10.s, {z0.s, z1.s}, z20.s
    tbl z11.s, {z0.s, z1.s}, z21.s
    tbl z12.s, {z0.s, z1.s}, z22.s
    tbl z13.s, {z0.s, z1.s}, z23.s
    tbl z14.s, {z0.s, z1.s}, z24.s
    tbl z15.s, {z0.s, z1.s}, z25.s
    st1w {z10.s}, p1, [x12]
    st1w {z11.s}, p2, [x12, #1, mul vl]
    st1w {z12.s}, p3, [x12, #2, mul vl]
    st1w {z13.s}, p4, [x12, #3, mul vl]
    st1w {z14.s}, p5, [x12, #4, mul vl]
    st1w {z15.s}, p6, [x12, #5, mul vl]
8:
    add x11, x11, #128
    add x12, x12, x3
    subs x13, x13, #1
    b.ne 4b
    add x0, x0, #4096
    add x9, x9, x7
    subs x8, x8, #32
    b.gt 2b
    add x1, x1, x3, lsl #5
    subs x4, x4, #32
    b.gt 1b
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
