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
    ptrue p0.d
    lsl x7, x5, #7
    cmp x5, #1
    b.eq 1f
    adr x14, 100f
    ldr p8, [x14]
    ldr p9, [x14, #1, mul vl]
    ldr p10, [x14, #2, mul vl]
    adr x14, 101f
    ld1d {z20.d}, p0/z, [x14, #0, mul vl]
    ld1d {z21.d}, p0/z, [x14, #1, mul vl]
    ld1d {z22.d}, p0/z, [x14, #2, mul vl]
    ld1d {z23.d}, p0/z, [x14, #3, mul vl]
    ld1d {z24.d}, p0/z, [x14, #4, mul vl]
    ld1d {z25.d}, p0/z, [x14, #5, mul vl]
    index z28.d, #0, #3
    mov z29.d, z28.d
    sub z29.d, z29.d, #16
1:
    mov x17, #32
    cmp x4, x17
    csel x10, x4, x17, lo
    mov x8, x2
    mov x9, x1
2:
    whilelo p1.d, xzr, x8
    mov x17, #8
    whilelo p2.d, x17, x8
    cmp x5, #1
    b.eq 3f
    add x14, x8, x8, lsl #1
    mov x17, #0
    whilelo p1.d, x17, x14
    and p1.b, p0/z, p1.b, p8.b
    mov x17, #8
    whilelo p2.d, x17, x14
    and p2.b, p0/z, p2.b, p9.b
    mov x17, #16
    whilelo p3.d, x17, x14
    and p3.b, p0/z, p3.b, p10.b
    mov x17, #24
    whilelo p4.d, x17, x14
    and p4.b, p0/z, p4.b, p8.b
    mov x17, #32
    whilelo p5.d, x17, x14
    and p5.b, p0/z, p5.b, p9.b
    mov x17, #40
    whilelo p6.d, x17, x14
    and p6.b, p0/z, p6.b, p10.b
3:
    mov x11, x0
    mov x12, x9
    mov x13, x10
4:
    ld1d {z0.d}, p0/z, [x11]
    ld1d {z1.d}, p0/z, [x11, #1, mul vl]
    cbz x6, 6f
    cmp x5, #1
    b.ne 5f
    ld1d {z2.d}, p1/z, [x12]
    ld1d {z3.d}, p2/z, [x12, #1, mul vl]
    b 55f
5:
    ld1d {z10.d}, p1/z, [x12]
    ld1d {z11.d}, p2/z, [x12, #1, mul vl]
    ld1d {z12.d}, p3/z, [x12, #2, mul vl]
    ld1d {z13.d}, p4/z, [x12, #3, mul vl]
    ld1d {z14.d}, p5/z, [x12, #4, mul vl]
    ld1d {z15.d}, p6/z, [x12, #5, mul vl]
    tbl z2.d, {z10.d, z11.d}, z28.d
    tbl z16.d, {z12.d}, z29.d
    orr z2.d, z2.d, z16.d
    tbl z3.d, {z13.d, z14.d}, z28.d
    tbl z16.d, {z15.d}, z29.d
    orr z3.d, z3.d, z16.d
55:
    fadd z0.d, z0.d, z2.d
    fadd z1.d, z1.d, z3.d
6:
    cmp x5, #1
    b.ne 7f
    st1d {z0.d}, p1, [x12]
    st1d {z1.d}, p2, [x12, #1, mul vl]
    b 8f
7:
    tbl z10.d, {z0.d, z1.d}, z20.d
    tbl z11.d, {z0.d, z1.d}, z21.d
    tbl z12.d, {z0.d, z1.d}, z22.d
    tbl z13.d, {z0.d, z1.d}, z23.d
    tbl z14.d, {z0.d, z1.d}, z24.d
    tbl z15.d, {z0.d, z1.d}, z25.d
    st1d {z10.d}, p1, [x12]
    st1d {z11.d}, p2, [x12, #1, mul vl]
    st1d {z12.d}, p3, [x12, #2, mul vl]
    st1d {z13.d}, p4, [x12, #3, mul vl]
    st1d {z14.d}, p5, [x12, #4, mul vl]
    st1d {z15.d}, p6, [x12, #5, mul vl]
8:
    add x11, x11, #128
    add x12, x12, x3
    subs x13, x13, #1
    b.ne 4b
    add x0, x0, #4096
    add x9, x9, x7
    subs x8, x8, #16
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
