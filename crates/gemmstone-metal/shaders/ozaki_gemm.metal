// Apple Silicon Metal INT8 (`i8 × i8 -> i32`), exact `simdgroup_half8x8 -> i32` batched Ozaki-II,
// and FP16 (`f16 × f16 -> f32`) tiled GEMM compute kernels.
//
// Uses explicit `metal::` prefixes and zero C++ headers for clean runtime compilation.

struct MetalInt8GemmParams {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint a_batch_stride;
    uint b_batch_stride;
    uint c_batch_stride;
    uint batch_count;
    uint accum;
    uint _pad;
};

struct MetalFp16GemmParams {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    float alpha;
    float beta;
};

static_assert(sizeof(MetalInt8GemmParams) == 48, "MetalInt8GemmParams ABI size");
static_assert(sizeof(MetalFp16GemmParams) == 32, "MetalFp16GemmParams ABI size");

// Direct integer tiled `i8 × i8 -> i32` GEMM (`32 × 32` output tile, `BK = 32`, `16 × 16 = 256`
// threads, each thread computing a `2 × 2` `int` subtile). Supports 3D batched dispatch via
// `tg_id.z` for multi-modulus Ozaki-II execution.
kernel void metal_gemm_i8_i32(
    device const char* a [[buffer(0)]],
    device const char* b [[buffer(1)]],
    device int* c [[buffer(2)]],
    constant MetalInt8GemmParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]])
{
    if (tg_id.z >= p.batch_count) {
        return;
    }

    threadgroup char As[32][36];
    threadgroup char Bs[32][36];

    const ulong a_base = ulong(tg_id.z) * ulong(p.a_batch_stride);
    const ulong b_base = ulong(tg_id.z) * ulong(p.b_batch_stride);
    const ulong c_base = ulong(tg_id.z) * ulong(p.c_batch_stride);

    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint tid = lid.y * 16u + lid.x; // 0..255
    const uint lr = tid >> 5u;            // 0..7
    const uint lc = tid & 31u;            // 0..31

    int acc00 = 0;
    int acc01 = 0;
    int acc10 = 0;
    int acc11 = 0;

    const uint num_tiles = (p.k + 31u) / 32u;
    const uint b_col = tg_col + lc;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint a_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 8u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && a_col < p.k)
                ? a[a_base + ulong(g_row) * ulong(p.lda) + ulong(a_col)]
                : char(0);

            const uint g_k = k0 + r;
            Bs[r][lc] = (g_k < p.k && b_col < p.n)
                ? b[b_base + ulong(g_k) * ulong(p.ldb) + ulong(b_col)]
                : char(0);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint r0 = lid.y;
        const uint r1 = lid.y + 16u;
        const uint c0 = lid.x;
        const uint c1 = lid.x + 16u;

        for (uint kk = 0u; kk < 32u; kk += 4u) {
            const int a0_0 = int(As[r0][kk + 0u]);
            const int a0_1 = int(As[r0][kk + 1u]);
            const int a0_2 = int(As[r0][kk + 2u]);
            const int a0_3 = int(As[r0][kk + 3u]);

            const int a1_0 = int(As[r1][kk + 0u]);
            const int a1_1 = int(As[r1][kk + 1u]);
            const int a1_2 = int(As[r1][kk + 2u]);
            const int a1_3 = int(As[r1][kk + 3u]);

            const int b0_0 = int(Bs[kk + 0u][c0]);
            const int b0_1 = int(Bs[kk + 1u][c0]);
            const int b0_2 = int(Bs[kk + 2u][c0]);
            const int b0_3 = int(Bs[kk + 3u][c0]);

            const int b1_0 = int(Bs[kk + 0u][c1]);
            const int b1_1 = int(Bs[kk + 1u][c1]);
            const int b1_2 = int(Bs[kk + 2u][c1]);
            const int b1_3 = int(Bs[kk + 3u][c1]);

            acc00 += a0_0 * b0_0 + a0_1 * b0_1 + a0_2 * b0_2 + a0_3 * b0_3;
            acc01 += a0_0 * b1_0 + a0_1 * b1_1 + a0_2 * b1_2 + a0_3 * b1_3;
            acc10 += a1_0 * b0_0 + a1_1 * b0_1 + a1_2 * b0_2 + a1_3 * b0_3;
            acc11 += a1_0 * b1_0 + a1_1 * b1_1 + a1_2 * b1_2 + a1_3 * b1_3;
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const uint g_r0 = tg_row + lid.y;
    const uint g_r1 = g_r0 + 16u;
    const uint g_c0 = tg_col + lid.x;
    const uint g_c1 = g_c0 + 16u;

    if (g_r0 < p.m) {
        if (g_c0 < p.n) {
            const ulong idx = c_base + ulong(g_r0) * ulong(p.ldc) + ulong(g_c0);
            c[idx] = (p.accum != 0u) ? (c[idx] + acc00) : acc00;
        }
        if (g_c1 < p.n) {
            const ulong idx = c_base + ulong(g_r0) * ulong(p.ldc) + ulong(g_c1);
            c[idx] = (p.accum != 0u) ? (c[idx] + acc01) : acc01;
        }
    }

    if (g_r1 < p.m) {
        if (g_c0 < p.n) {
            const ulong idx = c_base + ulong(g_r1) * ulong(p.ldc) + ulong(g_c0);
            c[idx] = (p.accum != 0u) ? (c[idx] + acc10) : acc10;
        }
        if (g_c1 < p.n) {
            const ulong idx = c_base + ulong(g_r1) * ulong(p.ldc) + ulong(g_c1);
            c[idx] = (p.accum != 0u) ? (c[idx] + acc11) : acc11;
        }
    }
}

// Hardware Apple Silicon `simdgroup_half8x8 × simdgroup_half8x8 -> simdgroup_float8x8` exact
// `i8 × i8 -> i32` GEMM (`32 × 32` tile, `BK = 32`, `128` threads = `4` simdgroups).
//
// Every signed `char` in `[-128, 127]` converts bit-exactly to `half` (11-bit mantissa), and
// accumulating at most `512` K-steps per flush (`512 * 128 * 128 = 2^23 < 2^24`) guarantees
// 100% bit-exact integer accumulation inside IEEE-754 `float` before flushing to `int` registers.
// Supports 3D batched dispatch (`tg_id.z` selects prime slice `0..batch_count`) for single-launch
// Ozaki-II multi-modulus execution!
kernel void metal_gemm_i8_simdgroup_i32(
    device const char* a [[buffer(0)]],
    device const char* b [[buffer(1)]],
    device int* c [[buffer(2)]],
    constant MetalInt8GemmParams& p [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.z >= p.batch_count) {
        return;
    }

    threadgroup half As[32][36];
    threadgroup half Bs[32][36];
    threadgroup float Stage[32][36];

    const ulong a_base = ulong(tg_id.z) * ulong(p.a_batch_stride);
    const ulong b_base = ulong(tg_id.z) * ulong(p.b_batch_stride);
    const ulong c_base = ulong(tg_id.z) * ulong(p.c_batch_stride);

    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;

    const uint lr = tid >> 5u; // 0..3
    const uint lc = tid & 31u; // 0..31
    const uint b_col = tg_col + lc;

    // Each of the 128 threads owns 8 output cells `(lr + 4*s, lc)` across K-chunks.
    int exact_i32[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Process K in exact `512`-step chunks (`16` tiles of `BK = 32`), flushing exact integer
    // `float` accumulators (`|val| <= 2^23 < 2^24`) into `exact_i32` after every chunk.
    for (uint k_chunk = 0u; k_chunk < p.k; k_chunk += 512u) {
        const uint k_end = metal::min(k_chunk + 512u, p.k);

        metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = k_chunk; k0 < k_end; k0 += 32u) {
            const uint a_col = k0 + lc;

            for (uint r = lr; r < 32u; r += 4u) {
                const uint g_row = tg_row + r;
                As[r][lc] = (g_row < p.m && a_col < k_end)
                    ? half(int(a[a_base + ulong(g_row) * ulong(p.lda) + ulong(a_col)]))
                    : half(0.0h);

                const uint g_k = k0 + r;
                Bs[r][lc] = (g_k < k_end && b_col < p.n)
                    ? half(int(b[b_base + ulong(g_k) * ulong(p.ldb) + ulong(b_col)]))
                    : half(0.0h);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                metal::simdgroup_half8x8 fa0;
                metal::simdgroup_half8x8 fa1;
                metal::simdgroup_half8x8 fb0;
                metal::simdgroup_half8x8 fb1;

                metal::simdgroup_load(fa0, &As[sg_row][kk], 36u);
                metal::simdgroup_load(fa1, &As[sg_row + 8u][kk], 36u);
                metal::simdgroup_load(fb0, &Bs[kk][sg_col], 36u);
                metal::simdgroup_load(fb1, &Bs[kk][sg_col + 8u], 36u);

                metal::simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
                metal::simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
                metal::simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
                metal::simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        metal::simdgroup_store(acc00, &Stage[sg_row][sg_col], 36u);
        metal::simdgroup_store(acc01, &Stage[sg_row][sg_col + 8u], 36u);
        metal::simdgroup_store(acc10, &Stage[sg_row + 8u][sg_col], 36u);
        metal::simdgroup_store(acc11, &Stage[sg_row + 8u][sg_col + 8u], 36u);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint s = 0u; s < 8u; ++s) {
            const uint r = lr + s * 4u;
            exact_i32[s] += int(metal::rint(Stage[r][lc]));
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (b_col < p.n) {
        for (uint s = 0u; s < 8u; ++s) {
            const uint g_row = tg_row + lr + s * 4u;

            if (g_row < p.m) {
                const ulong c_idx = c_base + ulong(g_row) * ulong(p.ldc) + ulong(b_col);

                if (p.accum != 0u) {
                    c[c_idx] += exact_i32[s];
                } else {
                    c[c_idx] = exact_i32[s];
                }
            }
        }
    }
}

// Hardware Apple Silicon `simdgroup_half8x8 × simdgroup_half8x8 -> simdgroup_float8x8` FP16
// tiled GEMM (`C = alpha * A * B + beta * C`, `32 × 32` tile, `BK = 32`, `128` threads).
kernel void metal_gemm_f16_f32(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant MetalFp16GemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As[32][36];
    threadgroup half Bs[32][36];
    threadgroup float Stage[32][36];

    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;

    const uint lr = tid >> 5u;
    const uint lc = tid & 31u;
    const uint b_col = tg_col + lc;

    metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint num_tiles = (p.k + 31u) / 32u;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint a_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && a_col < p.k)
                ? a[ulong(g_row) * ulong(p.lda) + ulong(a_col)]
                : half(0.0h);

            const uint g_k = k0 + r;
            Bs[r][lc] = (g_k < p.k && b_col < p.n)
                ? b[ulong(g_k) * ulong(p.ldb) + ulong(b_col)]
                : half(0.0h);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            metal::simdgroup_half8x8 fa0;
            metal::simdgroup_half8x8 fa1;
            metal::simdgroup_half8x8 fb0;
            metal::simdgroup_half8x8 fb1;

            metal::simdgroup_load(fa0, &As[sg_row][kk], 36u);
            metal::simdgroup_load(fa1, &As[sg_row + 8u][kk], 36u);
            metal::simdgroup_load(fb0, &Bs[kk][sg_col], 36u);
            metal::simdgroup_load(fb1, &Bs[kk][sg_col + 8u], 36u);

            metal::simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
            metal::simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
            metal::simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
            metal::simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    metal::simdgroup_store(acc00, &Stage[sg_row][sg_col], 36u);
    metal::simdgroup_store(acc01, &Stage[sg_row][sg_col + 8u], 36u);
    metal::simdgroup_store(acc10, &Stage[sg_row + 8u][sg_col], 36u);
    metal::simdgroup_store(acc11, &Stage[sg_row + 8u][sg_col + 8u], 36u);

    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (b_col < p.n) {
        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;

            if (g_row < p.m) {
                const ulong c_idx = ulong(g_row) * ulong(p.ldc) + ulong(b_col);
                const float val = Stage[r][lc];

                if (p.beta == 0.0f) {
                    c[c_idx] = p.alpha * val;
                } else {
                    c[c_idx] = metal::fma(p.alpha, val, p.beta * c[c_idx]);
                }
            }
        }
    }
}
