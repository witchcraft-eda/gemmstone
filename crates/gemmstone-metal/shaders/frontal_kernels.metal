struct FrontalGemmF32Params {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint b_row_off;
    uint b_col_off;
    uint c_row_off;
    uint c_col_off;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct FrontalGemmDsParams {
    uint m;
    uint n;
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint b_row_off;
    uint b_col_off;
    uint c_row_off;
    uint c_col_off;
    float2 alpha;
    float2 beta;
};

struct FrontalSyrkF32Params {
    uint m;
    uint k;
    uint lda;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint c_row_off;
    uint c_col_off;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct FrontalSyrkDsParams {
    uint m;
    uint k;
    uint lda;
    uint ldc;
    uint a_row_off;
    uint a_col_off;
    uint c_row_off;
    uint c_col_off;
    float2 alpha;
    float2 beta;
};

struct FrontalTrsmParams {
    uint m;
    uint k;
    uint ldl;
    uint ldb;
    uint l_row_off;
    uint l_col_off;
    uint b_row_off;
    uint b_col_off;
};

static_assert(sizeof(FrontalGemmF32Params) == 64, "FrontalGemmF32Params size");
static_assert(sizeof(FrontalGemmDsParams) == 64, "FrontalGemmDsParams size");
static_assert(sizeof(FrontalSyrkF32Params) == 48, "FrontalSyrkF32Params size");
static_assert(sizeof(FrontalSyrkDsParams) == 48, "FrontalSyrkDsParams size");
static_assert(sizeof(FrontalTrsmParams) == 32, "FrontalTrsmParams size");

inline float2 frontal_ds_fma_fast(float2 a, float2 b, float2 c) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float p_c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float s = c.x + p_hi;
    float bb = s - c.x;
    float e = (c.x - (s - bb)) + (p_hi - bb);
    float t = e + (c.y + p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

inline float2 frontal_ds_fnma_fast(float2 a, float2 b, float2 c) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float p_c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    float s = c.x - p_hi;
    float bb = s - c.x;
    float e = (c.x - (s - bb)) - (p_hi + bb);
    float t = e + (c.y - p_c);
    float r_hi = s + t;
    float r_lo = t - (r_hi - s);
    return float2(r_hi, r_lo);
}

// Hardware `simdgroup_float8x8` FP32 GEMM: `32 × 32` output tile, `BK = 32`, `128` threads
// (`4` simdgroups, `2 × 2` grid of `16 × 16` simdgroup tiles), padded `+4` SRAM stride.
kernel void frontal_gemm_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant FrontalGemmF32Params& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;

    const uint lr = tid >> 5u;
    const uint lc = tid & 31u;

    metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint num_tiles = (p.k + 31u) / 32u;
    const uint b_col = tg_col + lc;

    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint a_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && a_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + a_col)]
                : 0.0f;

            const uint g_k = k0 + r;
            Bs[r][lc] = (g_k < p.k && b_col < p.n)
                ? b[ulong(p.b_row_off + g_k) * ulong(p.ldb) + ulong(p.b_col_off + b_col)]
                : 0.0f;
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            metal::simdgroup_float8x8 fa0;
            metal::simdgroup_float8x8 fa1;
            metal::simdgroup_float8x8 fb0;
            metal::simdgroup_float8x8 fb1;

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

    // Reuse `As` (`32 × 36`) as staging tile for coalesced bounds-guarded global stores.
    metal::simdgroup_store(acc00, &As[sg_row][sg_col], 36u);
    metal::simdgroup_store(acc01, &As[sg_row][sg_col + 8u], 36u);
    metal::simdgroup_store(acc10, &As[sg_row + 8u][sg_col], 36u);
    metal::simdgroup_store(acc11, &As[sg_row + 8u][sg_col + 8u], 36u);

    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (b_col < p.n) {
        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            if (g_row < p.m) {
                const ulong c_idx =
                    ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off + b_col);
                const float val = As[r][lc];
                if (p.beta == 0.0f) {
                    c[c_idx] = p.alpha * val;
                } else {
                    c[c_idx] = metal::fma(p.alpha, val, p.beta * c[c_idx]);
                }
            }
        }
    }
}

// `4 × 4` register-blocked `DoubleSingle` (`float2`) GEMM: `32 × 32` output tile per `8 × 8`
// threadgroup (`64` threads), `BK = 16`, padded `+1` SRAM stride.
kernel void frontal_gemm_ds(
    device const float2* a [[buffer(0)]],
    device const float2* b [[buffer(1)]],
    device float2* c [[buffer(2)]],
    constant FrontalGemmDsParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 As[32][17];
    threadgroup float2 Bs[16][33];

    const uint tid = lid.y * 8u + lid.x;
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint a_lr = tid >> 4u;
    const uint a_lc = tid & 15u;
    const uint b_lr = tid >> 5u;
    const uint b_lc = tid & 31u;
    const uint b_col = tg_col + b_lc;

    float2 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = float2(0.0f, 0.0f);
        }
    }

    const uint num_tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 16u;
        const uint a_col = k0 + a_lc;

        for (uint r = a_lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][a_lc] = (g_row < p.m && a_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + a_col)]
                : float2(0.0f, 0.0f);
        }

        for (uint r = b_lr; r < 16u; r += 2u) {
            const uint g_k = k0 + r;
            Bs[r][b_lc] = (g_k < p.k && b_col < p.n)
                ? b[ulong(p.b_row_off + g_k) * ulong(p.ldb) + ulong(p.b_col_off + b_col)]
                : float2(0.0f, 0.0f);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            float2 a_reg[4];
            float2 b_reg[4];

            a_reg[0] = As[lid.y][q];
            a_reg[1] = As[lid.y + 8u][q];
            a_reg[2] = As[lid.y + 16u][q];
            a_reg[3] = As[lid.y + 24u][q];

            b_reg[0] = Bs[q][lid.x];
            b_reg[1] = Bs[q][lid.x + 8u];
            b_reg[2] = Bs[q][lid.x + 16u];
            b_reg[3] = Bs[q][lid.x + 24u];

            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = frontal_ds_fma_fast(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const bool beta_zero = (p.beta.x == 0.0f && p.beta.y == 0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        const uint g_row = tg_row + lid.y + i * 8u;
        if (g_row >= p.m) {
            continue;
        }
        const ulong row_base = ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off);
        for (uint j = 0u; j < 4u; ++j) {
            const uint g_col = tg_col + lid.x + j * 8u;
            if (g_col < p.n) {
                const ulong c_idx = row_base + ulong(g_col);
                float2 scaled = ds_mul(p.alpha, acc[i][j]);
                if (beta_zero) {
                    c[c_idx] = scaled;
                } else {
                    c[c_idx] = ds_add(scaled, ds_mul(p.beta, c[c_idx]));
                }
            }
        }
    }
}

// Hardware `simdgroup_float8x8` lower-triangle FP32 SYRK: `32 × 32` output tile, `BK = 32`,
// `128` threads (`4` simdgroups), half-FLOP uniform upper-tile exit, padded `+4` SRAM stride.
kernel void frontal_syrk_lower_f32(
    device const float* a [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant FrontalSyrkF32Params& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float As[32][36];
    threadgroup float Bs[32][36];

    const bool diag_tile = (tg_id.x == tg_id.y);
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint sg_row = (sg_id >> 1u) * 16u;
    const uint sg_col = (sg_id & 1u) * 16u;
    const bool active_sg = !(diag_tile && sg_id == 1u);

    const uint lr = tid >> 5u;
    const uint lc = tid & 31u;

    metal::simdgroup_float8x8 acc00 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc01 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc10 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    metal::simdgroup_float8x8 acc11 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint num_tiles = (p.k + 31u) / 32u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 32u;
        const uint p_col = k0 + lc;

        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][lc] = (g_row < p.m && p_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                : 0.0f;
        }

        if (!diag_tile) {
            for (uint r = lr; r < 32u; r += 4u) {
                const uint g_col = tg_col + r;
                Bs[r][lc] = (g_col < p.m && p_col < p.k)
                    ? a[ulong(p.a_row_off + g_col) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                    : 0.0f;
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (active_sg) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                metal::simdgroup_float8x8 fa0;
                metal::simdgroup_float8x8 fa1;
                metal::simdgroup_float8x8 fb0;
                metal::simdgroup_float8x8 fb1;

                metal::simdgroup_load(fa0, &As[sg_row][kk], 36u);
                metal::simdgroup_load(fa1, &As[sg_row + 8u][kk], 36u);

                if (diag_tile) {
                    metal::simdgroup_load(fb0, &As[sg_col][kk], 36u, ulong2(0u, 0u), true);
                    metal::simdgroup_load(fb1, &As[sg_col + 8u][kk], 36u, ulong2(0u, 0u), true);
                } else {
                    metal::simdgroup_load(fb0, &Bs[sg_col][kk], 36u, ulong2(0u, 0u), true);
                    metal::simdgroup_load(fb1, &Bs[sg_col + 8u][kk], 36u, ulong2(0u, 0u), true);
                }

                metal::simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
                metal::simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
                metal::simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
                metal::simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (active_sg) {
        metal::simdgroup_store(acc00, &As[sg_row][sg_col], 36u);
        metal::simdgroup_store(acc01, &As[sg_row][sg_col + 8u], 36u);
        metal::simdgroup_store(acc10, &As[sg_row + 8u][sg_col], 36u);
        metal::simdgroup_store(acc11, &As[sg_row + 8u][sg_col + 8u], 36u);
    }

    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const uint g_col = tg_col + lc;
    if (g_col < p.m) {
        for (uint r = lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            if (g_row < p.m && g_row >= g_col) {
                const ulong c_idx =
                    ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off + g_col);
                const float val = As[r][lc];
                if (p.beta == 0.0f) {
                    c[c_idx] = p.alpha * val;
                } else {
                    c[c_idx] = metal::fma(p.alpha, val, p.beta * c[c_idx]);
                }
            }
        }
    }
}

// `4 × 4` register-blocked `DoubleSingle` (`float2`) lower-triangle SYRK: `32 × 32` output tile
// per `8 × 8` threadgroup (`64` threads), `BK = 16`, padded `+1` SRAM stride.
kernel void frontal_syrk_lower_ds(
    device const float2* a [[buffer(0)]],
    device float2* c [[buffer(1)]],
    constant FrontalSyrkDsParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    if (tg_id.x > tg_id.y) {
        return;
    }

    threadgroup float2 As[32][17];
    threadgroup float2 Bs[32][17];

    const bool diag_tile = (tg_id.x == tg_id.y);
    const uint tid = lid.y * 8u + lid.x;
    const uint tg_row = tg_id.y * 32u;
    const uint tg_col = tg_id.x * 32u;

    const uint a_lr = tid >> 4u;
    const uint a_lc = tid & 15u;

    float2 acc[4][4];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = float2(0.0f, 0.0f);
        }
    }

    const uint num_tiles = (p.k + 15u) / 16u;
    for (uint t = 0u; t < num_tiles; ++t) {
        const uint k0 = t * 16u;
        const uint p_col = k0 + a_lc;

        for (uint r = a_lr; r < 32u; r += 4u) {
            const uint g_row = tg_row + r;
            As[r][a_lc] = (g_row < p.m && p_col < p.k)
                ? a[ulong(p.a_row_off + g_row) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                : float2(0.0f, 0.0f);
        }

        if (!diag_tile) {
            for (uint r = a_lr; r < 32u; r += 4u) {
                const uint g_col = tg_col + r;
                Bs[r][a_lc] = (g_col < p.m && p_col < p.k)
                    ? a[ulong(p.a_row_off + g_col) * ulong(p.lda) + ulong(p.a_col_off + p_col)]
                    : float2(0.0f, 0.0f);
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint q = 0u; q < 16u; ++q) {
            float2 a_reg[4];
            float2 b_reg[4];

            a_reg[0] = As[lid.y][q];
            a_reg[1] = As[lid.y + 8u][q];
            a_reg[2] = As[lid.y + 16u][q];
            a_reg[3] = As[lid.y + 24u][q];

            if (diag_tile) {
                b_reg[0] = As[lid.x][q];
                b_reg[1] = As[lid.x + 8u][q];
                b_reg[2] = As[lid.x + 16u][q];
                b_reg[3] = As[lid.x + 24u][q];
            } else {
                b_reg[0] = Bs[lid.x][q];
                b_reg[1] = Bs[lid.x + 8u][q];
                b_reg[2] = Bs[lid.x + 16u][q];
                b_reg[3] = Bs[lid.x + 24u][q];
            }

            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = frontal_ds_fma_fast(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    const bool beta_zero = (p.beta.x == 0.0f && p.beta.y == 0.0f);
    for (uint i = 0u; i < 4u; ++i) {
        const uint g_row = tg_row + lid.y + i * 8u;
        if (g_row >= p.m) {
            continue;
        }
        const ulong row_base = ulong(p.c_row_off + g_row) * ulong(p.ldc) + ulong(p.c_col_off);
        for (uint j = 0u; j < 4u; ++j) {
            const uint g_col = tg_col + lid.x + j * 8u;
            if (g_col < p.m && g_row >= g_col) {
                const ulong c_idx = row_base + ulong(g_col);
                float2 scaled = ds_mul(p.alpha, acc[i][j]);
                if (beta_zero) {
                    c[c_idx] = scaled;
                } else {
                    c[c_idx] = ds_add(scaled, ds_mul(p.beta, c[c_idx]));
                }
            }
        }
    }
}

kernel void frontal_trsm_right_lower_trans_f32(
    device const float* l [[buffer(0)]],
    device float* b [[buffer(1)]],
    constant FrontalTrsmParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float Xs[16][17];
    threadgroup float Ls[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint num_ktiles = (p.k + 15u) / 16u;

    for (uint tb = 0u; tb < num_ktiles; ++tb) {
        const uint j0 = tb * 16u;
        const uint tile_cols = metal::min(16u, p.k - j0);
        const uint col_j = j0 + lid.x;

        float acc = (row < p.m && col_j < p.k)
            ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)]
            : 0.0f;

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k)
                ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + q0 + lid.x)]
                : 0.0f;
            Ls[lid.y][lid.x] = (j0 + lid.y < p.k && q0 + lid.x < p.k)
                ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + q0 + lid.x)]
                : 0.0f;

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = metal::fma(-Xs[lid.y][q], Ls[lid.x][q], acc);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Read strictly lower triangle of diagonal block `L_11`.
        Ls[lid.y][lid.x] = (j0 + lid.y < p.k && lid.x <= lid.y)
            ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + j0 + lid.x)]
            : 0.0f;
        Xs[lid.y][lid.x] = acc;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint jj = 0u; jj < tile_cols; ++jj) {
            if (lid.x == jj) {
                Xs[lid.y][jj] = Xs[lid.y][jj] / Ls[jj][jj];
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (lid.x > jj && lid.x < tile_cols) {
                Xs[lid.y][lid.x] = metal::fma(-Xs[lid.y][jj], Ls[lid.x][jj], Xs[lid.y][lid.x]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (row < p.m && col_j < p.k) {
            b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)] = Xs[lid.y][lid.x];
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_device);
    }
}

kernel void frontal_trsm_right_lower_trans_ds(
    device const float2* l [[buffer(0)]],
    device float2* b [[buffer(1)]],
    constant FrontalTrsmParams& p [[buffer(2)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 Xs[16][17];
    threadgroup float2 Ls[16][17];

    const uint row = tg_id.y * 16u + lid.y;
    const uint num_ktiles = (p.k + 15u) / 16u;

    for (uint tb = 0u; tb < num_ktiles; ++tb) {
        const uint j0 = tb * 16u;
        const uint tile_cols = metal::min(16u, p.k - j0);
        const uint col_j = j0 + lid.x;

        float2 acc = (row < p.m && col_j < p.k)
            ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)]
            : float2(0.0f, 0.0f);

        for (uint qb = 0u; qb < tb; ++qb) {
            const uint q0 = qb * 16u;

            Xs[lid.y][lid.x] = (row < p.m && q0 + lid.x < p.k)
                ? b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + q0 + lid.x)]
                : float2(0.0f, 0.0f);
            Ls[lid.y][lid.x] = (j0 + lid.y < p.k && q0 + lid.x < p.k)
                ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + q0 + lid.x)]
                : float2(0.0f, 0.0f);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 16u; ++q) {
                acc = frontal_ds_fnma_fast(Xs[lid.y][q], Ls[lid.x][q], acc);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Read strictly lower triangle of diagonal block `L_11`.
        Ls[lid.y][lid.x] = (j0 + lid.y < p.k && lid.x <= lid.y)
            ? l[ulong(p.l_row_off + j0 + lid.y) * ulong(p.ldl) + ulong(p.l_col_off + j0 + lid.x)]
            : float2(0.0f, 0.0f);
        Xs[lid.y][lid.x] = acc;

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint jj = 0u; jj < tile_cols; ++jj) {
            if (lid.x == jj) {
                Xs[lid.y][jj] = ds_div(Xs[lid.y][jj], Ls[jj][jj]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (lid.x > jj && lid.x < tile_cols) {
                Xs[lid.y][lid.x] = frontal_ds_fnma_fast(Xs[lid.y][jj], Ls[lid.x][jj], Xs[lid.y][lid.x]);
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        if (row < p.m && col_j < p.k) {
            b[ulong(p.b_row_off + row) * ulong(p.ldb) + ulong(p.b_col_off + col_j)] = Xs[lid.y][lid.x];
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_device);
    }
}
