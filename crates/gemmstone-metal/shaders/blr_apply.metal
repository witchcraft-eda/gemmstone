struct BlrLrTileDesc {
    uint row_start;
    uint row_len;
    uint col_start;
    uint col_len;
    uint rank;
    uint u_offset;
    uint v_offset;
    uint z_offset;
    uint is_fp16;
    float scale;
};

struct BlrDenseTileDesc {
    uint row_start;
    uint row_len;
    uint col_start;
    uint col_len;
    uint d_offset;
    uint is_fp16;
    float scale;
    uint _pad0;
};

struct BlrRowInfo {
    uint local_row;
    uint lr_ptr;
    uint lr_len;
    uint dense_ptr;
    uint dense_len;
    uint _pad0;
};

struct BlrApplyParams {
    uint nrows;
    uint ncols;
    uint batch;
    uint total_z_rows;
};

static_assert(sizeof(BlrLrTileDesc) == 40, "BlrLrTileDesc size");
static_assert(sizeof(BlrDenseTileDesc) == 32, "BlrDenseTileDesc size");
static_assert(sizeof(BlrRowInfo) == 24, "BlrRowInfo size");
static_assert(sizeof(BlrApplyParams) == 16, "BlrApplyParams size");

// Pass 1: Project every low-rank tile mode `q` against `X_perm` strictly in IEEE FP32
// (never TF32): `Z[z_row, b] = scale * sum_{lc=0..col_len} float(V[lc, q]) * X_perm[col_start + lc, b]`.
kernel void blr_lr_project_v(
    device const BlrLrTileDesc* lr_descs [[buffer(0)]],
    device const uint* z_to_tile [[buffer(1)]],
    device const uint* z_to_mode [[buffer(2)]],
    device const float* v_f32 [[buffer(3)]],
    device const half* v_f16 [[buffer(4)]],
    device const float* x_perm [[buffer(5)]],
    device float* z_buf [[buffer(6)]],
    constant BlrApplyParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint b = gid.x;
    const uint z_row = gid.y;

    if (b >= p.batch || z_row >= p.total_z_rows) {
        return;
    }

    const uint tile_id = z_to_tile[z_row];
    const uint q = z_to_mode[z_row];
    const BlrLrTileDesc td = lr_descs[tile_id];
    const ulong batch_u = ulong(p.batch);
    const ulong rank_u = ulong(td.rank);
    const ulong v_base = ulong(td.v_offset);

    float acc = 0.0f;

    if (td.is_fp16 == 0u) {
        for (uint lc = 0u; lc < td.col_len; ++lc) {
            const float v_val = v_f32[v_base + ulong(lc) * rank_u + ulong(q)];
            const float x_val = x_perm[ulong(td.col_start + lc) * batch_u + ulong(b)];
            acc = metal::fma(v_val, x_val, acc);
        }
    } else {
        for (uint lc = 0u; lc < td.col_len; ++lc) {
            const float v_val = float(v_f16[v_base + ulong(lc) * rank_u + ulong(q)]);
            const float x_val = x_perm[ulong(td.col_start + lc) * batch_u + ulong(b)];
            acc = metal::fma(v_val, x_val, acc);
        }
        acc *= td.scale;
    }

    z_buf[ulong(z_row) * batch_u + ulong(b)] = acc;
}

// Pass 2: Accumulate all dense and low-rank tiles contributing to row `gr` strictly in IEEE FP32
// (zero atomics, zero data races — each thread `(b, gr)` owns `Y_perm[gr, b]` exclusively).
kernel void blr_accum_rows(
    device const BlrRowInfo* row_info [[buffer(0)]],
    device const uint* row_dense_ids [[buffer(1)]],
    device const uint* row_lr_ids [[buffer(2)]],
    device const BlrDenseTileDesc* dense_descs [[buffer(3)]],
    device const BlrLrTileDesc* lr_descs [[buffer(4)]],
    device const float* d_f32 [[buffer(5)]],
    device const half* d_f16 [[buffer(6)]],
    device const float* u_f32 [[buffer(7)]],
    device const half* u_f16 [[buffer(8)]],
    device const float* x_perm [[buffer(9)]],
    device const float* z_buf [[buffer(10)]],
    device float* y_perm [[buffer(11)]],
    constant BlrApplyParams& p [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint b = gid.x;
    const uint gr = gid.y;

    if (b >= p.batch || gr >= p.nrows) {
        return;
    }

    const BlrRowInfo info = row_info[gr];
    const ulong batch_u = ulong(p.batch);
    const ulong local_r = ulong(info.local_row);
    float acc = 0.0f;

    // Accumulate dense tiles belonging to this row block.
    for (uint idx = 0u; idx < info.dense_len; ++idx) {
        const uint d_id = row_dense_ids[info.dense_ptr + idx];
        const BlrDenseTileDesc dd = dense_descs[d_id];
        const ulong d_row_off = ulong(dd.d_offset) + local_r * ulong(dd.col_len);

        if (dd.is_fp16 == 0u) {
            for (uint lc = 0u; lc < dd.col_len; ++lc) {
                const float d_val = d_f32[d_row_off + ulong(lc)];
                const float x_val = x_perm[ulong(dd.col_start + lc) * batch_u + ulong(b)];
                acc = metal::fma(d_val, x_val, acc);
            }
        } else {
            float tile_sum = 0.0f;
            for (uint lc = 0u; lc < dd.col_len; ++lc) {
                const float d_val = float(d_f16[d_row_off + ulong(lc)]);
                const float x_val = x_perm[ulong(dd.col_start + lc) * batch_u + ulong(b)];
                tile_sum = metal::fma(d_val, x_val, tile_sum);
            }
            acc = metal::fma(dd.scale, tile_sum, acc);
        }
    }

    // Accumulate low-rank tiles belonging to this row block.
    for (uint idx = 0u; idx < info.lr_len; ++idx) {
        const uint lr_id = row_lr_ids[info.lr_ptr + idx];
        const BlrLrTileDesc td = lr_descs[lr_id];
        const ulong u_row_off = ulong(td.u_offset) + local_r * ulong(td.rank);

        if (td.is_fp16 == 0u) {
            for (uint q = 0u; q < td.rank; ++q) {
                const float u_val = u_f32[u_row_off + ulong(q)];
                const float z_val = z_buf[ulong(td.z_offset + q) * batch_u + ulong(b)];
                acc = metal::fma(u_val, z_val, acc);
            }
        } else {
            for (uint q = 0u; q < td.rank; ++q) {
                const float u_val = float(u_f16[u_row_off + ulong(q)]);
                const float z_val = z_buf[ulong(td.z_offset + q) * batch_u + ulong(b)];
                acc = metal::fma(u_val, z_val, acc);
            }
        }
    }

    y_perm[ulong(gr) * batch_u + ulong(b)] = acc;
}
