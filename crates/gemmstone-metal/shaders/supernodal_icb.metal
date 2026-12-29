// Caracal-style Static GPU Supernodal ICB Factorization Kernels (`supernodal_icb.metal`).
//
// Compiled with `DS_FLOAT2_MSL_HEADER` prepended and `fast_math = false` so both `Fp32` and
// ~48-bit `DoubleSingle` (`float2(hi, lo)`) kernels preserve exact IEEE-754 rounding.
//
// All per-pass parameter structs are bound via 256-byte-aligned `constant` buffer offsets (zero
// `setBytes`), enabling direct pre-encoding into a reusable `MTLIndirectCommandBuffer` (`ICB`)
// with explicit hardware `[cmd setBarrier]` wave synchronization.

struct IcbScatterEntry {
    uint flat_panel_offset;
    uint src_offset;
    uint mirror_offset;
    uint is_diag;
};

struct IcbZeroParams {
    uint total_panel_elems;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct IcbScatterParams {
    uint num_entries;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct IcbPotrfParams {
    uint panel_offset;
    uint width;
    uint ld;
    uint col_start;
};

struct IcbTrsmParams {
    uint panel_offset;
    uint width;
    uint ld;
    uint row_start;
    uint row_len;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct IcbSyrkGemmParams {
    uint src_panel_offset;
    uint src_m;
    uint src_w;
    uint src_p_start;
    uint src_p_end;
    uint dst_panel_offset;
    uint dst_m;
    uint dst_w;
    uint rel_map_offset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ---------------------------------------------------------------------------
// FP32 static supernodal ICB kernels
// ---------------------------------------------------------------------------

kernel void icb_zero_panels_f32(
    device float* panels [[buffer(0)]],
    device metal::atomic_uint* status [[buffer(1)]],
    constant IcbZeroParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        metal::atomic_store_explicit(&status[0], 0xFFFFFFFFu, metal::memory_order_relaxed);
    }

    if (gid < p.total_panel_elems) {
        panels[gid] = 0.0f;
    }
}

kernel void icb_scatter_lower_f32(
    device const float* input_vals [[buffer(0)]],
    device const IcbScatterEntry* entries [[buffer(1)]],
    device float* panels [[buffer(2)]],
    constant IcbScatterParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.num_entries) {
        return;
    }

    IcbScatterEntry e = entries[gid];
    float v = input_vals[e.src_offset];

    if (e.mirror_offset != 0xFFFFFFFFu) {
        float m = input_vals[e.mirror_offset];
        v = 0.5f * (v + m);
    }

    panels[e.flat_panel_offset] = v;
}

kernel void icb_potrf_diag_f32(
    device float* panels [[buffer(0)]],
    device metal::atomic_uint* status [[buffer(1)]],
    constant IcbPotrfParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_diag;
    threadgroup uint s_bad;

    if (tid == 0u) {
        s_bad = 0u;
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint base = p.panel_offset;
    uint ld = p.ld;
    uint w = p.width;

    for (uint j = 0u; j < w; ++j) {
        if (tid == 0u) {
            float d = panels[base + j * ld + j];

            if (!(d > 0.0f) || !metal::isfinite(d)) {
                s_bad = 1u;
                metal::atomic_fetch_min_explicit(
                    &status[0],
                    p.col_start + j,
                    metal::memory_order_relaxed);
                s_diag = 1.0f;
            } else {
                float r = metal::sqrt(d);
                panels[base + j * ld + j] = r;
                s_diag = r;
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);

        if (s_bad != 0u) {
            break;
        }

        float inv_diag = 1.0f / s_diag;

        for (uint r = j + 1u + tid; r < w; r += 64u) {
            panels[base + j * ld + r] = panels[base + j * ld + r] * inv_diag;
        }

        threadgroup_barrier(metal::mem_flags::mem_device);

        for (uint c = j + 1u; c < w; ++c) {
            float l_cj = panels[base + j * ld + c];

            for (uint r = c + tid; r < w; r += 64u) {
                float l_rj = panels[base + j * ld + r];
                panels[base + c * ld + r] = metal::fma(-l_rj, l_cj, panels[base + c * ld + r]);
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_device);
    }
}

kernel void icb_trsm_subblock_f32(
    device float* panels [[buffer(0)]],
    device const uint* status [[buffer(1)]],
    constant IcbTrsmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.row_len || status[0] != 0xFFFFFFFFu) {
        return;
    }

    uint base = p.panel_offset;
    uint ld = p.ld;
    uint w = p.width;
    uint row = w + p.row_start + gid;

    for (uint j = 0u; j < w; ++j) {
        float acc = panels[base + j * ld + row];

        for (uint k = 0u; k < j; ++k) {
            float x_rk = panels[base + k * ld + row];
            float l_jk = panels[base + k * ld + j];
            acc = metal::fma(-x_rk, l_jk, acc);
        }

        float diag = panels[base + j * ld + j];
        panels[base + j * ld + row] = acc / diag;
    }
}

kernel void icb_syrk_gemm_update_f32(
    device float* panels [[buffer(0)]],
    device const uint* rel_map [[buffer(1)]],
    device const uint* status [[buffer(2)]],
    constant IcbSyrkGemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r_top = p.src_p_end - p.src_p_start;
    uint r_tot = p.src_m - p.src_p_start;
    uint i = gid.x;
    uint j = gid.y;

    if (j >= r_top || i >= r_tot || i < j || status[0] != 0xFFFFFFFFu) {
        return;
    }

    uint src_base = p.src_panel_offset;
    uint src_m = p.src_m;
    uint src_w = p.src_w;
    uint src_r_i = p.src_p_start + i;
    uint src_r_j = p.src_p_start + j;

    float acc = 0.0f;

    for (uint q = 0u; q < src_w; ++q) {
        uint col_off = src_base + q * src_m;
        acc = metal::fma(panels[col_off + src_r_i], panels[col_off + src_r_j], acc);
    }

    uint dst_col = rel_map[p.rel_map_offset + j];
    uint dst_row = rel_map[p.rel_map_offset + i];
    uint dst_idx = p.dst_panel_offset + dst_col * p.dst_m + dst_row;
    panels[dst_idx] = panels[dst_idx] - acc;
}

// ---------------------------------------------------------------------------
// Double-Single (`float2`, ~48-bit) static supernodal ICB kernels
// ---------------------------------------------------------------------------

kernel void icb_zero_panels_ds(
    device float2* panels [[buffer(0)]],
    device metal::atomic_uint* status [[buffer(1)]],
    constant IcbZeroParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        metal::atomic_store_explicit(&status[0], 0xFFFFFFFFu, metal::memory_order_relaxed);
    }

    if (gid < p.total_panel_elems) {
        panels[gid] = float2(0.0f, 0.0f);
    }
}

kernel void icb_scatter_lower_ds(
    device const float2* input_vals [[buffer(0)]],
    device const IcbScatterEntry* entries [[buffer(1)]],
    device float2* panels [[buffer(2)]],
    constant IcbScatterParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.num_entries) {
        return;
    }

    IcbScatterEntry e = entries[gid];
    float2 v = input_vals[e.src_offset];

    if (e.mirror_offset != 0xFFFFFFFFu) {
        float2 m = input_vals[e.mirror_offset];
        v = ds_mul(float2(0.5f, 0.0f), ds_add(v, m));
    }

    panels[e.flat_panel_offset] = v;
}

kernel void icb_potrf_diag_ds(
    device float2* panels [[buffer(0)]],
    device metal::atomic_uint* status [[buffer(1)]],
    constant IcbPotrfParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float2 s_diag;
    threadgroup uint s_bad;

    if (tid == 0u) {
        s_bad = 0u;
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint base = p.panel_offset;
    uint ld = p.ld;
    uint w = p.width;

    for (uint j = 0u; j < w; ++j) {
        if (tid == 0u) {
            float2 d = panels[base + j * ld + j];

            if (!(d.x > 0.0f) || !metal::isfinite(d.x) || !metal::isfinite(d.y)) {
                s_bad = 1u;
                metal::atomic_fetch_min_explicit(
                    &status[0],
                    p.col_start + j,
                    metal::memory_order_relaxed);
                s_diag = float2(1.0f, 0.0f);
            } else {
                float2 r = ds_sqrt(d);
                panels[base + j * ld + j] = r;
                s_diag = r;
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);

        if (s_bad != 0u) {
            break;
        }

        for (uint r = j + 1u + tid; r < w; r += 64u) {
            panels[base + j * ld + r] = ds_div(panels[base + j * ld + r], s_diag);
        }

        threadgroup_barrier(metal::mem_flags::mem_device);

        for (uint c = j + 1u; c < w; ++c) {
            float2 l_cj = panels[base + j * ld + c];

            for (uint r = c + tid; r < w; r += 64u) {
                float2 l_rj = panels[base + j * ld + r];
                float2 cur = panels[base + c * ld + r];
                panels[base + c * ld + r] = ds_sub(cur, ds_mul(l_rj, l_cj));
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_device);
    }
}

kernel void icb_trsm_subblock_ds(
    device float2* panels [[buffer(0)]],
    device const uint* status [[buffer(1)]],
    constant IcbTrsmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.row_len || status[0] != 0xFFFFFFFFu) {
        return;
    }

    uint base = p.panel_offset;
    uint ld = p.ld;
    uint w = p.width;
    uint row = w + p.row_start + gid;

    for (uint j = 0u; j < w; ++j) {
        float2 acc = panels[base + j * ld + row];

        for (uint k = 0u; k < j; ++k) {
            float2 x_rk = panels[base + k * ld + row];
            float2 l_jk = panels[base + k * ld + j];
            acc = ds_sub(acc, ds_mul(x_rk, l_jk));
        }

        float2 diag = panels[base + j * ld + j];
        panels[base + j * ld + row] = ds_div(acc, diag);
    }
}

kernel void icb_syrk_gemm_update_ds(
    device float2* panels [[buffer(0)]],
    device const uint* rel_map [[buffer(1)]],
    device const uint* status [[buffer(2)]],
    constant IcbSyrkGemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r_top = p.src_p_end - p.src_p_start;
    uint r_tot = p.src_m - p.src_p_start;
    uint i = gid.x;
    uint j = gid.y;

    if (j >= r_top || i >= r_tot || i < j || status[0] != 0xFFFFFFFFu) {
        return;
    }

    uint src_base = p.src_panel_offset;
    uint src_m = p.src_m;
    uint src_w = p.src_w;
    uint src_r_i = p.src_p_start + i;
    uint src_r_j = p.src_p_start + j;

    float2 acc = float2(0.0f, 0.0f);

    for (uint q = 0u; q < src_w; ++q) {
        uint col_off = src_base + q * src_m;
        acc = ds_fma(panels[col_off + src_r_i], panels[col_off + src_r_j], acc);
    }

    uint dst_col = rel_map[p.rel_map_offset + j];
    uint dst_row = rel_map[p.rel_map_offset + i];
    uint dst_idx = p.dst_panel_offset + dst_col * p.dst_m + dst_row;
    panels[dst_idx] = ds_sub(panels[dst_idx], acc);
}
