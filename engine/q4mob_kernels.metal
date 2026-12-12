#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Stage 3B Vectorized Quantized Matrix-Vector Kernels (T=1 and T=2 Batched)
// + Fused Batched MoE + FP16 Ping-Pong GDN + MTP Support
// ============================================================================

inline float bf16_to_f32(ushort bits) {
    uint u = uint(bits) << 16;
    return as_type<float>(u);
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

struct QMVParams {
    uint out_dim;
    uint in_dim;
    uint group_size;
    uint bits;
    uint batch_t;
};

// ============================================================================
// T=1 Vectorized QMV Kernels
// ============================================================================

kernel void qmv_q8(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);
    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint w4_stride = p.in_dim >> 4;

    device const uint4  *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * w4_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint4  *w1 = a1 ? (reinterpret_cast<device const uint4 *>(w) + ulong(r1) * w4_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (gs == 64u) {
        const uint g_off = lane >> 2;
        const uint sub = lane & 3u;
        for (uint g = g_off; g < ng; g += 8u) {
            const uint k4 = (g << 4) + (sub << 2);
            const float4 x0 = x4[k4], x1 = x4[k4 + 1u], x2 = x4[k4 + 2u], x3 = x4[k4 + 3u];
            const float4 sv = x0 + x1 + x2 + x3;
            const float sx = (sv.x + sv.y) + (sv.z + sv.w);
            const uint widx = (g << 2) + sub;
            {
                const uint4 wv = w0[widx];
                float d = dot(float4(as_type<uchar4>(wv.x)), x0) + dot(float4(as_type<uchar4>(wv.y)), x1)
                        + dot(float4(as_type<uchar4>(wv.z)), x2) + dot(float4(as_type<uchar4>(wv.w)), x3);
                acc0 = fma(d, bf16_to_f32(s0[g]), fma(sx, bf16_to_f32(b0[g]), acc0));
            }
            if (a1) {
                const uint4 wv = w1[widx];
                float d = dot(float4(as_type<uchar4>(wv.x)), x0) + dot(float4(as_type<uchar4>(wv.y)), x1)
                        + dot(float4(as_type<uchar4>(wv.z)), x2) + dot(float4(as_type<uchar4>(wv.w)), x3);
                acc1 = fma(d, bf16_to_f32(s1[g]), fma(sx, bf16_to_f32(b1[g]), acc1));
            }
        }
    } else {
        const uint g_off = lane >> 3;
        const uint sub = lane & 7u;
        for (uint g = g_off; g < ng; g += 4u) {
            const uint k4 = (g << 5) + (sub << 2);
            const float4 x0 = x4[k4], x1 = x4[k4 + 1u], x2 = x4[k4 + 2u], x3 = x4[k4 + 3u];
            const float4 sv = x0 + x1 + x2 + x3;
            const float sx = (sv.x + sv.y) + (sv.z + sv.w);
            const uint widx = (g << 3) + sub;
            {
                const uint4 wv = w0[widx];
                float d = dot(float4(as_type<uchar4>(wv.x)), x0) + dot(float4(as_type<uchar4>(wv.y)), x1)
                        + dot(float4(as_type<uchar4>(wv.z)), x2) + dot(float4(as_type<uchar4>(wv.w)), x3);
                acc0 = fma(d, bf16_to_f32(s0[g]), fma(sx, bf16_to_f32(b0[g]), acc0));
            }
            if (a1) {
                const uint4 wv = w1[widx];
                float d = dot(float4(as_type<uchar4>(wv.x)), x0) + dot(float4(as_type<uchar4>(wv.y)), x1)
                        + dot(float4(as_type<uchar4>(wv.z)), x2) + dot(float4(as_type<uchar4>(wv.w)), x3);
                acc1 = fma(d, bf16_to_f32(s1[g]), fma(sx, bf16_to_f32(b1[g]), acc1));
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[r0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[r1] = acc1;
    }
}

inline float unpack_q4_dot16(uint2 wv, float4 a0, float4 a1, float4 a2, float4 a3) {
    const uint u0 = wv.x;
    const uint u1 = wv.y;
    const float4 f0 = float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu));
    const float4 f1 = float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float((u0 >> 28) & 0xFu));
    const float4 f2 = float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu));
    const float4 f3 = float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float((u1 >> 28) & 0xFu));
    return dot(f0, a0) + dot(f1, a1) + dot(f2, a2) + dot(f3, a3);
}

// Coalesced 8-byte uint2 zero-barrier L1-direct Q4 QMV for T=1 (2 rows/sg = 8 rows/TG, supports gs=64 & gs=128)
kernel void qmv_q4(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint w2_stride = p.in_dim >> 4; // 16 nibbles per uint2

    device const uint2  *w0 = reinterpret_cast<device const uint2 *>(w) + ulong(r0) * w2_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint2  *w1 = a1 ? (reinterpret_cast<device const uint2 *>(w) + ulong(r1) * w2_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;
        const float4 a0 = x4[k4], a1v = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
        const float4 sa = a0 + a1v + a2 + a3;
        const float xsum = (sa.x + sa.y) + (sa.z + sa.w);
        {
            const float d = unpack_q4_dot16(w0[widx], a0, a1v, a2, a3);
            acc0 = fma(d, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(b0[g]), acc0));
        }
        if (a1) {
            const float d = unpack_q4_dot16(w1[widx], a0, a1v, a2, a3);
            acc1 = fma(d, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(b1[g]), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[r0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[r1] = acc1;
    }
}

inline float unpack_q6_dot16(uint u0, uint u1, uint u2, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 f0 = float4(float(u0 & 0x3Fu), float((u0 >> 6) & 0x3Fu), float((u0 >> 12) & 0x3Fu), float((u0 >> 18) & 0x3Fu));
    float4 f1 = float4(float((u0 >> 24) & 0x3Fu), float(((u0 >> 30) | (u1 << 2)) & 0x3Fu), float((u1 >> 4) & 0x3Fu), float((u1 >> 10) & 0x3Fu));
    float4 f2 = float4(float((u1 >> 16) & 0x3Fu), float((u1 >> 22) & 0x3Fu), float(((u1 >> 28) | (u2 << 4)) & 0x3Fu), float((u2 >> 2) & 0x3Fu));
    float4 f3 = float4(float((u2 >> 8) & 0x3Fu), float((u2 >> 14) & 0x3Fu), float((u2 >> 20) & 0x3Fu), float((u2 >> 26) & 0x3Fu));
    return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
}

kernel void qmv_q6(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint u32_row = (p.in_dim * 3u) >> 4;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);

    device const uint   *w0 = reinterpret_cast<device const uint *>(w) + ulong(r0) * u32_row;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint   *w1 = a1 ? (reinterpret_cast<device const uint *>(w) + ulong(r1) * u32_row) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint u32_per_g = (gs == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const float4 a0 = x4[k4], a1v = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
        const float4 sv = a0 + a1v + a2 + a3;
        const float xsum = (sv.x + sv.y) + (sv.z + sv.w);
        const uint uoff = g * u32_per_g + sub * 3u;
        {
            float d = unpack_q6_dot16(w0[uoff], w0[uoff + 1u], w0[uoff + 2u], a0, a1v, a2, a3);
            acc0 = fma(d, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(b0[g]), acc0));
        }
        if (a1) {
            float d = unpack_q6_dot16(w1[uoff], w1[uoff + 1u], w1[uoff + 2u], a0, a1v, a2, a3);
            acc1 = fma(d, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(b1[g]), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[r0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[r1] = acc1;
    }
}

kernel void mv_bf16(
    device const float  *x       [[buffer(0)]],
    device const ushort *w       [[buffer(1)]],
    device float        *y       [[buffer(2)]],
    constant uint       &out_dim [[buffer(3)]],
    constant uint       &in_dim  [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint in8 = in_dim >> 3;
    const uint row = tgid * 4u + sg_id;
    if (row >= out_dim) return;
    device const uint4  *wr = reinterpret_cast<device const uint4 *>(w) + ulong(row) * in8;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc = 0.0f;
    for (uint i = lane; i < in8; i += 32u) {
        uint4 wv = wr[i];
        float4 fa = float4(bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16),
                           bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16));
        float4 fb = float4(bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16),
                           bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16));
        acc += dot(x4[i * 2u], fa) + dot(x4[i * 2u + 1u], fb);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[row] = acc;
}

kernel void residual_add(
    device float       *x      [[buffer(0)]],
    device const float *branch [[buffer(1)]],
    constant uint      &n      [[buffer(2)]],
    uint tid                   [[thread_position_in_grid]]
) {
    if (tid < n) x[tid] += branch[tid];
}

kernel void add_bias_bf16(
    device float        *y       [[buffer(0)]],
    device const ushort *bias    [[buffer(1)]],
    constant uint       &out_dim [[buffer(2)]],
    constant uint       &T       [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint b = gid.y;
    if (d < out_dim && b < T) {
        y[ulong(b) * out_dim + d] += bf16_to_f32(bias[d]);
    }
}

// ============================================================================
// T=2 Batched QMV Kernels (reads EVERY weight matrix ONCE for BOTH tokens!)
// Input x: [2, in_dim], Output y: [2, out_dim]
// ============================================================================

kernel void qmv_q8_t2(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 xs0[512];
    threadgroup float4 xs1[512]; // 16 KB total SRAM
    const uint row = tgid * 4 + sg_id;
    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const bool active = (row < p.out_dim);

    device const uchar4 *wr4 = active ? reinterpret_cast<device const uchar4 *>(w + ulong(row) * p.in_dim) : nullptr;
    device const ushort *sr  = active ? (scales + ulong(row) * ng) : nullptr;
    device const ushort *br  = active ? (biases + ulong(row) * ng) : nullptr;
    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = reinterpret_cast<device const float4 *>(x + p.in_dim);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tile = 0; tile < p.in_dim; tile += 2048) {
        const uint tile_len = min(2048u, p.in_dim - tile);
        const uint tile_v4 = tile_len >> 2;
        const uint x4_base = tile >> 2;
        for (uint i = tid; i < tile_v4; i += 128) {
            xs0[i] = x4_0[x4_base + i];
            xs1[i] = x4_1[x4_base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            const uint tile_g0 = tile / gs;
            const uint tile_ng = tile_len / gs;
            if (gs == 64) {
                const uint half_g = lane >> 4;
                const uint j4 = lane & 15;
                for (uint g2 = 0; g2 < tile_ng; g2 += 2) {
                    const uint lg = g2 + half_g;
                    const uint g = tile_g0 + lg;
                    const float sc = bf16_to_f32(sr[g]);
                    const float bi = bf16_to_f32(br[g]);
                    const uchar4 wv = wr4[g * 16 + j4];
                    const float4 wf = float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w));
                    const float4 xv0 = xs0[lg * 16 + j4];
                    const float4 xv1 = xs1[lg * 16 + j4];
                    float g0 = dot(xv0, wf);
                    float s0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
                    acc0 = fma(g0, sc, fma(s0, bi, acc0));
                    float g1 = dot(xv1, wf);
                    float s1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
                    acc1 = fma(g1, sc, fma(s1, bi, acc1));
                }
            } else {
                for (uint lg = 0; lg < tile_ng; ++lg) {
                    const uint g = tile_g0 + lg;
                    const float sc = bf16_to_f32(sr[g]);
                    const float bi = bf16_to_f32(br[g]);
                    const uchar4 wv = wr4[g * 32 + lane];
                    const float4 wf = float4(float(wv.x), float(wv.y), float(wv.z), float(wv.w));
                    const float4 xv0 = xs0[lg * 32 + lane];
                    const float4 xv1 = xs1[lg * 32 + lane];
                    float g0 = dot(xv0, wf);
                    float s0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
                    acc0 = fma(g0, sc, fma(s0, bi, acc0));
                    float g1 = dot(xv1, wf);
                    float s1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
                    acc1 = fma(g1, sc, fma(s1, bi, acc1));
                }
            }
        }
        if (tile + 2048 < p.in_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (active) {
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0) {
            y[row] = acc0;
            y[p.out_dim + row] = acc1;
        }
    }
}

// T=2 batched 6-bit lm_head [248320, 2048]: reads 6-bit weights ONCE for BOTH tokens!
kernel void qmv_q6_t2(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 xs0[512];
    threadgroup float4 xs1[512];
    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = reinterpret_cast<device const float4 *>(x + p.in_dim);
    const uint v4_n = p.in_dim >> 2;
    for (uint i = tid; i < v4_n; i += 128) {
        xs0[i] = x4_0[i];
        xs1[i] = x4_1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid * 4 + sg_id;
    if (row >= p.out_dim) return;

    const uint ng = p.in_dim >> 6;
    const uint packed_row = (p.in_dim * 3) >> 2;
    device const uchar  *wr = w + ulong(row) * packed_row;
    device const ushort *sr = scales + ulong(row) * ng;
    device const ushort *br = biases + ulong(row) * ng;

    const uint half_g = lane >> 4;
    const uint t = lane & 15;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g2 = 0; g2 < ng; g2 += 2) {
        const uint g = g2 + half_g;
        const uint p_idx = g * 48 + t * 3;
        uint c0 = uint(wr[p_idx]);
        uint c1 = uint(wr[p_idx + 1]);
        uint c2 = uint(wr[p_idx + 2]);
        float4 wf = float4(
            float(c0 & 0x3Fu),
            float(((c0 >> 6) | (c1 << 2)) & 0x3Fu),
            float(((c1 >> 4) | (c2 << 4)) & 0x3Fu),
            float(c2 >> 2)
        );
        float sc = bf16_to_f32(sr[g]);
        float bi = bf16_to_f32(br[g]);

        float4 xv0 = xs0[g * 16 + t];
        float s0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        acc0 = fma(dot(xv0, wf), sc, fma(s0, bi, acc0));

        float4 xv1 = xs1[g * 16 + t];
        float s1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
        acc1 = fma(dot(xv1, wf), sc, fma(s1, bi, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[row] = acc0;
        y[p.out_dim + row] = acc1;
    }
}

// T=2 batched BF16 router [256, 2048]
kernel void mv_bf16_t2(
    device const float  *x       [[buffer(0)]],
    device const ushort *w       [[buffer(1)]],
    device float        *y       [[buffer(2)]],
    constant uint       &out_dim [[buffer(3)]],
    constant uint       &in_dim  [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float4 xs0[512];
    threadgroup float4 xs1[512];
    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = reinterpret_cast<device const float4 *>(x + in_dim);
    const uint v4_n = in_dim >> 2;
    for (uint i = tid; i < v4_n; i += 128) {
        xs0[i] = x4_0[i];
        xs1[i] = x4_1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid * 4 + sg_id;
    if (row >= out_dim) return;
    device const ushort4 *wr4 = reinterpret_cast<device const ushort4 *>(w + ulong(row) * in_dim);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < v4_n; i += 32) {
        ushort4 wv = wr4[i];
        float4 wf = float4(bf16_to_f32(wv.x), bf16_to_f32(wv.y), bf16_to_f32(wv.z), bf16_to_f32(wv.w));
        acc0 += dot(xs0[i], wf);
        acc1 += dot(xs1[i], wf);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[row] = acc0;
        y[out_dim + row] = acc1;
    }
}

// ============================================================================
// Fused Batched MoE Kernels (T=1 and T=2)
// ============================================================================

struct MoeExpertParams {
    uint slots[16];
    float weights[16];
    uint fmt[16]; // 0 = hot Q4, 1 = cold Hadamard-128 Q2 gu + Q3 down
    uint expert_stride;
    uint gw_off, gs_off, gb_off;
    uint uw_off, us_off, ub_off;
    uint dw_off, ds_off, db_off;
    uint c_gw_off, c_gs_off, c_gb_off;
    uint c_uw_off, c_us_off, c_ub_off;
    uint c_dw_off, c_ds_off, c_db_off;
    uint hidden_dim;
    uint moe_inter;
    uint top_k;
    uint group_size; // 64 or 128
    uint flags;      // bit0: has_shared_expert, bit1: has_shared_gate
    uint k_begin;
    uint k_end;
    uint accum_mode; // 0 = write shared + routed, 1 = add routed onto branch
};

inline void unpack_q2_16(uint wv, thread float4 &f0, thread float4 &f1, thread float4 &f2, thread float4 &f3) {
    f0 = float4(float(wv & 3u), float((wv >> 2) & 3u), float((wv >> 4) & 3u), float((wv >> 6) & 3u));
    f1 = float4(float((wv >> 8) & 3u), float((wv >> 10) & 3u), float((wv >> 12) & 3u), float((wv >> 14) & 3u));
    f2 = float4(float((wv >> 16) & 3u), float((wv >> 18) & 3u), float((wv >> 20) & 3u), float((wv >> 22) & 3u));
    f3 = float4(float((wv >> 24) & 3u), float((wv >> 26) & 3u), float((wv >> 28) & 3u), float((wv >> 30) & 3u));
}

inline void unpack_q3_16(uint u0, uint u1, uint u2, thread float4 &f0, thread float4 &f1, thread float4 &f2, thread float4 &f3) {
    f0 = float4(float(u0 & 7u), float((u0 >> 3) & 7u), float((u0 >> 6) & 7u), float((u0 >> 9) & 7u));
    f1 = float4(float((u0 >> 12) & 7u), float(((u0 >> 15) | (u1 << 1)) & 7u), float((u1 >> 2) & 7u), float((u1 >> 5) & 7u));
    f2 = float4(float((u1 >> 8) & 7u), float((u1 >> 11) & 7u), float(((u1 >> 14) | (u2 << 2)) & 7u), float((u2 >> 1) & 7u));
    f3 = float4(float((u2 >> 4) & 7u), float((u2 >> 7) & 7u), float((u2 >> 10) & 7u), float((u2 >> 13) & 7u));
}

// D33: down_proj of a compressed expert. fmt 1 = Q3 (16 values in 3 x u16), fmt 2 = Q2 (16 values in one u32).
// off3 is the Q3 word offset row * (3*inter/16) + 3*j; the Q2 word for the same 16 values is j-th u32 of the row,
// i.e. u16 offset 2 * (off3 / 3), so every kernel keeps its Q3 indexing and one uniform branch picks the format.
inline void unpack_cold_dn16(device const ushort *dw, ulong off3, uint fmt,
                             thread float4 &f0, thread float4 &f1, thread float4 &f2, thread float4 &f3) {
    if (fmt == 2u) {
        const ulong o = (off3 / 3ul) * 2ul;
        unpack_q2_16(uint(dw[o]) | (uint(dw[o + 1ul]) << 16), f0, f1, f2, f3);
    } else {
        unpack_q3_16(dw[off3], dw[off3 + 1u], dw[off3 + 2u], f0, f1, f2, f3);
    }
}

// Normalized 128-wide Walsh-Hadamard transform: y = x @ H128 (grid = (num_blocks_128, 1, 1), TPB = 128)
kernel void hadamard128_rotate(
    device const float *src [[buffer(0)]],
    device float       *dst [[buffer(1)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[128];
    const uint base = tgid * 128u;
    float v = src[base + tid];
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float other = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + other) : (other - v);
    }
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + other) : (other - v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + other) : (other - v);
    }
    dst[base + tid] = v * 0.08838834764831845f;
}

// In-place H128 rotation of h_all for cold experts (T=1): grid = (moe_inter/128, top_k, 1), TPB = 128
kernel void hadamard128_rotate_h_t1(
    device float             *h_all [[buffer(0)]],
    constant MoeExpertParams &p     [[buffer(1)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint k = tgid.y;
    if (k < p.k_begin || k >= p.k_end || p.fmt[k] == 0u) return;
    threadgroup float sm[128];
    const uint base = k * p.moe_inter + tgid.x * 128u;
    float v = h_all[base + tid];
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float other = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + other) : (other - v);
    }
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + other) : (other - v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + other) : (other - v);
    }
    h_all[base + tid] = v * 0.08838834764831845f;
}

struct MoeExpertParamsT2 {
    uint slots[16];     // [0..7] for t0, [8..15] for t1
    float weights[16];  // [0..7] for t0, [8..15] for t1
    uint expert_stride;
    uint gw_off, gs_off, gb_off;
    uint uw_off, us_off, ub_off;
    uint dw_off, ds_off, db_off;
};

kernel void moe_experts_gate_up_swiglu(
    device const float       *x        [[buffer(0)]],
    device const uchar       *exp_pool [[buffer(1)]],
    device float             *h_all    [[buffer(2)]],
    constant MoeExpertParams &p        [[buffer(3)]],
    device const float       *x_had    [[buffer(4)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint k = p.k_begin + tgid.y;
    if (k >= p.k_end || p.weights[k] == 0.0f) return;
    const uint row = tgid.x * 4u + sg_id;
    if (row >= p.moe_inter) return;

    const uint gs_sz = p.group_size;
    const uint ng_in = p.hidden_dim / gs_sz;
    const uint w_stride = p.hidden_dim >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    const bool is_cold = (p.fmt[k] != 0u);
    device const uchar *ebase = exp_pool + ulong(p.slots[k]) * ulong(p.expert_stride);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(is_cold ? x_had : x);
    float acc_g = 0.0f, acc_u = 0.0f;

    if (!is_cold) {
        device const uint2  *gw = reinterpret_cast<device const uint2 *>(ebase + p.gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.gb_off) + ulong(row) * ng_in;
        device const uint2  *uw = reinterpret_cast<device const uint2 *>(ebase + p.uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;
            const float4 a0 = x4[k4], a1 = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
            const float4 sv = a0 + a1 + a2 + a3;
            const float xsum = (sv.x + sv.y) + (sv.z + sv.w);

            uint2 bg = gw[widx];
            float4 g0 = float4(float(bg.x & 0xFu), float((bg.x >> 4) & 0xFu), float((bg.x >> 8) & 0xFu), float((bg.x >> 12) & 0xFu));
            float4 g1 = float4(float((bg.x >> 16) & 0xFu), float((bg.x >> 20) & 0xFu), float((bg.x >> 24) & 0xFu), float((bg.x >> 28) & 0xFu));
            float4 g2 = float4(float(bg.y & 0xFu), float((bg.y >> 4) & 0xFu), float((bg.y >> 8) & 0xFu), float((bg.y >> 12) & 0xFu));
            float4 g3 = float4(float((bg.y >> 16) & 0xFu), float((bg.y >> 20) & 0xFu), float((bg.y >> 24) & 0xFu), float((bg.y >> 28) & 0xFu));
            acc_g = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), bf16_to_f32(gs[g]), fma(xsum, bf16_to_f32(gb[g]), acc_g));

            uint2 bu = uw[widx];
            float4 u0 = float4(float(bu.x & 0xFu), float((bu.x >> 4) & 0xFu), float((bu.x >> 8) & 0xFu), float((bu.x >> 12) & 0xFu));
            float4 u1 = float4(float((bu.x >> 16) & 0xFu), float((bu.x >> 20) & 0xFu), float((bu.x >> 24) & 0xFu), float((bu.x >> 28) & 0xFu));
            float4 u2 = float4(float(bu.y & 0xFu), float((bu.y >> 4) & 0xFu), float((bu.y >> 8) & 0xFu), float((bu.y >> 12) & 0xFu));
            float4 u3 = float4(float((bu.y >> 16) & 0xFu), float((bu.y >> 20) & 0xFu), float((bu.y >> 24) & 0xFu), float((bu.y >> 28) & 0xFu));
            acc_u = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), bf16_to_f32(us[g]), fma(xsum, bf16_to_f32(ub[g]), acc_u));
        }
    } else {
        device const uint   *gw = reinterpret_cast<device const uint *>(ebase + p.c_gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.c_gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.c_gb_off) + ulong(row) * ng_in;
        device const uint   *uw = reinterpret_cast<device const uint *>(ebase + p.c_uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.c_us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.c_ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;
            const float4 a0 = x4[k4], a1 = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
            const float4 sv = a0 + a1 + a2 + a3;
            const float xsum = (sv.x + sv.y) + (sv.z + sv.w);

            float4 g0, g1, g2, g3, u0, u1, u2, u3;
            unpack_q2_16(gw[widx], g0, g1, g2, g3);
            acc_g = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), bf16_to_f32(gs[g]), fma(xsum, bf16_to_f32(gb[g]), acc_g));
            unpack_q2_16(uw[widx], u0, u1, u2, u3);
            acc_u = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), bf16_to_f32(us[g]), fma(xsum, bf16_to_f32(ub[g]), acc_u));
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) h_all[k * p.moe_inter + row] = silu_f(acc_g) * acc_u;
}

// Generalized T=1 Down Accum: zero-barrier, 2 rows/sg (8 rows/TG), supports any hidden/moe_inter/top_k/gs & optional shared expert!
kernel void moe_experts_down_accum(
    device const float       *h_all       [[buffer(0)]],
    device const uchar       *exp_pool    [[buffer(1)]],
    device const float       *shared_y    [[buffer(2)]],
    device const float       *shared_gate [[buffer(3)]],
    device float             *branch      [[buffer(4)]],
    constant MoeExpertParams &p           [[buffer(5)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.hidden_dim) return;
    const bool a1 = (r1 < p.hidden_dim);
    if (p.accum_mode != 0u && p.k_begin >= p.k_end) return;

    const uint gs_sz = p.group_size;
    const uint ng_inter = p.moe_inter / gs_sz;
    const uint h4_stride = p.moe_inter >> 2;
    const uint w2_stride = p.moe_inter >> 4;
    const uint q3_stride = (p.moe_inter * 3u) >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint u16_per_g = (gs_sz == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    device const float4 *h4 = reinterpret_cast<device const float4 *>(h_all);

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint k = p.k_begin; k < p.k_end; ++k) {
        const float wk = p.weights[k];
        if (wk == 0.0f) continue;
        device const uchar *ebase = exp_pool + ulong(p.slots[k]) * ulong(p.expert_stride);

        if (p.fmt[k] == 0u) {
            device const uint2  *dw = reinterpret_cast<device const uint2 *>(ebase + p.dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                const uint h_base = k * h4_stride + k4;
                const float4 a0 = h4[h_base], a1v = h4[h_base + 1u], a2 = h4[h_base + 2u], a3 = h4[h_base + 3u];
                const float4 sv = a0 + a1v + a2 + a3;
                const float hs = (sv.x + sv.y) + (sv.z + sv.w);
                {
                    uint2 bd = dw[ulong(r0) * w2_stride + widx];
                    float4 f0 = float4(float(bd.x & 0xFu), float((bd.x >> 4) & 0xFu), float((bd.x >> 8) & 0xFu), float((bd.x >> 12) & 0xFu));
                    float4 f1 = float4(float((bd.x >> 16) & 0xFu), float((bd.x >> 20) & 0xFu), float((bd.x >> 24) & 0xFu), float((bd.x >> 28) & 0xFu));
                    float4 f2 = float4(float(bd.y & 0xFu), float((bd.y >> 4) & 0xFu), float((bd.y >> 8) & 0xFu), float((bd.y >> 12) & 0xFu));
                    float4 f3 = float4(float((bd.y >> 16) & 0xFu), float((bd.y >> 20) & 0xFu), float((bd.y >> 24) & 0xFu), float((bd.y >> 28) & 0xFu));
                    float acc = fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), bf16_to_f32(ds[r0 * ng_inter + g]), hs * bf16_to_f32(db[r0 * ng_inter + g]));
                    tot0 = fma(acc, wk, tot0);
                }
                if (a1) {
                    uint2 bd = dw[ulong(r1) * w2_stride + widx];
                    float4 f0 = float4(float(bd.x & 0xFu), float((bd.x >> 4) & 0xFu), float((bd.x >> 8) & 0xFu), float((bd.x >> 12) & 0xFu));
                    float4 f1 = float4(float((bd.x >> 16) & 0xFu), float((bd.x >> 20) & 0xFu), float((bd.x >> 24) & 0xFu), float((bd.x >> 28) & 0xFu));
                    float4 f2 = float4(float(bd.y & 0xFu), float((bd.y >> 4) & 0xFu), float((bd.y >> 8) & 0xFu), float((bd.y >> 12) & 0xFu));
                    float4 f3 = float4(float((bd.y >> 16) & 0xFu), float((bd.y >> 20) & 0xFu), float((bd.y >> 24) & 0xFu), float((bd.y >> 28) & 0xFu));
                    float acc = fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), bf16_to_f32(ds[r1 * ng_inter + g]), hs * bf16_to_f32(db[r1 * ng_inter + g]));
                    tot1 = fma(acc, wk, tot1);
                }
            }
        } else {
            device const ushort *dw = reinterpret_cast<device const ushort *>(ebase + p.c_dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.c_ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.c_db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint h_base = k * h4_stride + k4;
                const float4 a0 = h4[h_base], a1v = h4[h_base + 1u], a2 = h4[h_base + 2u], a3 = h4[h_base + 3u];
                const float4 sv = a0 + a1v + a2 + a3;
                const float hs = (sv.x + sv.y) + (sv.z + sv.w);
                const uint uoff = g * u16_per_g + sub * 3u;
                {
                    ulong off0 = ulong(r0) * q3_stride + uoff;
                    float4 f0, f1, f2, f3;
                    unpack_cold_dn16(dw, off0, p.fmt[k], f0, f1, f2, f3);
                    float acc = fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), bf16_to_f32(ds[r0 * ng_inter + g]), hs * bf16_to_f32(db[r0 * ng_inter + g]));
                    tot0 = fma(acc, wk, tot0);
                }
                if (a1) {
                    ulong off1 = ulong(r1) * q3_stride + uoff;
                    float4 f0, f1, f2, f3;
                    unpack_cold_dn16(dw, off1, p.fmt[k], f0, f1, f2, f3);
                    float acc = fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), bf16_to_f32(ds[r1 * ng_inter + g]), hs * bf16_to_f32(db[r1 * ng_inter + g]));
                    tot1 = fma(acc, wk, tot1);
                }
            }
        }
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        if (p.accum_mode == 0u) {
            if ((p.flags & 1u) != 0u) {
                float sg = ((p.flags & 2u) != 0u) ? sigmoid_f(shared_gate[0]) : 1.0f;
                branch[r0] = fma(shared_y[r0], sg, tot0);
                if (a1) branch[r1] = fma(shared_y[r1], sg, tot1);
            } else {
                branch[r0] = tot0;
                if (a1) branch[r1] = tot1;
            }
        } else {
            branch[r0] += tot0;
            if (a1) branch[r1] += tot1;
        }
    }
}

// T=2 Fused Gate + Up + SwiGLU: grid = (512/4, 16, 1) -> y=0..7 is t0, y=8..15 is t1
kernel void moe_experts_gate_up_swiglu_t2(
    device const float         *x        [[buffer(0)]], // [2, 2048]
    device const uchar         *exp_pool [[buffer(1)]],
    device float               *h_all    [[buffer(2)]], // [16, 512]
    constant MoeExpertParamsT2 &p        [[buffer(3)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint k16 = tgid.y; // 0..15
    const uint b = k16 >> 3; // 0 or 1
    threadgroup float4 xs4[512];
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + b * 2048);
    for (uint i = tid; i < 512; i += 128) xs4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.x * 4 + sg_id;
    if (row >= 512) return;

    device const uchar *ebase = exp_pool + ulong(p.slots[k16]) * ulong(p.expert_stride);
    device const ushort *gw2 = reinterpret_cast<device const ushort *>(ebase + p.gw_off) + ulong(row) * 512;
    device const ushort *gs  = reinterpret_cast<device const ushort *>(ebase + p.gs_off) + ulong(row) * 32;
    device const ushort *gb  = reinterpret_cast<device const ushort *>(ebase + p.gb_off) + ulong(row) * 32;

    device const ushort *uw2 = reinterpret_cast<device const ushort *>(ebase + p.uw_off) + ulong(row) * 512;
    device const ushort *us  = reinterpret_cast<device const ushort *>(ebase + p.us_off) + ulong(row) * 32;
    device const ushort *ub  = reinterpret_cast<device const ushort *>(ebase + p.ub_off) + ulong(row) * 32;

    const uint half_g = lane >> 4;
    const uint j4 = lane & 15;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint g2 = 0; g2 < 32; g2 += 2) {
        const uint g = g2 + half_g;
        const uint idx16 = g * 16 + j4;
        const float4 xv = xs4[idx16];
        const float xsum = (xv.x + xv.y) + (xv.z + xv.w);

        uint bg = uint(gw2[idx16]);
        float gg = fma(xv.x, float(bg & 0xFu),
                   fma(xv.y, float((bg >> 4) & 0xFu),
                   fma(xv.z, float((bg >> 8) & 0xFu),
                       xv.w * float((bg >> 12) & 0xFu))));
        acc_g = fma(gg, bf16_to_f32(gs[g]), fma(xsum, bf16_to_f32(gb[g]), acc_g));

        uint bu = uint(uw2[idx16]);
        float gu = fma(xv.x, float(bu & 0xFu),
                   fma(xv.y, float((bu >> 4) & 0xFu),
                   fma(xv.z, float((bu >> 8) & 0xFu),
                       xv.w * float((bu >> 12) & 0xFu))));
        acc_u = fma(gu, bf16_to_f32(us[g]), fma(xsum, bf16_to_f32(ub[g]), acc_u));
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0) h_all[k16 * 512 + row] = silu_f(acc_g) * acc_u;
}

// T=2 Fused Down + Shared Add: grid = (2048/4, 2, 1) -> y=0 is t0, y=1 is t1
kernel void moe_experts_down_accum_t2(
    device const float         *h_all       [[buffer(0)]], // [16, 512]
    device const uchar         *exp_pool    [[buffer(1)]],
    device const float         *shared_y    [[buffer(2)]], // [2, 2048]
    device const float         *shared_gate [[buffer(3)]], // [2, 1]
    device float               *branch      [[buffer(4)]], // [2, 2048]
    constant MoeExpertParamsT2 &p           [[buffer(5)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint b = tgid.y; // 0 or 1
    threadgroup float4 hs4[1024];
    device const float4 *h4 = reinterpret_cast<device const float4 *>(h_all + b * 8 * 512);
    for (uint i = tid; i < 1024; i += 128) hs4[i] = h4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.x * 4 + sg_id;
    if (row >= 2048) return;

    const uint half_g = lane >> 4;
    const uint j4 = lane & 15;
    float total = 0.0f;
    for (uint k = 0; k < 8; ++k) {
        const uint k16 = b * 8 + k;
        device const uchar *ebase = exp_pool + ulong(p.slots[k16]) * ulong(p.expert_stride);
        device const ushort *dw2 = reinterpret_cast<device const ushort *>(ebase + p.dw_off) + ulong(row) * 128;
        device const ushort *ds  = reinterpret_cast<device const ushort *>(ebase + p.ds_off) + ulong(row) * 8;
        device const ushort *db  = reinterpret_cast<device const ushort *>(ebase + p.db_off) + ulong(row) * 8;

        const uint h_base = k * 128;
        float acc_k = 0.0f;
        for (uint g2 = 0; g2 < 8; g2 += 2) {
            const uint g = g2 + half_g;
            const float4 xv = hs4[h_base + g * 16 + j4];
            const float xsum = (xv.x + xv.y) + (xv.z + xv.w);
            uint bd = uint(dw2[g * 16 + j4]);
            float gd = fma(xv.x, float(bd & 0xFu),
                       fma(xv.y, float((bd >> 4) & 0xFu),
                       fma(xv.z, float((bd >> 8) & 0xFu),
                           xv.w * float((bd >> 12) & 0xFu))));
            acc_k = fma(gd, bf16_to_f32(ds[g]), fma(xsum, bf16_to_f32(db[g]), acc_k));
        }
        total = fma(acc_k, p.weights[k16], total);
    }
    total = simd_sum(total);
    if (lane == 0) {
        branch[b * 2048 + row] = fma(shared_y[b * 2048 + row], sigmoid_f(shared_gate[b]), total);
    }
}

// ============================================================================
// Grouped RMSNorm (supports T=1 and T=2 via w_groups modulo!)
// ============================================================================
struct NormParams {
    uint num_groups;
    uint group_size;
    float eps;
    uint one_plus;
    uint w_groups; // number of weight groups (e.g. 4 for hc_norm, 1 for pre_fc_norm_hidden)
};

kernel void rms_norm_grouped(
    device const float  *x   [[buffer(0)]],
    device const ushort *w   [[buffer(1)]],
    device float        *y   [[buffer(2)]],
    constant NormParams &p   [[buffer(3)]],
    uint grp                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint tg_size             [[threads_per_threadgroup]]
) {
    if (grp >= p.num_groups) return;
    uint base = grp * p.group_size;
    uint w_base = (grp % p.w_groups) * p.group_size;
    float ss = 0.0f;
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float v = x[base + i];
        ss = fma(v, v, ss);
    }
    threadgroup float partial[8];
    float sg = simd_sum(ss);
    if ((tid & 31) == 0) partial[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        uint nsg = tg_size >> 5;
        for (uint s = 0; s < nsg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(p.group_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float wv = bf16_to_f32(w[w_base + i]);
        float sc = p.one_plus ? (1.0f + wv) : wv;
        y[base + i] = x[base + i] * inv * sc;
    }
}

// ============================================================================
// Hyper-Connection Helpers (works for T=1 and T=2 via grid.y = batch!)
// ============================================================================

kernel void silu_div_scale(
    device float *x       [[buffer(0)]],
    constant uint &n      [[buffer(1)]],
    constant float &scale [[buffer(2)]],
    uint tid              [[thread_position_in_grid]]
) {
    if (tid < n) x[tid] = silu_f(x[tid] * scale);
}

kernel void hc_mix_streams(
    device const float *normed [[buffer(0)]], // [T, 4, 2048]
    device const float *mix_up [[buffer(1)]], // [T, 4, 2048]
    device float       *out    [[buffer(2)]], // [T, 2048]
    constant uint      &hidden [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint tid = gid.x;
    uint b = gid.y;
    if (tid >= hidden) return;
    uint b_off = b * 4 * hidden;
    float s = 0.0f;
    for (uint c = 0; c < 4; ++c) {
        uint idx = b_off + c * hidden + tid;
        s = fma(sigmoid_f(mix_up[idx]), normed[idx], s);
    }
    out[b * hidden + tid] = s * 0.25f;
}

kernel void hc_write_branch(
    device float       *hyper  [[buffer(0)]], // [T, 4, 2048]
    device const float *branch [[buffer(1)]], // [T, 2048]
    device const float *inj    [[buffer(2)]], // [T, 4]
    constant uint      &hidden [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    uint tid = gid.x;
    uint b = gid.y;
    if (tid >= hidden) return;
    float br = branch[b * hidden + tid];
    uint b_off = b * 4 * hidden;
    uint i_off = b * 4;
    for (uint c = 0; c < 4; ++c) {
        float w = 2.0f * sigmoid_f(inj[i_off + c] * 0.25f);
        hyper[b_off + c * hidden + tid] = fma(br, w, hyper[b_off + c * hidden + tid]);
    }
}

// MTP input fusion: out[b, c, d] = proj_emb[b, d] + proj_hid[b, c, d]
kernel void mtp_fuse_add(
    device const float *proj_emb [[buffer(0)]], // [T, 2048]
    device const float *proj_hid [[buffer(1)]], // [T, 4, 2048]
    device float       *out      [[buffer(2)]], // [T, 4, 2048]
    constant uint      &hidden   [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint b = gid.y;
    if (d >= hidden) return;
    float e = proj_emb[b * hidden + d];
    uint base = b * 4 * hidden;
    for (uint c = 0; c < 4; ++c) {
        out[base + c * hidden + d] = proj_hid[base + c * hidden + d] + e;
    }
}

// ============================================================================
// PLE Gate + Dilated Depthwise Conv1d (T=1 and T=2 Ping-Pong!)
// ============================================================================

kernel void ple_gate_values(
    device const float *keys    [[buffer(0)]], // [T, 4, 2048]
    device const float *queries [[buffer(1)]], // [T, 4, 2048]
    device const float *values  [[buffer(2)]], // [T, 2048]
    device float       *out     [[buffer(3)]], // [T, 4, 2048]
    constant uint      &hidden  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint2 tg_size_v             [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    uint stream = tgid.x;
    uint b = tgid.y;
    if (stream >= 4) return;
    uint base = (b * 4 + stream) * hidden;
    uint vbase = b * hidden;
    float dot_v = 0.0f;
    for (uint i = tid; i < hidden; i += tg_size) {
        dot_v = fma(keys[base + i], queries[base + i], dot_v);
    }
    threadgroup float partial[8];
    float sg = simd_sum(dot_v);
    if ((tid & 31) == 0) partial[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        uint nsg = tg_size >> 5;
        for (uint s = 0; s < nsg; ++s) total += partial[s];
        float g = total * rsqrt(float(hidden));
        float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
        g = sgn * sqrt(max(abs(g), 1e-6f));
        partial[0] = sigmoid_f(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = partial[0];
    for (uint i = tid; i < hidden; i += tg_size) {
        out[base + i] = gate * values[vbase + i];
    }
}

kernel void ple_conv_add(
    device float       *hyper        [[buffer(0)]], // [8192]
    device const float *gated_values [[buffer(1)]], // [8192]
    device const float *normed       [[buffer(2)]], // [8192]
    device float       *conv_state   [[buffer(3)]], // [9, 8192]
    device const ushort *conv_w      [[buffer(4)]], // [8192, 4] BF16
    constant uint      &width        [[buffer(5)]],
    uint c                           [[thread_position_in_grid]]
) {
    if (c >= width) return;
    float x0 = conv_state[0 * width + c];
    float x3 = conv_state[3 * width + c];
    float x6 = conv_state[6 * width + c];
    float x9 = normed[c];
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);
    float cv = silu_f(x0 * w0 + x3 * w1 + x6 * w2 + x9 * w3);
    for (uint t = 0; t < 8; ++t) {
        conv_state[t * width + c] = conv_state[(t + 1) * width + c];
    }
    conv_state[8 * width + c] = x9;
    hyper[c] += gated_values[c] + cv;
}

// T=2 ping-pong PLE conv: reads state_cur (S_before), writes S_after_t0 -> state_cur, S_after_t1 -> state_alt!
kernel void ple_conv_add_t2(
    device float       *hyper        [[buffer(0)]], // [2, 8192]
    device const float *gated_values [[buffer(1)]], // [2, 8192]
    device const float *normed       [[buffer(2)]], // [2, 8192]
    device float       *state_cur    [[buffer(3)]], // [9, 8192] in: S_before, out: S_after_t0
    device float       *state_alt    [[buffer(4)]], // [9, 8192] out: S_after_t1
    device const ushort *conv_w      [[buffer(5)]], // [8192, 4] BF16
    constant uint      &width        [[buffer(6)]],
    uint c                           [[thread_position_in_grid]]
) {
    if (c >= width) return;
    float s[9];
    for (uint t = 0; t < 9; ++t) s[t] = state_cur[t * width + c];
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    // Token 0
    float n0 = normed[c];
    float cv0 = silu_f(s[0] * w0 + s[3] * w1 + s[6] * w2 + n0 * w3);
    hyper[c] += gated_values[c] + cv0;
    for (uint t = 0; t < 8; ++t) {
        s[t] = s[t + 1];
        state_cur[t * width + c] = s[t];
    }
    s[8] = n0;
    state_cur[8 * width + c] = n0;

    // Token 1 (using S_after_t0 already in registers!)
    float n1 = normed[width + c];
    float cv1 = silu_f(s[0] * w0 + s[3] * w1 + s[6] * w2 + n1 * w3);
    hyper[width + c] += gated_values[width + c] + cv1;
    for (uint t = 0; t < 8; ++t) {
        state_alt[t * width + c] = s[t + 1];
    }
    state_alt[8 * width + c] = n1;
}

// ============================================================================
// Gated DeltaNet (FP16 Ping-Pong States for Zero-Copy T=2 Rollback!)
// ============================================================================

kernel void gdn_conv1d_step(
    device const float  *qkv        [[buffer(0)]], // [8192]
    device float        *conv_state [[buffer(1)]], // [3, 8192]
    device const ushort *conv_w     [[buffer(2)]], // [8192, 4] BF16
    device float        *conv_out   [[buffer(3)]], // [8192]
    constant uint       &C          [[buffer(4)]],
    uint c                          [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    float x3 = qkv[c];
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);
    conv_state[0 * C + c] = s1;
    conv_state[1 * C + c] = s2;
    conv_state[2 * C + c] = x3;
    conv_out[c] = silu_f(s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3);
}

kernel void gdn_conv1d_step_t2(
    device const float  *qkv       [[buffer(0)]], // [2, 8192]
    device float        *state_cur [[buffer(1)]], // [3, 8192] in: S_before, out: S_after_t0
    device float        *state_alt [[buffer(2)]], // [3, 8192] out: S_after_t1
    device const ushort *conv_w    [[buffer(3)]], // [8192, 4] BF16
    device float        *conv_out  [[buffer(4)]], // [2, 8192]
    constant uint       &C         [[buffer(5)]],
    uint c                         [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float s0 = state_cur[0 * C + c];
    float s1 = state_cur[1 * C + c];
    float s2 = state_cur[2 * C + c];
    float x0 = qkv[c];
    float x1 = qkv[C + c];
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    // Token 0
    conv_out[c] = silu_f(s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3);
    state_cur[0 * C + c] = s1;
    state_cur[1 * C + c] = s2;
    state_cur[2 * C + c] = x0;

    // Token 1
    conv_out[C + c] = silu_f(s1 * w0 + s2 * w1 + x0 * w2 + x1 * w3);
    state_alt[0 * C + c] = s2;
    state_alt[1 * C + c] = x0;
    state_alt[2 * C + c] = x1;
}

kernel void gdn_recurrent_step(
    device const float  *conv_out [[buffer(0)]],
    device const float  *a_in     [[buffer(1)]],
    device const float  *b_in     [[buffer(2)]],
    device const ushort *A_log    [[buffer(3)]],
    device const ushort *dt_bias  [[buffer(4)]],
    device half         *state    [[buffer(5)]], // [32, 128, 128] FP16 (30 MiB/bank!)
    device float        *y_out    [[buffer(6)]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint dv_idx = tgid.y;
    const uint hk = hv >> 1;
    device const float4 *q4 = reinterpret_cast<device const float4 *>(conv_out + hk * 128);
    device const float4 *k4 = reinterpret_cast<device const float4 *>(conv_out + 2048 + hk * 128);
    device const float  *v_ptr = conv_out + 4096 + hv * 128;

    float4 qv = q4[lane];
    float4 kv = k4[lane];
    float q_inv = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
    float k_inv = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
    qv *= q_inv;
    kv *= k_inv;

    float x_sp = a_in[hv] + bf16_to_f32(dt_bias[hv]);
    float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
    float g = exp(-exp(bf16_to_f32(A_log[hv])) * sp);
    float beta = sigmoid_f(b_in[hv]);

    device half4 *st4 = reinterpret_cast<device half4 *>(state + (ulong(hv) * 128 + dv_idx) * 128);
    float4 sv = float4(st4[lane]) * g;
    float kv_mem = simd_sum(dot(sv, kv));
    float delta = (v_ptr[dv_idx] - kv_mem) * beta;

    sv = fma(kv, float4(delta), sv);
    st4[lane] = half4(sv);
    float out = simd_sum(dot(sv, qv));
    if (lane == 0) y_out[hv * 128 + dv_idx] = out;
}

// T=2 ping-pong GDN recurrent step: ZERO-COPY rollback on draft reject, 1-int flip on accept!
kernel void gdn_recurrent_step_t2(
    device const float  *conv_out  [[buffer(0)]], // [2, 8192]
    device const float  *a_in      [[buffer(1)]], // [2, 32]
    device const float  *b_in      [[buffer(2)]], // [2, 32]
    device const ushort *A_log     [[buffer(3)]], // [32]
    device const ushort *dt_bias   [[buffer(4)]], // [32]
    device half         *state_cur [[buffer(5)]], // in: S_before, out: S_after_t0
    device half         *state_alt [[buffer(6)]], // out: S_after_t1
    device float        *y_out     [[buffer(7)]], // [2, 4096]
    uint lane                      [[thread_index_in_simdgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint dv_idx = tgid.y;
    const uint hk = hv >> 1;
    const float exp_A = exp(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    ulong st_off = (ulong(hv) * 128 + dv_idx) * 128;
    device half4 *st_cur4 = reinterpret_cast<device half4 *>(state_cur + st_off);
    device half4 *st_alt4 = reinterpret_cast<device half4 *>(state_alt + st_off);
    float4 sv = float4(st_cur4[lane]);

    // --- Token 0 ---
    {
        device const float *co = conv_out;
        float4 qv = reinterpret_cast<device const float4 *>(co + hk * 128)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(co + 2048 + hk * 128)[lane];
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float x_sp = a_in[hv] + dt_b;
        float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
        float g = exp(-exp_A * sp);
        float beta = sigmoid_f(b_in[hv]);

        sv *= g;
        float kv_mem = simd_sum(dot(sv, kv));
        float delta = (co[4096 + hv * 128 + dv_idx] - kv_mem) * beta;
        sv = fma(kv, float4(delta), sv);
        st_cur4[lane] = half4(sv); // S_after_t0
        float out0 = simd_sum(dot(sv, qv));
        if (lane == 0) y_out[hv * 128 + dv_idx] = out0;
    }

    // --- Token 1 (uses S_after_t0 directly from register sv!) ---
    {
        device const float *co = conv_out + 8192;
        float4 qv = reinterpret_cast<device const float4 *>(co + hk * 128)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(co + 2048 + hk * 128)[lane];
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float x_sp = a_in[32 + hv] + dt_b;
        float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
        float g = exp(-exp_A * sp);
        float beta = sigmoid_f(b_in[32 + hv]);

        sv *= g;
        float kv_mem = simd_sum(dot(sv, kv));
        float delta = (co[4096 + hv * 128 + dv_idx] - kv_mem) * beta;
        sv = fma(kv, float4(delta), sv);
        st_alt4[lane] = half4(sv); // S_after_t1
        float out1 = simd_sum(dot(sv, qv));
        if (lane == 0) y_out[4096 + hv * 128 + dv_idx] = out1;
    }
}

kernel void gdn_norm_gate(
    device float        *y     [[buffer(0)]], // [T, 32, 128]
    device const float  *z     [[buffer(1)]], // [T, 32, 128]
    device const ushort *w     [[buffer(2)]], // [128]
    constant float      &eps   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint b = tgid.y;
    uint base = (b * 32 + hv) * 128;
    float ss = 0.0f;
    float vals[4];
    for (uint i = 0; i < 4; ++i) {
        vals[i] = y[base + lane * 4 + i];
        ss = fma(vals[i], vals[i], ss);
    }
    float inv = rsqrt(simd_sum(ss) / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane * 4 + i;
        float norm_v = vals[i] * inv * bf16_to_f32(w[d]);
        y[base + d] = norm_v * sigmoid_f(z[base + d]);
    }
}

// D32: Qwen3-Next / Qwen3.5 gated RMSNorm: rms_norm(y) * w * silu(z) (Qwen3NextRMSNormGated, swiglu(z, x)).
kernel void gdn_norm_gate_silu(
    device float        *y     [[buffer(0)]], // [T, 32, 128]
    device const float  *z     [[buffer(1)]], // [T, 32, 128]
    device const ushort *w     [[buffer(2)]], // [128]
    constant float      &eps   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint b = tgid.y;
    uint base = (b * 32 + hv) * 128;
    float ss = 0.0f;
    float vals[4];
    for (uint i = 0; i < 4; ++i) {
        vals[i] = y[base + lane * 4 + i];
        ss = fma(vals[i], vals[i], ss);
    }
    float inv = rsqrt(simd_sum(ss) / 128.0f + eps);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane * 4 + i;
        float norm_v = vals[i] * inv * bf16_to_f32(w[d]);
        float zv = z[base + d];
        y[base + d] = norm_v * (zv * sigmoid_f(zv));
    }
}

// ============================================================================
// Full Attention (supports T=1 and T=2 seamlessly via tgid.y = batch b!)
// ============================================================================

struct AttnPrepParams {
    uint pos;
    uint max_seq;
    float eps;
    uint q_heads;
    uint kv_heads;
    uint head_dim;    // 64, 128, or 256 (multiple of 32, <= 256)
    uint rotary_dim;  // <= head_dim (e.g. 64 for Qwen4 partial RoPE, or == head_dim for full RoPE)
    float rope_theta;
    float attn_scale; // 1.0f / sqrt(head_dim)
    uint flags;       // bit0: has_gate, bit1: has_qk_norm, bit2: norm_one_plus
};

kernel void attn_prep_q(
    device const float  *q_proj [[buffer(0)]], // [T, q_heads, head_dim * (has_gate ? 2 : 1)]
    device const ushort *q_norm [[buffer(1)]], // [head_dim] (unused if !(flags & 2))
    device float        *q_out  [[buffer(2)]], // [T, q_heads, head_dim]
    device float        *gate   [[buffer(3)]], // [T, q_heads, head_dim] (unused if !(flags & 1))
    constant AttnPrepParams &p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint cur_pos = p.pos + b;
    const uint hd = p.head_dim;
    const uint nsg = hd >> 5;
    const bool has_gate = (p.flags & 1u) != 0u;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool one_plus = (p.flags & 4u) != 0u;

    const ulong dst_base = ulong(b * p.q_heads + head) * hd;
    const ulong src_base = has_gate ? (dst_base * 2u) : dst_base;
    float qv = q_proj[src_base + tid];
    if (has_gate) gate[dst_base + tid] = q_proj[src_base + hd + tid];

    threadgroup float buf[256];
    threadgroup float partial[8];
    if (has_norm) {
        float sg = simd_sum(qv * qv);
        if ((tid & 31u) == 0u) partial[tid >> 5] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += partial[s];
            partial[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = bf16_to_f32(q_norm[tid]);
        buf[tid] = qv * partial[0] * (one_plus ? (1.0f + wv) : wv);
    } else {
        buf[tid] = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = buf[tid];
    const uint rdim = p.rotary_dim;
    const uint rhalf = rdim >> 1;
    if (tid < rdim) {
        uint pair = tid < rhalf ? tid : (tid - rhalf);
        float inv_f = pow(p.rope_theta, -float(pair * 2u) / float(rdim));
        float ang = float(cur_pos) * inv_f;
        float c = cos(ang), s = sin(ang);
        float x1 = buf[pair];
        float x2 = buf[pair + rhalf];
        out_v = tid < rhalf ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }
    q_out[dst_base + tid] = out_v;
}

kernel void attn_prep_kv_store(
    device const float  *k_in    [[buffer(0)]], // [T, kv_heads, head_dim]
    device const float  *v_in    [[buffer(1)]], // [T, kv_heads, head_dim]
    device const ushort *k_norm  [[buffer(2)]], // [head_dim] (unused if !(flags & 2))
    device ushort       *k_cache [[buffer(3)]], // [kv_heads, max_seq, head_dim]
    device ushort       *v_cache [[buffer(4)]], // [kv_heads, max_seq, head_dim]
    constant AttnPrepParams &p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint cur_pos = p.pos + b;
    const uint hd = p.head_dim;
    const uint nsg = hd >> 5;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool one_plus = (p.flags & 4u) != 0u;

    const ulong base = ulong(b * p.kv_heads + head) * hd;
    float kv = k_in[base + tid];
    threadgroup float buf[256];
    threadgroup float partial[8];
    if (has_norm) {
        float sg = simd_sum(kv * kv);
        if ((tid & 31u) == 0u) partial[tid >> 5] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += partial[s];
            partial[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = bf16_to_f32(k_norm[tid]);
        buf[tid] = kv * partial[0] * (one_plus ? (1.0f + wv) : wv);
    } else {
        buf[tid] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_k = buf[tid];
    const uint rdim = p.rotary_dim;
    const uint rhalf = rdim >> 1;
    if (tid < rdim) {
        uint pair = tid < rhalf ? tid : (tid - rhalf);
        float inv_f = pow(p.rope_theta, -float(pair * 2u) / float(rdim));
        float ang = float(cur_pos) * inv_f;
        float c = cos(ang), s = sin(ang);
        float x1 = buf[pair];
        float x2 = buf[pair + rhalf];
        out_k = tid < rhalf ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }
    ulong dst = (ulong(head) * p.max_seq + cur_pos) * hd + tid;
    uint kb = as_type<uint>(out_k);
    k_cache[dst] = ushort((kb + 0x7FFFu + ((kb >> 16) & 1u)) >> 16);
    uint vb = as_type<uint>(v_in[base + tid]);
    v_cache[dst] = ushort((vb + 0x7FFFu + ((vb >> 16) & 1u)) >> 16);
}

kernel void attn_sdpa_gate(
    device const float  *q_in    [[buffer(0)]], // [T, q_heads, head_dim]
    device const float  *gate    [[buffer(1)]], // [T, q_heads, head_dim]
    device const ushort *k_cache [[buffer(2)]], // [kv_heads, max_seq, head_dim]
    device const ushort *v_cache [[buffer(3)]], // [kv_heads, max_seq, head_dim]
    device float        *out     [[buffer(4)]], // [T, q_heads, head_dim]
    constant AttnPrepParams &p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint hd = p.head_dim;
    const uint nsg = hd >> 5;
    const uint kv_head = head / (p.q_heads / p.kv_heads);
    const uint seq_len = p.pos + b + 1u;
    const ulong q_base = ulong(b * p.q_heads + head) * hd;
    const float qv = q_in[q_base + tid] * p.attn_scale;

    threadgroup float partial[8];
    threadgroup float shared_score;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    ulong kv_base = ulong(kv_head) * p.max_seq * hd;
    for (uint t = 0u; t < seq_len; ++t) {
        ulong off = kv_base + ulong(t) * hd + tid;
        float prod = qv * bf16_to_f32(k_cache[off]);
        float sg = simd_sum(prod);
        if ((tid & 31u) == 0u) partial[tid >> 5] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += partial[s];
            shared_score = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = shared_score;
        float new_max = max(m_max, score);
        float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        acc = fma(beta, bf16_to_f32(v_cache[off]), acc * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_max;
    }
    float res = acc / l_sum;
    if ((p.flags & 1u) != 0u) res *= sigmoid_f(gate[q_base + tid]);
    out[q_base + tid] = res;
}

kernel void swiglu_mul(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float       *out  [[buffer(2)]],
    constant uint      &n    [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid < n) out[tid] = silu_f(gate[tid]) * up[tid];
}

// ============================================================================
// Stage 4A.1: Zero-Barrier, Zero-SRAM, L1-Direct 2-Row/SG QMV Kernels
// Matches Stage 4.0 A19 Pro 46 GB/s peak (0 bytes threadgroup SRAM, 0 barriers!)
// ============================================================================

// Stage 4C: 16-byte uint4 coalesced zero-barrier L1-direct Q8 QMV for T=2 (2 rows/sg = 8 rows/TG, 121 GB/s on M5!)
kernel void qmv_q8_t2_fast(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint in4 = p.in_dim >> 2;
    const uint w4_stride = p.in_dim >> 4;

    device const uint4  *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * w4_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint4  *w1 = a1 ? (reinterpret_cast<device const uint4 *>(w) + ulong(r1) * w4_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = x4_0 + in4;

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    if (gs == 64u) {
        const uint g_off = lane >> 2;
        const uint sub = lane & 3u;
        for (uint g = g_off; g < ng; g += 8u) {
            const uint k4 = (g << 4) + (sub << 2);
            const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
            const float4 c0 = x4_1[k4], c1  = x4_1[k4 + 1u], c2 = x4_1[k4 + 2u], c3 = x4_1[k4 + 3u];
            const float4 sa = a0 + a1v + a2 + a3;
            const float4 scv = c0 + c1 + c2 + c3;
            const float2 xsum = float2((sa.x + sa.y) + (sa.z + sa.w), (scv.x + scv.y) + (scv.z + scv.w));
            const uint widx = (g << 2) + sub;

            {
                const uint4 wv = w0[widx];
                const float4 f0 = float4(as_type<uchar4>(wv.x));
                const float4 f1 = float4(as_type<uchar4>(wv.y));
                const float4 f2 = float4(as_type<uchar4>(wv.z));
                const float4 f3 = float4(as_type<uchar4>(wv.w));
                float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
                float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
                acc0 = fma(float2(d0, d1), float2(bf16_to_f32(s0[g])), fma(xsum, float2(bf16_to_f32(b0[g])), acc0));
            }
            if (a1) {
                const uint4 wv = w1[widx];
                const float4 f0 = float4(as_type<uchar4>(wv.x));
                const float4 f1 = float4(as_type<uchar4>(wv.y));
                const float4 f2 = float4(as_type<uchar4>(wv.z));
                const float4 f3 = float4(as_type<uchar4>(wv.w));
                float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
                float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
                acc1 = fma(float2(d0, d1), float2(bf16_to_f32(s1[g])), fma(xsum, float2(bf16_to_f32(b1[g])), acc1));
            }
        }
    } else {
        const uint g_off = lane >> 3;
        const uint sub = lane & 7u;
        for (uint g = g_off; g < ng; g += 4u) {
            const uint k4 = (g << 5) + (sub << 2);
            const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
            const float4 c0 = x4_1[k4], c1  = x4_1[k4 + 1u], c2 = x4_1[k4 + 2u], c3 = x4_1[k4 + 3u];
            const float4 sa = a0 + a1v + a2 + a3;
            const float4 scv = c0 + c1 + c2 + c3;
            const float2 xsum = float2((sa.x + sa.y) + (sa.z + sa.w), (scv.x + scv.y) + (scv.z + scv.w));
            const uint widx = (g << 3) + sub;

            {
                const uint4 wv = w0[widx];
                const float4 f0 = float4(as_type<uchar4>(wv.x));
                const float4 f1 = float4(as_type<uchar4>(wv.y));
                const float4 f2 = float4(as_type<uchar4>(wv.z));
                const float4 f3 = float4(as_type<uchar4>(wv.w));
                float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
                float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
                acc0 = fma(float2(d0, d1), float2(bf16_to_f32(s0[g])), fma(xsum, float2(bf16_to_f32(b0[g])), acc0));
            }
            if (a1) {
                const uint4 wv = w1[widx];
                const float4 f0 = float4(as_type<uchar4>(wv.x));
                const float4 f1 = float4(as_type<uchar4>(wv.y));
                const float4 f2 = float4(as_type<uchar4>(wv.z));
                const float4 f3 = float4(as_type<uchar4>(wv.w));
                float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
                float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
                acc1 = fma(float2(d0, d1), float2(bf16_to_f32(s1[g])), fma(xsum, float2(bf16_to_f32(b1[g])), acc1));
            }
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[r0] = acc0.x;
        y[p.out_dim + r0] = acc0.y;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[r1] = acc1.x;
            y[p.out_dim + r1] = acc1.y;
        }
    }
}

// Stage 4C: 16-byte uint4 coalesced zero-barrier L1-direct Q8 QMV for T in {3, 4} (2 rows/sg)
kernel void qmv_q8_tn(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint T = p.batch_t;
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint in4 = p.in_dim >> 2;
    const uint w4_stride = p.in_dim >> 4;

    device const uint4  *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * w4_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint4  *w1 = a1 ? (reinterpret_cast<device const uint4 *>(w) + ulong(r1) * w4_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_0 = x4;
    device const float4 *x4_1 = x4 + in4;
    device const float4 *x4_2 = x4 + 2u * in4;
    device const float4 *x4_3 = x4 + 3u * in4;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;

        const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
        const float4 b0v = x4_1[k4], b1v = x4_1[k4 + 1u], b2v = x4_1[k4 + 2u], b3v = x4_1[k4 + 3u];
        const float4 c0 = (T > 2u) ? x4_2[k4] : float4(0.0f);
        const float4 c1 = (T > 2u) ? x4_2[k4 + 1u] : float4(0.0f);
        const float4 c2 = (T > 2u) ? x4_2[k4 + 2u] : float4(0.0f);
        const float4 c3 = (T > 2u) ? x4_2[k4 + 3u] : float4(0.0f);
        const float4 d0v = (T > 3u) ? x4_3[k4] : float4(0.0f);
        const float4 d1v = (T > 3u) ? x4_3[k4 + 1u] : float4(0.0f);
        const float4 d2v = (T > 3u) ? x4_3[k4 + 2u] : float4(0.0f);
        const float4 d3v = (T > 3u) ? x4_3[k4 + 3u] : float4(0.0f);

        const float4 sa = a0 + a1v + a2 + a3;
        const float4 sb = b0v + b1v + b2v + b3v;
        const float4 scv = c0 + c1 + c2 + c3;
        const float4 sd = d0v + d1v + d2v + d3v;
        const float4 xsum = float4(
            (sa.x + sa.y) + (sa.z + sa.w),
            (sb.x + sb.y) + (sb.z + sb.w),
            (scv.x + scv.y) + (scv.z + scv.w),
            (sd.x + sd.y) + (sd.z + sd.w)
        );

        {
            const uint4 wv = w0[widx];
            const float4 f0 = float4(as_type<uchar4>(wv.x));
            const float4 f1 = float4(as_type<uchar4>(wv.y));
            const float4 f2 = float4(as_type<uchar4>(wv.z));
            const float4 f3 = float4(as_type<uchar4>(wv.w));
            float4 dv = float4(
                dot(f0, a0)  + dot(f1, a1v) + dot(f2, a2)  + dot(f3, a3),
                dot(f0, b0v) + dot(f1, b1v) + dot(f2, b2v) + dot(f3, b3v),
                dot(f0, c0)  + dot(f1, c1)  + dot(f2, c2)  + dot(f3, c3),
                dot(f0, d0v) + dot(f1, d1v) + dot(f2, d2v) + dot(f3, d3v)
            );
            acc0 = fma(dv, float4(bf16_to_f32(s0[g])), fma(xsum, float4(bf16_to_f32(b0[g])), acc0));
        }
        if (a1) {
            const uint4 wv = w1[widx];
            const float4 f0 = float4(as_type<uchar4>(wv.x));
            const float4 f1 = float4(as_type<uchar4>(wv.y));
            const float4 f2 = float4(as_type<uchar4>(wv.z));
            const float4 f3 = float4(as_type<uchar4>(wv.w));
            float4 dv = float4(
                dot(f0, a0)  + dot(f1, a1v) + dot(f2, a2)  + dot(f3, a3),
                dot(f0, b0v) + dot(f1, b1v) + dot(f2, b2v) + dot(f3, b3v),
                dot(f0, c0)  + dot(f1, c1)  + dot(f2, c2)  + dot(f3, c3),
                dot(f0, d0v) + dot(f1, d1v) + dot(f2, d2v) + dot(f3, d3v)
            );
            acc1 = fma(dv, float4(bf16_to_f32(s1[g])), fma(xsum, float4(bf16_to_f32(b1[g])), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[0u * p.out_dim + r0] = acc0.x;
        if (T > 1u) y[1u * p.out_dim + r0] = acc0.y;
        if (T > 2u) y[2u * p.out_dim + r0] = acc0.z;
        if (T > 3u) y[3u * p.out_dim + r0] = acc0.w;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[0u * p.out_dim + r1] = acc1.x;
            if (T > 1u) y[1u * p.out_dim + r1] = acc1.y;
            if (T > 2u) y[2u * p.out_dim + r1] = acc1.z;
            if (T > 3u) y[3u * p.out_dim + r1] = acc1.w;
        }
    }
}

// Coalesced 8-byte uint2 zero-barrier L1-direct Q4 QMV for T=2 (2 rows/sg = 8 rows/TG, 2.17x faster than Q8 on M5)
kernel void qmv_q4_t2_fast(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint in4 = p.in_dim >> 2;
    const uint w2_stride = p.in_dim >> 4;

    device const uint2  *w0 = reinterpret_cast<device const uint2 *>(w) + ulong(r0) * w2_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint2  *w1 = a1 ? (reinterpret_cast<device const uint2 *>(w) + ulong(r1) * w2_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = x4_0 + in4;

    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;

        const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
        const float4 c0 = x4_1[k4], c1  = x4_1[k4 + 1u], c2 = x4_1[k4 + 2u], c3 = x4_1[k4 + 3u];
        const float4 sa = a0 + a1v + a2 + a3;
        const float4 scv = c0 + c1 + c2 + c3;
        const float2 xsum = float2((sa.x + sa.y) + (sa.z + sa.w), (scv.x + scv.y) + (scv.z + scv.w));

        {
            const uint2 wv = w0[widx];
            const uint u0 = wv.x, u1 = wv.y;
            const float4 f0 = float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu));
            const float4 f1 = float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float((u0 >> 28) & 0xFu));
            const float4 f2 = float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu));
            const float4 f3 = float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float((u1 >> 28) & 0xFu));
            float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
            float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
            acc0 = fma(float2(d0, d1), float2(bf16_to_f32(s0[g])), fma(xsum, float2(bf16_to_f32(b0[g])), acc0));
        }
        if (a1) {
            const uint2 wv = w1[widx];
            const uint u0 = wv.x, u1 = wv.y;
            const float4 f0 = float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu));
            const float4 f1 = float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float((u0 >> 28) & 0xFu));
            const float4 f2 = float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu));
            const float4 f3 = float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float((u1 >> 28) & 0xFu));
            float d0 = dot(f0, a0) + dot(f1, a1v) + dot(f2, a2) + dot(f3, a3);
            float d1 = dot(f0, c0) + dot(f1, c1)  + dot(f2, c2) + dot(f3, c3);
            acc1 = fma(float2(d0, d1), float2(bf16_to_f32(s1[g])), fma(xsum, float2(bf16_to_f32(b1[g])), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[r0] = acc0.x;
        y[p.out_dim + r0] = acc0.y;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[r1] = acc1.x;
            y[p.out_dim + r1] = acc1.y;
        }
    }
}

// Coalesced 8-byte uint2 zero-barrier L1-direct Q4 QMV for T in {3, 4} (2 rows/sg = 8 rows/TG)
kernel void qmv_q4_tn(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint T = p.batch_t;
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint in4 = p.in_dim >> 2;
    const uint w2_stride = p.in_dim >> 4;

    device const uint2  *w0 = reinterpret_cast<device const uint2 *>(w) + ulong(r0) * w2_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint2  *w1 = a1 ? (reinterpret_cast<device const uint2 *>(w) + ulong(r1) * w2_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_0 = x4;
    device const float4 *x4_1 = x4 + in4;
    device const float4 *x4_2 = x4 + 2u * in4;
    device const float4 *x4_3 = x4 + 3u * in4;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;

        const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
        const float4 b0v = x4_1[k4], b1v = x4_1[k4 + 1u], b2v = x4_1[k4 + 2u], b3v = x4_1[k4 + 3u];
        const float4 c0 = (T > 2u) ? x4_2[k4] : float4(0.0f);
        const float4 c1 = (T > 2u) ? x4_2[k4 + 1u] : float4(0.0f);
        const float4 c2 = (T > 2u) ? x4_2[k4 + 2u] : float4(0.0f);
        const float4 c3 = (T > 2u) ? x4_2[k4 + 3u] : float4(0.0f);
        const float4 d0v = (T > 3u) ? x4_3[k4] : float4(0.0f);
        const float4 d1v = (T > 3u) ? x4_3[k4 + 1u] : float4(0.0f);
        const float4 d2v = (T > 3u) ? x4_3[k4 + 2u] : float4(0.0f);
        const float4 d3v = (T > 3u) ? x4_3[k4 + 3u] : float4(0.0f);

        const float4 sa = a0 + a1v + a2 + a3;
        const float4 sb = b0v + b1v + b2v + b3v;
        const float4 scv = c0 + c1 + c2 + c3;
        const float4 sd = d0v + d1v + d2v + d3v;
        const float4 xsum = float4(
            (sa.x + sa.y) + (sa.z + sa.w),
            (sb.x + sb.y) + (sb.z + sb.w),
            (scv.x + scv.y) + (scv.z + scv.w),
            (sd.x + sd.y) + (sd.z + sd.w)
        );

        {
            const uint2 wv = w0[widx];
            const uint u0 = wv.x, u1 = wv.y;
            const float4 f0 = float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu));
            const float4 f1 = float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float((u0 >> 28) & 0xFu));
            const float4 f2 = float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu));
            const float4 f3 = float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float((u1 >> 28) & 0xFu));
            float4 dv = float4(
                dot(f0, a0)  + dot(f1, a1v) + dot(f2, a2)  + dot(f3, a3),
                dot(f0, b0v) + dot(f1, b1v) + dot(f2, b2v) + dot(f3, b3v),
                dot(f0, c0)  + dot(f1, c1)  + dot(f2, c2)  + dot(f3, c3),
                dot(f0, d0v) + dot(f1, d1v) + dot(f2, d2v) + dot(f3, d3v)
            );
            acc0 = fma(dv, float4(bf16_to_f32(s0[g])), fma(xsum, float4(bf16_to_f32(b0[g])), acc0));
        }
        if (a1) {
            const uint2 wv = w1[widx];
            const uint u0 = wv.x, u1 = wv.y;
            const float4 f0 = float4(float(u0 & 0xFu), float((u0 >> 4) & 0xFu), float((u0 >> 8) & 0xFu), float((u0 >> 12) & 0xFu));
            const float4 f1 = float4(float((u0 >> 16) & 0xFu), float((u0 >> 20) & 0xFu), float((u0 >> 24) & 0xFu), float((u0 >> 28) & 0xFu));
            const float4 f2 = float4(float(u1 & 0xFu), float((u1 >> 4) & 0xFu), float((u1 >> 8) & 0xFu), float((u1 >> 12) & 0xFu));
            const float4 f3 = float4(float((u1 >> 16) & 0xFu), float((u1 >> 20) & 0xFu), float((u1 >> 24) & 0xFu), float((u1 >> 28) & 0xFu));
            float4 dv = float4(
                dot(f0, a0)  + dot(f1, a1v) + dot(f2, a2)  + dot(f3, a3),
                dot(f0, b0v) + dot(f1, b1v) + dot(f2, b2v) + dot(f3, b3v),
                dot(f0, c0)  + dot(f1, c1)  + dot(f2, c2)  + dot(f3, c3),
                dot(f0, d0v) + dot(f1, d1v) + dot(f2, d2v) + dot(f3, d3v)
            );
            acc1 = fma(dv, float4(bf16_to_f32(s1[g])), fma(xsum, float4(bf16_to_f32(b1[g])), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[0u * p.out_dim + r0] = acc0.x;
        if (T > 1u) y[1u * p.out_dim + r0] = acc0.y;
        if (T > 2u) y[2u * p.out_dim + r0] = acc0.z;
        if (T > 3u) y[3u * p.out_dim + r0] = acc0.w;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[0u * p.out_dim + r1] = acc1.x;
            if (T > 1u) y[1u * p.out_dim + r1] = acc1.y;
            if (T > 2u) y[2u * p.out_dim + r1] = acc1.z;
            if (T > 3u) y[3u * p.out_dim + r1] = acc1.w;
        }
    }
}

// Stage 4C: 12-byte aligned uint32x3 zero-barrier L1-direct 6-bit lm_head for T=2 (127.5 GB/s on M5!)
kernel void qmv_q6_t2_fast(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint u32_row = (p.in_dim * 3u) >> 4;
    const uint in4 = p.in_dim >> 2;

    device const uint   *w0 = reinterpret_cast<device const uint *>(w) + ulong(r0) * u32_row;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint   *w1 = a1 ? (reinterpret_cast<device const uint *>(w) + ulong(r1) * u32_row) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4_0 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_1 = x4_0 + in4;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint u32_per_g = (gs == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);
    float2 acc0 = float2(0.0f);
    float2 acc1 = float2(0.0f);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
        const float4 c0 = x4_1[k4], c1  = x4_1[k4 + 1u], c2 = x4_1[k4 + 2u], c3 = x4_1[k4 + 3u];
        const float4 sa = a0 + a1v + a2 + a3;
        const float4 scv = c0 + c1 + c2 + c3;
        const float2 xsum = float2((sa.x + sa.y) + (sa.z + sa.w), (scv.x + scv.y) + (scv.z + scv.w));
        const uint uoff = g * u32_per_g + sub * 3u;

        {
            uint u0 = w0[uoff], u1 = w0[uoff + 1u], u2 = w0[uoff + 2u];
            float d0 = unpack_q6_dot16(u0, u1, u2, a0, a1v, a2, a3);
            float d1 = unpack_q6_dot16(u0, u1, u2, c0, c1, c2, c3);
            acc0 = fma(float2(d0, d1), float2(bf16_to_f32(s0[g])), fma(xsum, float2(bf16_to_f32(b0[g])), acc0));
        }
        if (a1) {
            uint u0 = w1[uoff], u1 = w1[uoff + 1u], u2 = w1[uoff + 2u];
            float d0 = unpack_q6_dot16(u0, u1, u2, a0, a1v, a2, a3);
            float d1 = unpack_q6_dot16(u0, u1, u2, c0, c1, c2, c3);
            acc1 = fma(float2(d0, d1), float2(bf16_to_f32(s1[g])), fma(xsum, float2(bf16_to_f32(b1[g])), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[r0] = acc0.x;
        y[p.out_dim + r0] = acc0.y;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[r1] = acc1.x;
            y[p.out_dim + r1] = acc1.y;
        }
    }
}

// Stage 4C: 12-byte aligned uint32x3 zero-barrier L1-direct 6-bit lm_head for T in {3, 4}
kernel void qmv_q6_tn(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint T = p.batch_t;
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r1 < p.out_dim);

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint u32_row = (p.in_dim * 3u) >> 4;
    const uint in4 = p.in_dim >> 2;

    device const uint   *w0 = reinterpret_cast<device const uint *>(w) + ulong(r0) * u32_row;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint   *w1 = a1 ? (reinterpret_cast<device const uint *>(w) + ulong(r1) * u32_row) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const float4 *x4_0 = x4;
    device const float4 *x4_1 = x4 + in4;
    device const float4 *x4_2 = x4 + 2u * in4;
    device const float4 *x4_3 = x4 + 3u * in4;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint u32_per_g = (gs == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const float4 a0 = x4_0[k4], a1v = x4_0[k4 + 1u], a2 = x4_0[k4 + 2u], a3 = x4_0[k4 + 3u];
        const float4 b0v = x4_1[k4], b1v = x4_1[k4 + 1u], b2v = x4_1[k4 + 2u], b3v = x4_1[k4 + 3u];
        const float4 c0 = (T > 2u) ? x4_2[k4] : float4(0.0f);
        const float4 c1 = (T > 2u) ? x4_2[k4 + 1u] : float4(0.0f);
        const float4 c2 = (T > 2u) ? x4_2[k4 + 2u] : float4(0.0f);
        const float4 c3 = (T > 2u) ? x4_2[k4 + 3u] : float4(0.0f);
        const float4 d0v = (T > 3u) ? x4_3[k4] : float4(0.0f);
        const float4 d1v = (T > 3u) ? x4_3[k4 + 1u] : float4(0.0f);
        const float4 d2v = (T > 3u) ? x4_3[k4 + 2u] : float4(0.0f);
        const float4 d3v = (T > 3u) ? x4_3[k4 + 3u] : float4(0.0f);

        const float4 sa = a0 + a1v + a2 + a3;
        const float4 sb = b0v + b1v + b2v + b3v;
        const float4 scv = c0 + c1 + c2 + c3;
        const float4 sd = d0v + d1v + d2v + d3v;
        const float4 xsum = float4(
            (sa.x + sa.y) + (sa.z + sa.w),
            (sb.x + sb.y) + (sb.z + sb.w),
            (scv.x + scv.y) + (scv.z + scv.w),
            (sd.x + sd.y) + (sd.z + sd.w)
        );
        const uint uoff = g * u32_per_g + sub * 3u;

        {
            uint u0 = w0[uoff], u1 = w0[uoff + 1u], u2 = w0[uoff + 2u];
            float4 dv = float4(
                unpack_q6_dot16(u0, u1, u2, a0, a1v, a2, a3),
                unpack_q6_dot16(u0, u1, u2, b0v, b1v, b2v, b3v),
                (T > 2u) ? unpack_q6_dot16(u0, u1, u2, c0, c1, c2, c3) : 0.0f,
                (T > 3u) ? unpack_q6_dot16(u0, u1, u2, d0v, d1v, d2v, d3v) : 0.0f
            );
            acc0 = fma(dv, float4(bf16_to_f32(s0[g])), fma(xsum, float4(bf16_to_f32(b0[g])), acc0));
        }
        if (a1) {
            uint u0 = w1[uoff], u1 = w1[uoff + 1u], u2 = w1[uoff + 2u];
            float4 dv = float4(
                unpack_q6_dot16(u0, u1, u2, a0, a1v, a2, a3),
                unpack_q6_dot16(u0, u1, u2, b0v, b1v, b2v, b3v),
                (T > 2u) ? unpack_q6_dot16(u0, u1, u2, c0, c1, c2, c3) : 0.0f,
                (T > 3u) ? unpack_q6_dot16(u0, u1, u2, d0v, d1v, d2v, d3v) : 0.0f
            );
            acc1 = fma(dv, float4(bf16_to_f32(s1[g])), fma(xsum, float4(bf16_to_f32(b1[g])), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[0u * p.out_dim + r0] = acc0.x;
        if (T > 1u) y[1u * p.out_dim + r0] = acc0.y;
        if (T > 2u) y[2u * p.out_dim + r0] = acc0.z;
        if (T > 3u) y[3u * p.out_dim + r0] = acc0.w;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[0u * p.out_dim + r1] = acc1.x;
            if (T > 1u) y[1u * p.out_dim + r1] = acc1.y;
            if (T > 2u) y[2u * p.out_dim + r1] = acc1.z;
            if (T > 3u) y[3u * p.out_dim + r1] = acc1.w;
        }
    }
}

// Stage 4C: 16-byte uint4 coalesced zero-barrier BF16 Router [256, 2048] for T in {1,2,3,4} (2 rows/sg = 8 rows/TG, +56% faster!)
kernel void mv_bf16_tn(
    device const float  *x       [[buffer(0)]],
    device const ushort *w       [[buffer(1)]],
    device float        *y       [[buffer(2)]],
    constant uint       &out_dim [[buffer(3)]],
    constant uint       &in_dim  [[buffer(4)]],
    constant uint       &T       [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint in8 = in_dim >> 3;
    const uint in4 = in_dim >> 2;
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= out_dim) return;
    const bool a1 = (r1 < out_dim);

    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * in8;
    device const uint4 *w1 = a1 ? (reinterpret_cast<device const uint4 *>(w) + ulong(r1) * in8) : w0;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint i = lane; i < in8; i += 32u) {
        const uint k = i * 2u;
        float4 x0a = x4[k], x0b = x4[k + 1u];
        float4 x1a = (T > 1u) ? x4[in4 + k] : float4(0.0f);
        float4 x1b = (T > 1u) ? x4[in4 + k + 1u] : float4(0.0f);
        float4 x2a = (T > 2u) ? x4[2u * in4 + k] : float4(0.0f);
        float4 x2b = (T > 2u) ? x4[2u * in4 + k + 1u] : float4(0.0f);
        float4 x3a = (T > 3u) ? x4[3u * in4 + k] : float4(0.0f);
        float4 x3b = (T > 3u) ? x4[3u * in4 + k + 1u] : float4(0.0f);

        {
            uint4 wv = w0[i];
            float4 fa = float4(bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16), bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16));
            float4 fb = float4(bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16), bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16));
            acc0.x += dot(x0a, fa) + dot(x0b, fb);
            if (T > 1u) acc0.y += dot(x1a, fa) + dot(x1b, fb);
            if (T > 2u) acc0.z += dot(x2a, fa) + dot(x2b, fb);
            if (T > 3u) acc0.w += dot(x3a, fa) + dot(x3b, fb);
        }
        if (a1) {
            uint4 wv = w1[i];
            float4 fa = float4(bf16_to_f32(wv.x & 0xFFFFu), bf16_to_f32(wv.x >> 16), bf16_to_f32(wv.y & 0xFFFFu), bf16_to_f32(wv.y >> 16));
            float4 fb = float4(bf16_to_f32(wv.z & 0xFFFFu), bf16_to_f32(wv.z >> 16), bf16_to_f32(wv.w & 0xFFFFu), bf16_to_f32(wv.w >> 16));
            acc1.x += dot(x0a, fa) + dot(x0b, fb);
            if (T > 1u) acc1.y += dot(x1a, fa) + dot(x1b, fb);
            if (T > 2u) acc1.z += dot(x2a, fa) + dot(x2b, fb);
            if (T > 3u) acc1.w += dot(x3a, fa) + dot(x3b, fb);
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) {
        y[0u * out_dim + r0] = acc0.x;
        if (T > 1u) y[1u * out_dim + r0] = acc0.y;
        if (T > 2u) y[2u * out_dim + r0] = acc0.z;
        if (T > 3u) y[3u * out_dim + r0] = acc0.w;
    }
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            y[0u * out_dim + r1] = acc1.x;
            if (T > 1u) y[1u * out_dim + r1] = acc1.y;
            if (T > 2u) y[2u * out_dim + r1] = acc1.z;
            if (T > 3u) y[3u * out_dim + r1] = acc1.w;
        }
    }
}

// ============================================================================
// Deduplicated Unique-Expert Batched MoE for T in {1,2,3,4}
// Reads EVERY unique expert's gate, up, AND down weights ONCE across all T tokens!
// ============================================================================

struct MoeExpertParamsTN {
    uint T;
    uint num_unique;
    uint uniq_slots[64];
    uint uniq_tok_mask[64];
    float uniq_tok_w[256]; // [u * 4 + b]
    uint uniq_fmt[64];     // 0 = hot Q4, 1 = cold Hadamard-128 Q2 gu + Q3 down
    uint expert_stride;
    uint gw_off, gs_off, gb_off;
    uint uw_off, us_off, ub_off;
    uint dw_off, ds_off, db_off;
    uint c_gw_off, c_gs_off, c_gb_off;
    uint c_uw_off, c_us_off, c_ub_off;
    uint c_dw_off, c_ds_off, c_db_off;
    uint u_begin;
    uint u_end;
    uint accum_mode; // 0 = branch = shared + sum, 1 = branch += sum
    uint hidden_dim;
    uint moe_inter;
    uint group_size; // 64 or 128
    uint flags;      // bit0: has_shared_expert, bit1: has_shared_gate
};

// In-place H128 rotation of h_all for cold experts (T>=2): grid = (moe_inter/128, num_unique, T), TPB = 128
kernel void hadamard128_rotate_h_tn(
    device float               *h_all [[buffer(0)]],
    constant MoeExpertParamsTN &p     [[buffer(1)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint u = p.u_begin + tgid.y;
    const uint b = tgid.z;
    if (u >= p.u_end || p.uniq_fmt[u] == 0u) return;
    if ((p.uniq_tok_mask[u] & (1u << b)) == 0u) return;
    threadgroup float sm[128];
    const ulong base = ulong(u * 4u + b) * p.moe_inter + ulong(tgid.x) * 128u;
    float v = h_all[base + tid];
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float other = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + other) : (other - v);
    }
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + other) : (other - v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + other) : (other - v);
    }
    h_all[base + tid] = v * 0.08838834764831845f;
}

// Generalized T=2 Deduplicated Gate+Up+SwiGLU (Hot Q4 + Cold Hadamard-128 Q2, any hidden/moe_inter/gs)
kernel void moe_experts_gate_up_swiglu_t2_fast(
    device const float         *x        [[buffer(0)]],
    device const uchar         *exp_pool [[buffer(1)]],
    device float               *h_all    [[buffer(2)]],
    constant MoeExpertParamsTN &p        [[buffer(3)]],
    device const float         *x_had    [[buffer(4)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint u = p.u_begin + tgid.y;
    if (u >= p.u_end) return;
    const uint mask = p.uniq_tok_mask[u];
    const uint row = tgid.x * 4u + sg_id;
    if (row >= p.moe_inter) return;
    const bool m0 = (mask & 1u) != 0u;
    const bool m1 = (mask & 2u) != 0u;
    const bool is_cold = (p.uniq_fmt[u] != 0u);

    const uint gs_sz = p.group_size;
    const uint ng_in = p.hidden_dim / gs_sz;
    const uint hid4 = p.hidden_dim >> 2;
    const uint w_stride = p.hidden_dim >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    device const uchar *ebase = exp_pool + ulong(p.uniq_slots[u]) * ulong(p.expert_stride);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(is_cold ? x_had : x);
    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);

    if (!is_cold) {
        device const uint2  *gw = reinterpret_cast<device const uint2 *>(ebase + p.gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.gb_off) + ulong(row) * ng_in;
        device const uint2  *uw = reinterpret_cast<device const uint2 *>(ebase + p.uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;

            uint2 bg = gw[widx];
            uint2 bu = uw[widx];
            float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
            float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);

            float4 g0 = float4(float(bg.x & 0xFu), float((bg.x >> 4) & 0xFu), float((bg.x >> 8) & 0xFu), float((bg.x >> 12) & 0xFu));
            float4 g1 = float4(float((bg.x >> 16) & 0xFu), float((bg.x >> 20) & 0xFu), float((bg.x >> 24) & 0xFu), float((bg.x >> 28) & 0xFu));
            float4 g2 = float4(float(bg.y & 0xFu), float((bg.y >> 4) & 0xFu), float((bg.y >> 8) & 0xFu), float((bg.y >> 12) & 0xFu));
            float4 g3 = float4(float((bg.y >> 16) & 0xFu), float((bg.y >> 20) & 0xFu), float((bg.y >> 24) & 0xFu), float((bg.y >> 28) & 0xFu));

            float4 u0 = float4(float(bu.x & 0xFu), float((bu.x >> 4) & 0xFu), float((bu.x >> 8) & 0xFu), float((bu.x >> 12) & 0xFu));
            float4 u1 = float4(float((bu.x >> 16) & 0xFu), float((bu.x >> 20) & 0xFu), float((bu.x >> 24) & 0xFu), float((bu.x >> 28) & 0xFu));
            float4 u2 = float4(float(bu.y & 0xFu), float((bu.y >> 4) & 0xFu), float((bu.y >> 8) & 0xFu), float((bu.y >> 12) & 0xFu));
            float4 u3 = float4(float((bu.y >> 16) & 0xFu), float((bu.y >> 20) & 0xFu), float((bu.y >> 24) & 0xFu), float((bu.y >> 28) & 0xFu));

            if (m0) {
                float4 a0 = x4[k4], a1 = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
                float4 sv = a0 + a1 + a2 + a3;
                float s = (sv.x + sv.y) + (sv.z + sv.w);
                acc_g.x = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.x));
                acc_u.x = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.x));
            }
            if (m1) {
                float4 a0 = x4[hid4 + k4], a1 = x4[hid4 + k4 + 1u], a2 = x4[hid4 + k4 + 2u], a3 = x4[hid4 + k4 + 3u];
                float4 sv = a0 + a1 + a2 + a3;
                float s = (sv.x + sv.y) + (sv.z + sv.w);
                acc_g.y = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.y));
                acc_u.y = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.y));
            }
        }
    } else {
        device const uint   *gw = reinterpret_cast<device const uint *>(ebase + p.c_gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.c_gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.c_gb_off) + ulong(row) * ng_in;
        device const uint   *uw = reinterpret_cast<device const uint *>(ebase + p.c_uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.c_us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.c_ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;

            float4 g0, g1, g2, g3, u0, u1, u2, u3;
            unpack_q2_16(gw[widx], g0, g1, g2, g3);
            unpack_q2_16(uw[widx], u0, u1, u2, u3);
            float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
            float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);

            if (m0) {
                float4 a0 = x4[k4], a1 = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
                float4 sv = a0 + a1 + a2 + a3;
                float s = (sv.x + sv.y) + (sv.z + sv.w);
                acc_g.x = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.x));
                acc_u.x = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.x));
            }
            if (m1) {
                float4 a0 = x4[hid4 + k4], a1 = x4[hid4 + k4 + 1u], a2 = x4[hid4 + k4 + 2u], a3 = x4[hid4 + k4 + 3u];
                float4 sv = a0 + a1 + a2 + a3;
                float s = (sv.x + sv.y) + (sv.z + sv.w);
                acc_g.y = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.y));
                acc_u.y = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.y));
            }
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        if (m0) h_all[ulong(u * 4u + 0u) * p.moe_inter + row] = silu_f(acc_g.x) * acc_u.x;
        if (m1) h_all[ulong(u * 4u + 1u) * p.moe_inter + row] = silu_f(acc_g.y) * acc_u.y;
    }
}

// Generalized T=2 Deduplicated Down+Shared Accum (2 rows/sg, any hidden/moe_inter/gs, optional shared expert!)
kernel void moe_experts_down_accum_t2_fast(
    device const float         *h_all       [[buffer(0)]],
    device const uchar         *exp_pool    [[buffer(1)]],
    device const float         *shared_y    [[buffer(2)]],
    device const float         *shared_gate [[buffer(3)]],
    device float               *branch      [[buffer(4)]],
    constant MoeExpertParamsTN &p           [[buffer(5)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= p.hidden_dim) return;
    const bool a1 = (r1 < p.hidden_dim);
    if (p.accum_mode != 0u && p.u_begin >= p.u_end) return;

    const uint gs_sz = p.group_size;
    const uint ng_inter = p.moe_inter / gs_sz;
    const uint h4_stride = p.moe_inter >> 2;
    const uint w2_stride = p.moe_inter >> 4;
    const uint q3_stride = (p.moe_inter * 3u) >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint u16_per_g = (gs_sz == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    device const float4 *h4 = reinterpret_cast<device const float4 *>(h_all);

    float2 tot0 = float2(0.0f);
    float2 tot1 = float2(0.0f);

    for (uint u = p.u_begin; u < p.u_end; ++u) {
        const uint mask = p.uniq_tok_mask[u];
        const bool m0 = (mask & 1u) != 0u;
        const bool m1 = (mask & 2u) != 0u;
        device const uchar *ebase = exp_pool + ulong(p.uniq_slots[u]) * ulong(p.expert_stride);
        const float w0 = p.uniq_tok_w[u * 4u + 0u];
        const float w1 = p.uniq_tok_w[u * 4u + 1u];

        if (p.uniq_fmt[u] == 0u) {
            device const uint2  *dw = reinterpret_cast<device const uint2 *>(ebase + p.dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                float4 a0, a1v, a2, a3, b0, b1, b2, b3;
                float sa = 0.0f, sb = 0.0f;
                if (m0) {
                    ulong h_base = ulong(u * 4u + 0u) * h4_stride + k4;
                    a0 = h4[h_base]; a1v = h4[h_base + 1u]; a2 = h4[h_base + 2u]; a3 = h4[h_base + 3u];
                    float4 sv = a0 + a1v + a2 + a3; sa = (sv.x + sv.y) + (sv.z + sv.w);
                }
                if (m1) {
                    ulong h_base = ulong(u * 4u + 1u) * h4_stride + k4;
                    b0 = h4[h_base]; b1 = h4[h_base + 1u]; b2 = h4[h_base + 2u]; b3 = h4[h_base + 3u];
                    float4 sv = b0 + b1 + b2 + b3; sb = (sv.x + sv.y) + (sv.z + sv.w);
                }
                {
                    uint2 bd = dw[ulong(r0) * w2_stride + widx];
                    float dsc = bf16_to_f32(ds[r0 * ng_inter + g]);
                    float dbi = bf16_to_f32(db[r0 * ng_inter + g]);
                    float4 f0 = float4(float(bd.x & 0xFu), float((bd.x >> 4) & 0xFu), float((bd.x >> 8) & 0xFu), float((bd.x >> 12) & 0xFu));
                    float4 f1 = float4(float((bd.x >> 16) & 0xFu), float((bd.x >> 20) & 0xFu), float((bd.x >> 24) & 0xFu), float((bd.x >> 28) & 0xFu));
                    float4 f2 = float4(float(bd.y & 0xFu), float((bd.y >> 4) & 0xFu), float((bd.y >> 8) & 0xFu), float((bd.y >> 12) & 0xFu));
                    float4 f3 = float4(float((bd.y >> 16) & 0xFu), float((bd.y >> 20) & 0xFu), float((bd.y >> 24) & 0xFu), float((bd.y >> 28) & 0xFu));
                    if (m0) tot0.x = fma(fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), dsc, sa * dbi), w0, tot0.x);
                    if (m1) tot0.y = fma(fma(dot(b0, f0) + dot(b1, f1) + dot(b2, f2) + dot(b3, f3), dsc, sb * dbi), w1, tot0.y);
                }
                if (a1) {
                    uint2 bd = dw[ulong(r1) * w2_stride + widx];
                    float dsc = bf16_to_f32(ds[r1 * ng_inter + g]);
                    float dbi = bf16_to_f32(db[r1 * ng_inter + g]);
                    float4 f0 = float4(float(bd.x & 0xFu), float((bd.x >> 4) & 0xFu), float((bd.x >> 8) & 0xFu), float((bd.x >> 12) & 0xFu));
                    float4 f1 = float4(float((bd.x >> 16) & 0xFu), float((bd.x >> 20) & 0xFu), float((bd.x >> 24) & 0xFu), float((bd.x >> 28) & 0xFu));
                    float4 f2 = float4(float(bd.y & 0xFu), float((bd.y >> 4) & 0xFu), float((bd.y >> 8) & 0xFu), float((bd.y >> 12) & 0xFu));
                    float4 f3 = float4(float((bd.y >> 16) & 0xFu), float((bd.y >> 20) & 0xFu), float((bd.y >> 24) & 0xFu), float((bd.y >> 28) & 0xFu));
                    if (m0) tot1.x = fma(fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), dsc, sa * dbi), w0, tot1.x);
                    if (m1) tot1.y = fma(fma(dot(b0, f0) + dot(b1, f1) + dot(b2, f2) + dot(b3, f3), dsc, sb * dbi), w1, tot1.y);
                }
            }
        } else {
            device const ushort *dw = reinterpret_cast<device const ushort *>(ebase + p.c_dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.c_ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.c_db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint uoff = g * u16_per_g + sub * 3u;
                float4 a0, a1v, a2, a3, b0, b1, b2, b3;
                float sa = 0.0f, sb = 0.0f;
                if (m0) {
                    ulong h_base = ulong(u * 4u + 0u) * h4_stride + k4;
                    a0 = h4[h_base]; a1v = h4[h_base + 1u]; a2 = h4[h_base + 2u]; a3 = h4[h_base + 3u];
                    float4 sv = a0 + a1v + a2 + a3; sa = (sv.x + sv.y) + (sv.z + sv.w);
                }
                if (m1) {
                    ulong h_base = ulong(u * 4u + 1u) * h4_stride + k4;
                    b0 = h4[h_base]; b1 = h4[h_base + 1u]; b2 = h4[h_base + 2u]; b3 = h4[h_base + 3u];
                    float4 sv = b0 + b1 + b2 + b3; sb = (sv.x + sv.y) + (sv.z + sv.w);
                }
                {
                    ulong off0 = ulong(r0) * q3_stride + uoff;
                    float4 f0, f1, f2, f3;
                    unpack_cold_dn16(dw, off0, p.uniq_fmt[u], f0, f1, f2, f3);
                    float dsc = bf16_to_f32(ds[r0 * ng_inter + g]);
                    float dbi = bf16_to_f32(db[r0 * ng_inter + g]);
                    if (m0) tot0.x = fma(fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), dsc, sa * dbi), w0, tot0.x);
                    if (m1) tot0.y = fma(fma(dot(b0, f0) + dot(b1, f1) + dot(b2, f2) + dot(b3, f3), dsc, sb * dbi), w1, tot0.y);
                }
                if (a1) {
                    ulong off1 = ulong(r1) * q3_stride + uoff;
                    float4 f0, f1, f2, f3;
                    unpack_cold_dn16(dw, off1, p.uniq_fmt[u], f0, f1, f2, f3);
                    float dsc = bf16_to_f32(ds[r1 * ng_inter + g]);
                    float dbi = bf16_to_f32(db[r1 * ng_inter + g]);
                    if (m0) tot1.x = fma(fma(dot(a0, f0) + dot(a1v, f1) + dot(a2, f2) + dot(a3, f3), dsc, sa * dbi), w0, tot1.x);
                    if (m1) tot1.y = fma(fma(dot(b0, f0) + dot(b1, f1) + dot(b2, f2) + dot(b3, f3), dsc, sb * dbi), w1, tot1.y);
                }
            }
        }
    }

    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        const ulong hd = p.hidden_dim;
        if (p.accum_mode == 0u) {
            if ((p.flags & 1u) != 0u) {
                float sg0 = ((p.flags & 2u) != 0u) ? sigmoid_f(shared_gate[0]) : 1.0f;
                float sg1 = ((p.flags & 2u) != 0u) ? sigmoid_f(shared_gate[1]) : 1.0f;
                branch[0u * hd + r0] = fma(shared_y[0u * hd + r0], sg0, tot0.x);
                branch[1u * hd + r0] = fma(shared_y[1u * hd + r0], sg1, tot0.y);
                if (a1) {
                    branch[0u * hd + r1] = fma(shared_y[0u * hd + r1], sg0, tot1.x);
                    branch[1u * hd + r1] = fma(shared_y[1u * hd + r1], sg1, tot1.y);
                }
            } else {
                branch[0u * hd + r0] = tot0.x;
                branch[1u * hd + r0] = tot0.y;
                if (a1) {
                    branch[0u * hd + r1] = tot1.x;
                    branch[1u * hd + r1] = tot1.y;
                }
            }
        } else {
            branch[0u * hd + r0] += tot0.x;
            branch[1u * hd + r0] += tot0.y;
            if (a1) {
                branch[0u * hd + r1] += tot1.x;
                branch[1u * hd + r1] += tot1.y;
            }
        }
    }
}

// Generalized Zero-barrier L1-direct Unique-Expert Gate+Up+SwiGLU for T in {3, 4}: Hot Q4 + Cold Hadamard-128 Q2
kernel void moe_experts_gate_up_swiglu_tn(
    device const float         *x        [[buffer(0)]],
    device const uchar         *exp_pool [[buffer(1)]],
    device float               *h_all    [[buffer(2)]],
    constant MoeExpertParamsTN &p        [[buffer(3)]],
    device const float         *x_had    [[buffer(4)]],
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint u = p.u_begin + tgid.y;
    if (u >= p.u_end) return;
    const uint mask = p.uniq_tok_mask[u];
    const uint row = tgid.x * 4u + sg_id;
    if (row >= p.moe_inter) return;
    const bool is_cold = (p.uniq_fmt[u] != 0u);

    const uint gs_sz = p.group_size;
    const uint ng_in = p.hidden_dim / gs_sz;
    const uint hid4 = p.hidden_dim >> 2;
    const uint w_stride = p.hidden_dim >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    device const uchar *ebase = exp_pool + ulong(p.uniq_slots[u]) * ulong(p.expert_stride);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(is_cold ? x_had : x);
    float4 acc_g = float4(0.0f);
    float4 acc_u = float4(0.0f);

    if (!is_cold) {
        device const uint2  *gw = reinterpret_cast<device const uint2 *>(ebase + p.gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.gb_off) + ulong(row) * ng_in;
        device const uint2  *uw = reinterpret_cast<device const uint2 *>(ebase + p.uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;
            uint2 bg = gw[widx], bu = uw[widx];
            float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
            float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);
            float4 g0 = float4(float(bg.x & 0xFu), float((bg.x >> 4) & 0xFu), float((bg.x >> 8) & 0xFu), float((bg.x >> 12) & 0xFu));
            float4 g1 = float4(float((bg.x >> 16) & 0xFu), float((bg.x >> 20) & 0xFu), float((bg.x >> 24) & 0xFu), float((bg.x >> 28) & 0xFu));
            float4 g2 = float4(float(bg.y & 0xFu), float((bg.y >> 4) & 0xFu), float((bg.y >> 8) & 0xFu), float((bg.y >> 12) & 0xFu));
            float4 g3 = float4(float((bg.y >> 16) & 0xFu), float((bg.y >> 20) & 0xFu), float((bg.y >> 24) & 0xFu), float((bg.y >> 28) & 0xFu));
            float4 u0 = float4(float(bu.x & 0xFu), float((bu.x >> 4) & 0xFu), float((bu.x >> 8) & 0xFu), float((bu.x >> 12) & 0xFu));
            float4 u1 = float4(float((bu.x >> 16) & 0xFu), float((bu.x >> 20) & 0xFu), float((bu.x >> 24) & 0xFu), float((bu.x >> 28) & 0xFu));
            float4 u2 = float4(float(bu.y & 0xFu), float((bu.y >> 4) & 0xFu), float((bu.y >> 8) & 0xFu), float((bu.y >> 12) & 0xFu));
            float4 u3 = float4(float((bu.y >> 16) & 0xFu), float((bu.y >> 20) & 0xFu), float((bu.y >> 24) & 0xFu), float((bu.y >> 28) & 0xFu));

            for (uint b = 0u; b < 4u; ++b) {
                if (mask & (1u << b)) {
                    uint off = b * hid4 + k4;
                    float4 a0 = x4[off], a1 = x4[off + 1u], a2 = x4[off + 2u], a3 = x4[off + 3u];
                    float4 sv = a0 + a1 + a2 + a3;
                    float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g[b] = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g[b]));
                    acc_u[b] = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u[b]));
                }
            }
        }
    } else {
        device const uint   *gw = reinterpret_cast<device const uint *>(ebase + p.c_gw_off) + ulong(row) * w_stride;
        device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + p.c_gs_off) + ulong(row) * ng_in;
        device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + p.c_gb_off) + ulong(row) * ng_in;
        device const uint   *uw = reinterpret_cast<device const uint *>(ebase + p.c_uw_off) + ulong(row) * w_stride;
        device const ushort *us = reinterpret_cast<device const ushort *>(ebase + p.c_us_off) + ulong(row) * ng_in;
        device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + p.c_ub_off) + ulong(row) * ng_in;

        for (uint g = g_off; g < ng_in; g += g_step) {
            const uint k4 = (g << k_shift) + (sub << 2);
            const uint widx = (g << g_shift) + sub;
            float4 g0, g1, g2, g3, u0, u1, u2, u3;
            unpack_q2_16(gw[widx], g0, g1, g2, g3);
            unpack_q2_16(uw[widx], u0, u1, u2, u3);
            float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
            float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);

            for (uint b = 0u; b < 4u; ++b) {
                if (mask & (1u << b)) {
                    uint off = b * hid4 + k4;
                    float4 a0 = x4[off], a1 = x4[off + 1u], a2 = x4[off + 2u], a3 = x4[off + 3u];
                    float4 sv = a0 + a1 + a2 + a3;
                    float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g[b] = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g[b]));
                    acc_u[b] = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u[b]));
                }
            }
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        if (mask & 1u) h_all[ulong(u * 4u + 0u) * p.moe_inter + row] = silu_f(acc_g.x) * acc_u.x;
        if (mask & 2u) h_all[ulong(u * 4u + 1u) * p.moe_inter + row] = silu_f(acc_g.y) * acc_u.y;
        if (mask & 4u) h_all[ulong(u * 4u + 2u) * p.moe_inter + row] = silu_f(acc_g.z) * acc_u.z;
        if (mask & 8u) h_all[ulong(u * 4u + 3u) * p.moe_inter + row] = silu_f(acc_g.w) * acc_u.w;
    }
}

// Generalized Down+Shared Accum for T in {3, 4}: any hidden/moe_inter/gs, optional shared expert!
kernel void moe_experts_down_accum_tn(
    device const float         *h_all       [[buffer(0)]],
    device const uchar         *exp_pool    [[buffer(1)]],
    device const float         *shared_y    [[buffer(2)]],
    device const float         *shared_gate [[buffer(3)]],
    device float               *branch      [[buffer(4)]],
    constant MoeExpertParamsTN &p           [[buffer(5)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sg_id;
    if (row >= p.hidden_dim) return;
    if (p.accum_mode != 0u && p.u_begin >= p.u_end) return;

    const uint gs_sz = p.group_size;
    const uint ng_inter = p.moe_inter / gs_sz;
    const uint h4_stride = p.moe_inter >> 2;
    const uint w2_stride = p.moe_inter >> 4;
    const uint q3_stride = (p.moe_inter * 3u) >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint u16_per_g = (gs_sz == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    device const float4 *h4 = reinterpret_cast<device const float4 *>(h_all);
    float4 total = float4(0.0f);

    for (uint u = p.u_begin; u < p.u_end; ++u) {
        const uint mask = p.uniq_tok_mask[u];
        device const uchar *ebase = exp_pool + ulong(p.uniq_slots[u]) * ulong(p.expert_stride);
        if (p.uniq_fmt[u] == 0u) {
            device const uint2  *dw = reinterpret_cast<device const uint2 *>(ebase + p.dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                uint2 bd = dw[ulong(row) * w2_stride + widx];
                float4 f0 = float4(float(bd.x & 0xFu), float((bd.x >> 4) & 0xFu), float((bd.x >> 8) & 0xFu), float((bd.x >> 12) & 0xFu));
                float4 f1 = float4(float((bd.x >> 16) & 0xFu), float((bd.x >> 20) & 0xFu), float((bd.x >> 24) & 0xFu), float((bd.x >> 28) & 0xFu));
                float4 f2 = float4(float(bd.y & 0xFu), float((bd.y >> 4) & 0xFu), float((bd.y >> 8) & 0xFu), float((bd.y >> 12) & 0xFu));
                float4 f3 = float4(float((bd.y >> 16) & 0xFu), float((bd.y >> 20) & 0xFu), float((bd.y >> 24) & 0xFu), float((bd.y >> 28) & 0xFu));
                float dsc = bf16_to_f32(ds[row * ng_inter + g]);
                float dbi = bf16_to_f32(db[row * ng_inter + g]);
                for (uint b = 0u; b < 4u; ++b) {
                    if (mask & (1u << b)) {
                        ulong hb = ulong(u * 4u + b) * h4_stride + k4;
                        float4 a0 = h4[hb], a1 = h4[hb + 1u], a2 = h4[hb + 2u], a3 = h4[hb + 3u];
                        float4 sv = a0 + a1 + a2 + a3;
                        float hs = (sv.x + sv.y) + (sv.z + sv.w);
                        float acc = fma(dot(a0, f0) + dot(a1, f1) + dot(a2, f2) + dot(a3, f3), dsc, hs * dbi);
                        total[b] = fma(acc, p.uniq_tok_w[u * 4u + b], total[b]);
                    }
                }
            }
        } else {
            device const ushort *dw = reinterpret_cast<device const ushort *>(ebase + p.c_dw_off);
            device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + p.c_ds_off);
            device const ushort *db = reinterpret_cast<device const ushort *>(ebase + p.c_db_off);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint uoff = g * u16_per_g + sub * 3u;
                ulong off = ulong(row) * q3_stride + uoff;
                float4 f0, f1, f2, f3;
                unpack_cold_dn16(dw, off, p.uniq_fmt[u], f0, f1, f2, f3);
                float dsc = bf16_to_f32(ds[row * ng_inter + g]);
                float dbi = bf16_to_f32(db[row * ng_inter + g]);
                for (uint b = 0u; b < 4u; ++b) {
                    if (mask & (1u << b)) {
                        ulong hb = ulong(u * 4u + b) * h4_stride + k4;
                        float4 a0 = h4[hb], a1 = h4[hb + 1u], a2 = h4[hb + 2u], a3 = h4[hb + 3u];
                        float4 sv = a0 + a1 + a2 + a3;
                        float hs = (sv.x + sv.y) + (sv.z + sv.w);
                        float acc = fma(dot(a0, f0) + dot(a1, f1) + dot(a2, f2) + dot(a3, f3), dsc, hs * dbi);
                        total[b] = fma(acc, p.uniq_tok_w[u * 4u + b], total[b]);
                    }
                }
            }
        }
    }

    total = simd_sum(total);
    if (lane == 0u) {
        const ulong hd = p.hidden_dim;
        if (p.accum_mode == 0u) {
            if ((p.flags & 1u) != 0u) {
                const bool hg = (p.flags & 2u) != 0u;
                branch[0u * hd + row] = fma(shared_y[0u * hd + row], hg ? sigmoid_f(shared_gate[0]) : 1.0f, total.x);
                if (p.T > 1u) branch[1u * hd + row] = fma(shared_y[1u * hd + row], hg ? sigmoid_f(shared_gate[1]) : 1.0f, total.y);
                if (p.T > 2u) branch[2u * hd + row] = fma(shared_y[2u * hd + row], hg ? sigmoid_f(shared_gate[2]) : 1.0f, total.z);
                if (p.T > 3u) branch[3u * hd + row] = fma(shared_y[3u * hd + row], hg ? sigmoid_f(shared_gate[3]) : 1.0f, total.w);
            } else {
                branch[0u * hd + row] = total.x;
                if (p.T > 1u) branch[1u * hd + row] = total.y;
                if (p.T > 2u) branch[2u * hd + row] = total.z;
                if (p.T > 3u) branch[3u * hd + row] = total.w;
            }
        } else {
            branch[0u * hd + row] += total.x;
            if (p.T > 1u) branch[1u * hd + row] += total.y;
            if (p.T > 2u) branch[2u * hd + row] += total.z;
            if (p.T > 3u) branch[3u * hd + row] += total.w;
        }
    }
}

// ============================================================================
// Zero-Extra-RAM T=1..4 PLE & GDN Recurrent + Partial-Accept Replay Kernels
// state_cur is READ-ONLY (keeps S_before_t0); state_alt receives S_after_t_{T-1}!
// ============================================================================

kernel void ple_conv_add_tn(
    device float        *hyper        [[buffer(0)]], // [T, 8192]
    device const float  *gated_values [[buffer(1)]], // [T, 8192]
    device const float  *normed       [[buffer(2)]], // [T, 8192]
    device const float  *state_cur    [[buffer(3)]], // [9, 8192] READ-ONLY S_before_t0
    device float        *state_alt    [[buffer(4)]], // [9, 8192] OUT S_after_t_{T-1}
    device const ushort *conv_w       [[buffer(5)]], // [8192, 4] BF16
    device float        *norm_trace   [[buffer(6)]], // [3, 8192] saved normed[0..T-2]
    constant uint       &width        [[buffer(7)]],
    constant uint       &T            [[buffer(8)]],
    uint c                            [[thread_position_in_grid]]
) {
    if (c >= width) return;
    float s[9];
    for (uint t = 0; t < 9u; ++t) s[t] = state_cur[t * width + c];
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    for (uint b = 0; b < T; ++b) {
        float nb = normed[b * width + c];
        if (b + 1u < T) norm_trace[b * width + c] = nb;
        float cv = silu_f(s[0] * w0 + s[3] * w1 + s[6] * w2 + nb * w3);
        hyper[b * width + c] += gated_values[b * width + c] + cv;
        for (uint t = 0; t < 8u; ++t) s[t] = s[t + 1u];
        s[8] = nb;
    }
    for (uint t = 0; t < 9u; ++t) state_alt[t * width + c] = s[t];
}

kernel void ple_conv_replay(
    device float       *state_cur  [[buffer(0)]], // [9, 8192] in-place advance by steps (1..3)
    device const float *norm_trace [[buffer(1)]], // [3, 8192]
    constant uint      &width      [[buffer(2)]],
    constant uint      &steps      [[buffer(3)]],
    uint c                         [[thread_position_in_grid]]
) {
    if (c >= width) return;
    float s[9];
    for (uint t = 0; t < 9u; ++t) s[t] = state_cur[t * width + c];
    for (uint b = 0; b < steps; ++b) {
        for (uint t = 0; t < 8u; ++t) s[t] = s[t + 1u];
        s[8] = norm_trace[b * width + c];
    }
    for (uint t = 0; t < 9u; ++t) state_cur[t * width + c] = s[t];
}

kernel void gdn_conv1d_step_tn(
    device const float  *qkv        [[buffer(0)]], // [T, 8192]
    device const float  *state_cur  [[buffer(1)]], // [3, 8192] READ-ONLY S_before_t0
    device float        *state_alt  [[buffer(2)]], // [3, 8192] OUT S_after_t_{T-1}
    device const ushort *conv_w     [[buffer(3)]], // [8192, 4] BF16
    device float        *conv_out   [[buffer(4)]], // [T, 8192]
    device half         *qkv_trace  [[buffer(5)]], // [3, 8192] FP16 saved qkv[0..T-2]
    device half         *conv_trace [[buffer(6)]], // [3, 8192] FP16 saved conv_out[0..T-2]
    constant uint       &C          [[buffer(7)]],
    constant uint       &T          [[buffer(8)]],
    uint c                          [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float s0 = state_cur[0u * C + c];
    float s1 = state_cur[1u * C + c];
    float s2 = state_cur[2u * C + c];
    float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    for (uint b = 0; b < T; ++b) {
        float xb = qkv[b * C + c];
        float co = silu_f(s0 * w0 + s1 * w1 + s2 * w2 + xb * w3);
        conv_out[b * C + c] = co;
        if (b + 1u < T) {
            qkv_trace[b * C + c] = half(xb);
            conv_trace[b * C + c] = half(co);
        }
        s0 = s1;
        s1 = s2;
        s2 = xb;
    }
    state_alt[0u * C + c] = s0;
    state_alt[1u * C + c] = s1;
    state_alt[2u * C + c] = s2;
}

kernel void gdn_conv1d_replay(
    device float       *state_cur [[buffer(0)]], // [3, 8192] in-place advance by steps (1..3)
    device const half  *qkv_trace [[buffer(1)]], // [3, 8192]
    constant uint      &C         [[buffer(2)]],
    constant uint      &steps     [[buffer(3)]],
    uint c                        [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float s0 = state_cur[0u * C + c];
    float s1 = state_cur[1u * C + c];
    float s2 = state_cur[2u * C + c];
    for (uint b = 0; b < steps; ++b) {
        float xb = float(qkv_trace[b * C + c]);
        s0 = s1;
        s1 = s2;
        s2 = xb;
    }
    state_cur[0u * C + c] = s0;
    state_cur[1u * C + c] = s1;
    state_cur[2u * C + c] = s2;
}

kernel void gdn_recurrent_step_tn(
    device const float  *conv_out  [[buffer(0)]], // [T, 8192]
    device const float  *a_in      [[buffer(1)]], // [T, 32]
    device const float  *b_in      [[buffer(2)]], // [T, 32]
    device const ushort *A_log     [[buffer(3)]], // [32]
    device const ushort *dt_bias   [[buffer(4)]], // [32]
    device const half   *state_cur [[buffer(5)]], // READ-ONLY S_before_t0
    device half         *state_alt [[buffer(6)]], // OUT S_after_t_{T-1}
    device float        *y_out     [[buffer(7)]], // [T, 4096]
    device float        *ab_trace  [[buffer(8)]], // [3, 64] saved (a[32], b[32]) for b=0..T-2
    constant uint       &T         [[buffer(9)]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint dv_idx = tgid.y * 4u + sg_id;
    const uint hk = hv >> 1;
    const float exp_A = exp(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    ulong st_off = (ulong(hv) * 128u + dv_idx) * 128u;
    device const half4 *st_cur4 = reinterpret_cast<device const half4 *>(state_cur + st_off);
    device half4 *st_alt4 = reinterpret_cast<device half4 *>(state_alt + st_off);
    float4 sv = float4(st_cur4[lane]);

    for (uint b = 0; b < T; ++b) {
        device const float *co = conv_out + b * 8192u;
        float4 qv = reinterpret_cast<device const float4 *>(co + hk * 128u)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(co + 2048u + hk * 128u)[lane];
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float av = a_in[b * 32u + hv];
        float bv = b_in[b * 32u + hv];
        if (dv_idx == 0u && lane == 0u && b + 1u < T) {
            ab_trace[b * 64u + hv] = av;
            ab_trace[b * 64u + 32u + hv] = bv;
        }
        float x_sp = av + dt_b;
        float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
        float g = exp(-exp_A * sp);
        float beta = sigmoid_f(bv);

        sv *= g;
        float kv_mem = simd_sum(dot(sv, kv));
        float delta = (co[4096u + hv * 128u + dv_idx] - kv_mem) * beta;
        sv = fma(kv, float4(delta), sv);
        float out_v = simd_sum(dot(sv, qv));
        if (lane == 0u) y_out[b * 4096u + hv * 128u + dv_idx] = out_v;
        sv = float4(half4(sv)); // match exact per-token FP16 state rounding of T=1!
    }
    st_alt4[lane] = half4(sv);
}

kernel void gdn_recurrent_replay(
    device const half   *conv_trace [[buffer(0)]], // [3, 8192] FP16
    device const float  *ab_trace   [[buffer(1)]], // [3, 64] FP32
    device const ushort *A_log      [[buffer(2)]], // [32]
    device const ushort *dt_bias    [[buffer(3)]], // [32]
    device half         *state_cur  [[buffer(4)]], // in-place advance S_before_t0 -> S_after_{steps-1}
    constant uint       &steps      [[buffer(5)]], // 1..3
    uint lane                       [[thread_index_in_simdgroup]],
    uint3 tgid                      [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint dv_idx = tgid.y;
    const uint hk = hv >> 1;
    const float exp_A = exp(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    ulong st_off = (ulong(hv) * 128u + dv_idx) * 128u;
    device half4 *st_cur4 = reinterpret_cast<device half4 *>(state_cur + st_off);
    float4 sv = float4(st_cur4[lane]);

    for (uint b = 0; b < steps; ++b) {
        device const half *co = conv_trace + b * 8192u;
        float4 kv = float4(reinterpret_cast<device const half4 *>(co + 2048u + hk * 128u)[lane]);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        float av = ab_trace[b * 64u + hv];
        float bv = ab_trace[b * 64u + 32u + hv];
        float x_sp = av + dt_b;
        float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
        float g = exp(-exp_A * sp);
        float beta = sigmoid_f(bv);

        sv *= g;
        float kv_mem = simd_sum(dot(sv, kv));
        float delta = (float(co[4096u + hv * 128u + dv_idx]) - kv_mem) * beta;
        sv = fma(kv, float4(delta), sv);
    }
    st_cur4[lane] = half4(sv);
}

// Fast GPU Argmax + Softmax Confidence (max_prob) for T in {1..4}: 1 TG (256 threads) per token!
kernel void argmax_conf_tn(
    device const float *logits    [[buffer(0)]], // [T, vocab]
    device int         *out_ids   [[buffer(1)]], // [T]
    device float       *out_probs [[buffer(2)]], // [T]
    constant uint      &vocab     [[buffer(3)]],
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    device const float *lg = logits + ulong(b) * vocab;
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = tid; i < vocab; i += 256u) {
        float v = lg[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }

    threadgroup float tg_v[256];
    threadgroup int tg_i[256];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            if (tg_v[tid + s] > tg_v[tid]) {
                tg_v[tid] = tg_v[tid + s];
                tg_i[tid] = tg_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_v = tg_v[0];
    int max_id = tg_i[0];

    float lsum = 0.0f;
    for (uint i = tid; i < vocab; i += 256u) {
        lsum += exp(lg[i] - max_v);
    }
    tg_v[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) tg_v[tid] += tg_v[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_ids[b] = max_id;
        out_probs[b] = 1.0f / max(tg_v[0], 1.0f);
    }
}

// ============================================================================
// Sprint 1A: Zero-Barrier 8-SG Split-KV FlashAttention (BF16 & INT8 per-pos/head)
// Replaces 2*seq_len serial threadgroup_barriers with 0 inner barriers + 1 merge!
// ============================================================================

inline float4 bf16x4_to_f32(ushort4 v) {
    return float4(bf16_to_f32(v.x), bf16_to_f32(v.y), bf16_to_f32(v.z), bf16_to_f32(v.w));
}

kernel void attn_prep_kv_store_q8(
    device const float  *k_in    [[buffer(0)]], // [T, kv_heads, head_dim]
    device const float  *v_in    [[buffer(1)]], // [T, kv_heads, head_dim]
    device const ushort *k_norm  [[buffer(2)]], // [head_dim] (unused if !(flags & 2))
    device char         *k_cache [[buffer(3)]], // [kv_heads, max_seq, head_dim] int8
    device char         *v_cache [[buffer(4)]], // [kv_heads, max_seq, head_dim] int8
    device float        *k_scale [[buffer(5)]], // [kv_heads, max_seq]
    device float        *v_scale [[buffer(6)]], // [kv_heads, max_seq]
    constant AttnPrepParams &p   [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint cur_pos = p.pos + b;
    const uint hd = p.head_dim;
    const uint nsg = hd >> 5;
    const bool has_norm = (p.flags & 2u) != 0u;
    const bool one_plus = (p.flags & 4u) != 0u;

    const ulong base = ulong(b * p.kv_heads + head) * hd;
    const float kv = k_in[base + tid];
    const float vv = v_in[base + tid];

    threadgroup float buf[256];
    threadgroup float partial[8];
    if (has_norm) {
        float sg = simd_sum(kv * kv);
        if ((tid & 31u) == 0u) partial[tid >> 5] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < nsg; ++s) tot += partial[s];
            partial[0] = rsqrt(tot / float(hd) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wv = bf16_to_f32(k_norm[tid]);
        buf[tid] = kv * partial[0] * (one_plus ? (1.0f + wv) : wv);
    } else {
        buf[tid] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_k = buf[tid];
    const uint rdim = p.rotary_dim;
    const uint rhalf = rdim >> 1;
    if (tid < rdim) {
        uint pair = tid < rhalf ? tid : (tid - rhalf);
        float inv_f = pow(p.rope_theta, -float(pair * 2u) / float(rdim));
        float ang = float(cur_pos) * inv_f;
        float c = cos(ang), s = sin(ang);
        float x1 = buf[pair];
        float x2 = buf[pair + rhalf];
        out_k = tid < rhalf ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }

    // Per-(pos, head) symmetric absmax quantization for K and V
    threadgroup float partial_v[8];
    float km = simd_max(abs(out_k));
    float vm = simd_max(abs(vv));
    if ((tid & 31u) == 0u) {
        partial[tid >> 5] = km;
        partial_v[tid >> 5] = vm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ak = 0.0f, av = 0.0f;
        for (uint s = 0u; s < nsg; ++s) { ak = max(ak, partial[s]); av = max(av, partial_v[s]); }
        partial[0] = max(ak / 127.0f, 1e-8f);
        partial_v[0] = max(av / 127.0f, 1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float ks = partial[0];
    const float vs = partial_v[0];
    const ulong sc_idx = ulong(head) * p.max_seq + cur_pos;
    if (tid == 0u) {
        k_scale[sc_idx] = ks;
        v_scale[sc_idx] = vs;
    }
    const ulong dst = sc_idx * hd + tid;
    k_cache[dst] = char(clamp(rint(out_k / ks), -127.0f, 127.0f));
    v_cache[dst] = char(clamp(rint(vv / vs), -127.0f, 127.0f));
}

// 8-Simdgroup Split-KV FlashAttention (BF16 KV): 0 inner barriers, supports head_dim in {64, 128, 256} & any GQA ratio!
kernel void attn_sdpa_gate_split(
    device const float  *q_in    [[buffer(0)]], // [T, q_heads, head_dim]
    device const float  *gate    [[buffer(1)]], // [T, q_heads, head_dim]
    device const ushort *k_cache [[buffer(2)]], // [kv_heads, max_seq, head_dim]
    device const ushort *v_cache [[buffer(3)]], // [kv_heads, max_seq, head_dim]
    device float        *out     [[buffer(4)]], // [T, q_heads, head_dim]
    constant AttnPrepParams &p   [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint hd = p.head_dim;
    const uint kv_head = head / (p.q_heads / p.kv_heads);
    const uint seq_len = p.pos + b + 1u;
    const bool has_gate = (p.flags & 1u) != 0u;

    threadgroup float  sh_m[8];
    threadgroup float  sh_l[8];
    threadgroup float4 sh_a0[256];
    threadgroup float4 sh_a1[256];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (hd == 256u) {
        const ulong q_base4 = ulong(b * p.q_heads + head) * 64u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_in) + q_base4;
        const float4 q0 = q4[lane * 2u] * p.attn_scale;
        const float4 q1 = q4[lane * 2u + 1u] * p.attn_scale;

        device const ushort4 *k4 = reinterpret_cast<device const ushort4 *>(k_cache) + ulong(kv_head) * ulong(p.max_seq) * 64u;
        device const ushort4 *v4 = reinterpret_cast<device const ushort4 *>(v_cache) + ulong(kv_head) * ulong(p.max_seq) * 64u;

        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off4 = ulong(t) * 64u + lane * 2u;
            const float4 k0 = bf16x4_to_f32(k4[off4]);
            const float4 k1 = bf16x4_to_f32(k4[off4 + 1u]);
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const float4 v0 = bf16x4_to_f32(v4[off4]);
            const float4 v1 = bf16x4_to_f32(v4[off4 + 1u]);
            acc0 = fma(float4(beta), v0, acc0 * alpha);
            acc1 = fma(float4(beta), v1, acc1 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = acc0;
        sh_a1[sg * 32u + lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float4 ga0 = float4(0.0f), ga1 = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane], float4(w), ga0);
                    ga1 = fma(sh_a1[s * 32u + lane], float4(w), ga1);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float4 o0 = ga0 * inv_l, o1 = ga1 * inv_l;
            if (has_gate) {
                device const float4 *g4 = reinterpret_cast<device const float4 *>(gate) + q_base4;
                float4 gv0 = g4[lane * 2u], gv1 = g4[lane * 2u + 1u];
                o0 *= float4(sigmoid_f(gv0.x), sigmoid_f(gv0.y), sigmoid_f(gv0.z), sigmoid_f(gv0.w));
                o1 *= float4(sigmoid_f(gv1.x), sigmoid_f(gv1.y), sigmoid_f(gv1.z), sigmoid_f(gv1.w));
            }
            device float4 *o4 = reinterpret_cast<device float4 *>(out) + q_base4;
            o4[lane * 2u] = o0;
            o4[lane * 2u + 1u] = o1;
        }
    } else if (hd == 128u) {
        const ulong q_base4 = ulong(b * p.q_heads + head) * 32u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_in) + q_base4;
        const float4 q0 = q4[lane] * p.attn_scale;

        device const ushort4 *k4 = reinterpret_cast<device const ushort4 *>(k_cache) + ulong(kv_head) * ulong(p.max_seq) * 32u;
        device const ushort4 *v4 = reinterpret_cast<device const ushort4 *>(v_cache) + ulong(kv_head) * ulong(p.max_seq) * 32u;

        float4 acc0 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off4 = ulong(t) * 32u + lane;
            const float4 k0 = bf16x4_to_f32(k4[off4]);
            const float score = simd_sum(dot(q0, k0));
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const float4 v0 = bf16x4_to_f32(v4[off4]);
            acc0 = fma(float4(beta), v0, acc0 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = acc0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float4 ga0 = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane], float4(w), ga0);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float4 o0 = ga0 * inv_l;
            if (has_gate) {
                device const float4 *g4 = reinterpret_cast<device const float4 *>(gate) + q_base4;
                float4 gv0 = g4[lane];
                o0 *= float4(sigmoid_f(gv0.x), sigmoid_f(gv0.y), sigmoid_f(gv0.z), sigmoid_f(gv0.w));
            }
            device float4 *o4 = reinterpret_cast<device float4 *>(out) + q_base4;
            o4[lane] = o0;
        }
    } else { // hd == 64u
        const ulong q_base2 = ulong(b * p.q_heads + head) * 32u;
        device const float2 *q2 = reinterpret_cast<device const float2 *>(q_in) + q_base2;
        const float2 q0 = q2[lane] * p.attn_scale;

        device const ushort2 *k2 = reinterpret_cast<device const ushort2 *>(k_cache) + ulong(kv_head) * ulong(p.max_seq) * 32u;
        device const ushort2 *v2 = reinterpret_cast<device const ushort2 *>(v_cache) + ulong(kv_head) * ulong(p.max_seq) * 32u;

        float2 acc0 = float2(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off2 = ulong(t) * 32u + lane;
            const ushort2 kr = k2[off2];
            const float2 k0 = float2(bf16_to_f32(kr.x), bf16_to_f32(kr.y));
            const float score = simd_sum(dot(q0, k0));
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const ushort2 vr = v2[off2];
            const float2 v0 = float2(bf16_to_f32(vr.x), bf16_to_f32(vr.y));
            acc0 = fma(float2(beta), v0, acc0 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = float4(acc0.x, acc0.y, 0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float2 ga0 = float2(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane].xy, float2(w), ga0);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float2 o0 = ga0 * inv_l;
            if (has_gate) {
                device const float2 *g2 = reinterpret_cast<device const float2 *>(gate) + q_base2;
                float2 gv0 = g2[lane];
                o0 *= float2(sigmoid_f(gv0.x), sigmoid_f(gv0.y));
            }
            device float2 *o2 = reinterpret_cast<device float2 *>(out) + q_base2;
            o2[lane] = o0;
        }
    }
}

// 8-Simdgroup Split-KV FlashAttention (INT8 per-(pos,head) KV): 2x less DRAM, supports head_dim in {64, 128, 256} & any GQA ratio!
kernel void attn_sdpa_gate_split_q8(
    device const float *q_in    [[buffer(0)]], // [T, q_heads, head_dim]
    device const float *gate    [[buffer(1)]], // [T, q_heads, head_dim]
    device const char  *k_cache [[buffer(2)]], // [kv_heads, max_seq, head_dim] int8
    device const char  *v_cache [[buffer(3)]], // [kv_heads, max_seq, head_dim] int8
    device const float *k_scale [[buffer(4)]], // [kv_heads, max_seq]
    device const float *v_scale [[buffer(5)]], // [kv_heads, max_seq]
    device float       *out     [[buffer(6)]], // [T, q_heads, head_dim]
    constant AttnPrepParams &p  [[buffer(7)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint head = tgid.x;
    const uint b = tgid.y;
    const uint hd = p.head_dim;
    const uint kv_head = head / (p.q_heads / p.kv_heads);
    const uint seq_len = p.pos + b + 1u;
    const bool has_gate = (p.flags & 1u) != 0u;
    const ulong sc_base = ulong(kv_head) * ulong(p.max_seq);

    threadgroup float  sh_m[8];
    threadgroup float  sh_l[8];
    threadgroup float4 sh_a0[256];
    threadgroup float4 sh_a1[256];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (hd == 256u) {
        const ulong q_base4 = ulong(b * p.q_heads + head) * 64u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_in) + q_base4;
        const float4 q0 = q4[lane * 2u] * p.attn_scale;
        const float4 q1 = q4[lane * 2u + 1u] * p.attn_scale;

        device const char4 *k4 = reinterpret_cast<device const char4 *>(k_cache) + sc_base * 64u;
        device const char4 *v4 = reinterpret_cast<device const char4 *>(v_cache) + sc_base * 64u;

        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off4 = ulong(t) * 64u + lane * 2u;
            const float4 k0 = float4(k4[off4]);
            const float4 k1 = float4(k4[off4 + 1u]);
            const float ks = k_scale[sc_base + t];
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * ks;
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const float bv = beta * v_scale[sc_base + t];
            const float4 v0 = float4(v4[off4]);
            const float4 v1 = float4(v4[off4 + 1u]);
            acc0 = fma(float4(bv), v0, acc0 * alpha);
            acc1 = fma(float4(bv), v1, acc1 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = acc0;
        sh_a1[sg * 32u + lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float4 ga0 = float4(0.0f), ga1 = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane], float4(w), ga0);
                    ga1 = fma(sh_a1[s * 32u + lane], float4(w), ga1);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float4 o0 = ga0 * inv_l, o1 = ga1 * inv_l;
            if (has_gate) {
                device const float4 *g4 = reinterpret_cast<device const float4 *>(gate) + q_base4;
                float4 gv0 = g4[lane * 2u], gv1 = g4[lane * 2u + 1u];
                o0 *= float4(sigmoid_f(gv0.x), sigmoid_f(gv0.y), sigmoid_f(gv0.z), sigmoid_f(gv0.w));
                o1 *= float4(sigmoid_f(gv1.x), sigmoid_f(gv1.y), sigmoid_f(gv1.z), sigmoid_f(gv1.w));
            }
            device float4 *o4 = reinterpret_cast<device float4 *>(out) + q_base4;
            o4[lane * 2u] = o0;
            o4[lane * 2u + 1u] = o1;
        }
    } else if (hd == 128u) {
        const ulong q_base4 = ulong(b * p.q_heads + head) * 32u;
        device const float4 *q4 = reinterpret_cast<device const float4 *>(q_in) + q_base4;
        const float4 q0 = q4[lane] * p.attn_scale;

        device const char4 *k4 = reinterpret_cast<device const char4 *>(k_cache) + sc_base * 32u;
        device const char4 *v4 = reinterpret_cast<device const char4 *>(v_cache) + sc_base * 32u;

        float4 acc0 = float4(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off4 = ulong(t) * 32u + lane;
            const float4 k0 = float4(k4[off4]);
            const float ks = k_scale[sc_base + t];
            const float score = simd_sum(dot(q0, k0)) * ks;
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const float bv = beta * v_scale[sc_base + t];
            const float4 v0 = float4(v4[off4]);
            acc0 = fma(float4(bv), v0, acc0 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = acc0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float4 ga0 = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane], float4(w), ga0);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float4 o0 = ga0 * inv_l;
            if (has_gate) {
                device const float4 *g4 = reinterpret_cast<device const float4 *>(gate) + q_base4;
                float4 gv0 = g4[lane];
                o0 *= float4(sigmoid_f(gv0.x), sigmoid_f(gv0.y), sigmoid_f(gv0.z), sigmoid_f(gv0.w));
            }
            device float4 *o4 = reinterpret_cast<device float4 *>(out) + q_base4;
            o4[lane] = o0;
        }
    } else { // hd == 64u
        const ulong q_base2 = ulong(b * p.q_heads + head) * 32u;
        device const float2 *q2 = reinterpret_cast<device const float2 *>(q_in) + q_base2;
        const float2 q0 = q2[lane] * p.attn_scale;

        device const char2 *k2 = reinterpret_cast<device const char2 *>(k_cache) + sc_base * 32u;
        device const char2 *v2 = reinterpret_cast<device const char2 *>(v_cache) + sc_base * 32u;

        float2 acc0 = float2(0.0f);
        for (uint t = sg; t < seq_len; t += 8u) {
            const ulong off2 = ulong(t) * 32u + lane;
            const float2 k0 = float2(k2[off2]);
            const float ks = k_scale[sc_base + t];
            const float score = simd_sum(dot(q0, k0)) * ks;
            const float new_max = max(m_max, score);
            const float alpha = (l_sum == 0.0f) ? 0.0f : exp(m_max - new_max);
            const float beta  = exp(score - new_max);
            const float bv = beta * v_scale[sc_base + t];
            const float2 v0 = float2(v2[off2]);
            acc0 = fma(float2(bv), v0, acc0 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_max;
        }
        if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
        sh_a0[sg * 32u + lane] = float4(acc0.x, acc0.y, 0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) if (sh_l[s] > 0.0f) gm = max(gm, sh_m[s]);
            float gl = 0.0f;
            float2 ga0 = float2(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_l[s] > 0.0f) {
                    float w = exp(sh_m[s] - gm);
                    gl = fma(sh_l[s], w, gl);
                    ga0 = fma(sh_a0[s * 32u + lane].xy, float2(w), ga0);
                }
            }
            float inv_l = 1.0f / max(gl, 1e-12f);
            float2 o0 = ga0 * inv_l;
            if (has_gate) {
                device const float2 *g2 = reinterpret_cast<device const float2 *>(gate) + q_base2;
                float2 gv0 = g2[lane];
                o0 *= float2(sigmoid_f(gv0.x), sigmoid_f(gv0.y));
            }
            device float2 *o2 = reinterpret_cast<device float2 *>(out) + q_base2;
            o2[lane] = o0;
        }
    }
}

// ============================================================================
// Sprint 1C: Zero-Extra-RAM FlashHead Indexed QMV for MTP Drafts (Q4 & Q6)
// Reads only selected active rows directly from lm_head in resident_buf!
// ============================================================================

kernel void qmv_q4_indexed(
    device const float  *x       [[buffer(0)]],
    device const uchar  *w       [[buffer(1)]],
    device const ushort *scales  [[buffer(2)]],
    device const ushort *biases  [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant QMVParams  &p       [[buffer(5)]],
    device const uint   *row_ids [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint o0 = (tgid * 4u + sg_id) * 2u;
    const uint o1 = o0 + 1u;
    if (o0 >= p.out_dim) return;
    const bool a1 = (o1 < p.out_dim);
    const uint r0 = row_ids[o0];
    const uint r1 = a1 ? row_ids[o1] : r0;

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint w2_stride = p.in_dim >> 4;

    device const uint2  *w0 = reinterpret_cast<device const uint2 *>(w) + ulong(r0) * w2_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint2  *w1 = a1 ? (reinterpret_cast<device const uint2 *>(w) + ulong(r1) * w2_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc0 = 0.0f, acc1 = 0.0f;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;
        const float4 a0 = x4[k4], a1v = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
        const float4 sa = a0 + a1v + a2 + a3;
        const float xsum = (sa.x + sa.y) + (sa.z + sa.w);
        acc0 = fma(unpack_q4_dot16(w0[widx], a0, a1v, a2, a3), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(b0[g]), acc0));
        if (a1) {
            acc1 = fma(unpack_q4_dot16(w1[widx], a0, a1v, a2, a3), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(b1[g]), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[o0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[o1] = acc1;
    }
}

kernel void qmv_q6_indexed(
    device const float  *x       [[buffer(0)]],
    device const uchar  *w       [[buffer(1)]],
    device const ushort *scales  [[buffer(2)]],
    device const ushort *biases  [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant QMVParams  &p       [[buffer(5)]],
    device const uint   *row_ids [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint o0 = (tgid * 4u + sg_id) * 2u;
    const uint o1 = o0 + 1u;
    if (o0 >= p.out_dim) return;
    const bool a1 = (o1 < p.out_dim);
    const uint r0 = row_ids[o0];
    const uint r1 = a1 ? row_ids[o1] : r0;

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint u32_row = (p.in_dim * 3u) >> 4;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);

    device const uint   *w0 = reinterpret_cast<device const uint *>(w) + ulong(r0) * u32_row;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint   *w1 = a1 ? (reinterpret_cast<device const uint *>(w) + ulong(r1) * u32_row) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint u32_per_g = (gs == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const float4 a0 = x4[k4], a1v = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
        const float4 sv = a0 + a1v + a2 + a3;
        const float xsum = (sv.x + sv.y) + (sv.z + sv.w);
        const uint uoff = g * u32_per_g + sub * 3u;
        acc0 = fma(unpack_q6_dot16(w0[uoff], w0[uoff + 1u], w0[uoff + 2u], a0, a1v, a2, a3), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(b0[g]), acc0));
        if (a1) {
            acc1 = fma(unpack_q6_dot16(w1[uoff], w1[uoff + 1u], w1[uoff + 2u], a0, a1v, a2, a3), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(b1[g]), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[o0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[o1] = acc1;
    }
}

kernel void qmv_q8_indexed(
    device const float  *x       [[buffer(0)]],
    device const uchar  *w       [[buffer(1)]],
    device const ushort *scales  [[buffer(2)]],
    device const ushort *biases  [[buffer(3)]],
    device float        *y       [[buffer(4)]],
    constant QMVParams  &p       [[buffer(5)]],
    device const uint   *row_ids [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint o0 = (tgid * 4u + sg_id) * 2u;
    const uint o1 = o0 + 1u;
    if (o0 >= p.out_dim) return;
    const bool a1 = (o1 < p.out_dim);
    const uint r0 = row_ids[o0];
    const uint r1 = a1 ? row_ids[o1] : r0;

    const uint gs = p.group_size;
    const uint ng = p.in_dim / gs;
    const uint w4_stride = p.in_dim >> 4;

    device const uint4  *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * w4_stride;
    device const ushort *s0 = scales + ulong(r0) * ng;
    device const ushort *b0 = biases + ulong(r0) * ng;

    device const uint4  *w1 = a1 ? (reinterpret_cast<device const uint4 *>(w) + ulong(r1) * w4_stride) : w0;
    device const ushort *s1 = a1 ? (scales + ulong(r1) * ng) : s0;
    device const ushort *b1 = a1 ? (biases + ulong(r1) * ng) : b0;

    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc0 = 0.0f, acc1 = 0.0f;

    const uint g_shift = (gs == 64u) ? 2u : 3u;
    const uint g_step  = (gs == 64u) ? 8u : 4u;
    const uint k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;
        const float4 a0 = x4[k4], a1v = x4[k4 + 1u], a2 = x4[k4 + 2u], a3 = x4[k4 + 3u];
        const float4 sa = a0 + a1v + a2 + a3;
        const float xsum = (sa.x + sa.y) + (sa.z + sa.w);
        {
            const uint4 wv = w0[widx];
            float d = dot(float4(as_type<uchar4>(wv.x)), a0)
                    + dot(float4(as_type<uchar4>(wv.y)), a1v)
                    + dot(float4(as_type<uchar4>(wv.z)), a2)
                    + dot(float4(as_type<uchar4>(wv.w)), a3);
            acc0 = fma(d, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(b0[g]), acc0));
        }
        if (a1) {
            const uint4 wv = w1[widx];
            float d = dot(float4(as_type<uchar4>(wv.x)), a0)
                    + dot(float4(as_type<uchar4>(wv.y)), a1v)
                    + dot(float4(as_type<uchar4>(wv.z)), a2)
                    + dot(float4(as_type<uchar4>(wv.w)), a3);
            acc1 = fma(d, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(b1[g]), acc1));
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) y[o0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[o1] = acc1;
    }
}

kernel void argmax_conf_indexed(
    device const float *logits    [[buffer(0)]],
    device const uint  *row_ids   [[buffer(1)]],
    device int         *out_ids   [[buffer(2)]],
    device float       *out_probs [[buffer(3)]],
    constant uint      &n_rows    [[buffer(4)]],
    uint b                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    device const float *lg = logits + ulong(b) * n_rows;
    float best_v = -INFINITY;
    int best_i = 0;
    for (uint i = tid; i < n_rows; i += 256u) {
        float v = lg[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    threadgroup float tg_v[256];
    threadgroup int tg_i[256];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && tg_v[tid + s] > tg_v[tid]) {
            tg_v[tid] = tg_v[tid + s];
            tg_i[tid] = tg_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_v = tg_v[0];
    int max_pos = tg_i[0];
    float lsum = 0.0f;
    for (uint i = tid; i < n_rows; i += 256u) lsum += exp(lg[i] - max_v);
    tg_v[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) tg_v[tid] += tg_v[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_ids[b] = int(row_ids[max_pos]);
        out_probs[b] = 1.0f / max(tg_v[0], 1.0f);
    }
}

// ============================================================================
// Sprint 2A: Wide Batched Prefill (T <= 32, 32x32 Simdgroup-MMA GEMM +
// In-Place Batched GDN/PLE + Expert-Grouped Wave-Split Batched MoE)
// ============================================================================

kernel void qmm_q4_pf(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup float wt[4 * 256]; // [lw 0..3][n 0..7][lrow 0..31]
    const uint T = p.batch_t;
    const uint t0 = tg.x * 32u + sg * 8u;
    const uint rbase = tg.y * 32u;
    const uint lrow = tid & 31u;
    const uint lw = tid >> 5;
    const uint grow = min(rbase + lrow, p.out_dim - 1u);
    const uint k_tiles = p.in_dim >> 5;
    const uint ng = p.in_dim / p.group_size;
    const uint g_shift = (p.group_size == 32u) ? 0u : ((p.group_size == 64u) ? 1u : 2u);

    device const uint   *wq   = reinterpret_cast<device const uint *>(w) + ulong(grow) * (p.in_dim >> 3);
    device const ushort *srow = scales + ulong(grow) * ng;
    device const ushort *brow = biases + ulong(grow) * ng;
    device const float  *xs   = x + ulong(t0 < T ? t0 : 0u) * p.in_dim;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const uint g = kt >> g_shift;
        const float sc = bf16_to_f32(srow[g]);
        const float bi = bf16_to_f32(brow[g]);
        const uint u = wq[kt * 4u + lw];
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            wt[lw * 256u + n * 32u + lrow] = fma(float((u >> (4u * n)) & 15u), sc, bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kb = kt << 5;
        #pragma unroll
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_float8x8 a;
            simdgroup_load(a, xs + kb + sub * 8u, p.in_dim);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wt + sub * 256u + c * 8u, 32);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[c], wt + sg * 256u + c * 8u, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (rbase + lane < p.out_dim) {
        for (uint i = 0; i < 8u; ++i) {
            const uint t = t0 + i;
            if (t < T) y[ulong(t) * p.out_dim + rbase + lane] = wt[sg * 256u + i * 32u + lane];
        }
    }
}

kernel void qmm_q6_pf(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup float wt[4 * 256];
    const uint T = p.batch_t;
    const uint t0 = tg.x * 32u + sg * 8u;
    const uint rbase = tg.y * 32u;
    const uint lrow = tid & 31u;
    const uint lw = tid >> 5;
    const uint grow = min(rbase + lrow, p.out_dim - 1u);
    const uint k_tiles = p.in_dim >> 5;
    const uint ng = p.in_dim / p.group_size;
    const uint g_shift = (p.group_size == 32u) ? 0u : ((p.group_size == 64u) ? 1u : 2u);
    const uint u32_row = (p.in_dim * 3u) >> 4;

    device const uint   *wq   = reinterpret_cast<device const uint *>(w) + ulong(grow) * u32_row;
    device const ushort *srow = scales + ulong(grow) * ng;
    device const ushort *brow = biases + ulong(grow) * ng;
    device const float  *xs   = x + ulong(t0 < T ? t0 : 0u) * p.in_dim;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint pair = lw >> 1;
    const uint half_i = lw & 1u;
    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const uint g = kt >> g_shift;
        const float sc = bf16_to_f32(srow[g]);
        const float bi = bf16_to_f32(brow[g]);
        const uint base_u = kt * 6u + pair * 3u;
        float vals[8];
        if (half_i == 0u) {
            const uint u0 = wq[base_u];
            const uint u1 = wq[base_u + 1u];
            vals[0] = float(u0 & 0x3Fu);
            vals[1] = float((u0 >> 6) & 0x3Fu);
            vals[2] = float((u0 >> 12) & 0x3Fu);
            vals[3] = float((u0 >> 18) & 0x3Fu);
            vals[4] = float((u0 >> 24) & 0x3Fu);
            vals[5] = float(((u0 >> 30) | (u1 << 2)) & 0x3Fu);
            vals[6] = float((u1 >> 4) & 0x3Fu);
            vals[7] = float((u1 >> 10) & 0x3Fu);
        } else {
            const uint u1 = wq[base_u + 1u];
            const uint u2 = wq[base_u + 2u];
            vals[0] = float((u1 >> 16) & 0x3Fu);
            vals[1] = float((u1 >> 22) & 0x3Fu);
            vals[2] = float(((u1 >> 28) | (u2 << 4)) & 0x3Fu);
            vals[3] = float((u2 >> 2) & 0x3Fu);
            vals[4] = float((u2 >> 8) & 0x3Fu);
            vals[5] = float((u2 >> 14) & 0x3Fu);
            vals[6] = float((u2 >> 20) & 0x3Fu);
            vals[7] = float((u2 >> 26) & 0x3Fu);
        }
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            wt[lw * 256u + n * 32u + lrow] = fma(vals[n], sc, bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kb = kt << 5;
        #pragma unroll
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_float8x8 a;
            simdgroup_load(a, xs + kb + sub * 8u, p.in_dim);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wt + sub * 256u + c * 8u, 32);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[c], wt + sg * 256u + c * 8u, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (rbase + lane < p.out_dim) {
        for (uint i = 0; i < 8u; ++i) {
            const uint t = t0 + i;
            if (t < T) y[ulong(t) * p.out_dim + rbase + lane] = wt[sg * 256u + i * 32u + lane];
        }
    }
}

kernel void qmm_q8_pf(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup float wt[4 * 256];
    const uint T = p.batch_t;
    const uint t0 = tg.x * 32u + sg * 8u;
    const uint rbase = tg.y * 32u;
    const uint lrow = tid & 31u;
    const uint lw = tid >> 5;
    const uint grow = min(rbase + lrow, p.out_dim - 1u);
    const uint k_tiles = p.in_dim >> 5;
    const uint ng = p.in_dim / p.group_size;
    const uint g_shift = (p.group_size == 32u) ? 0u : ((p.group_size == 64u) ? 1u : 2u);

    device const uint2  *wq   = reinterpret_cast<device const uint2 *>(w) + ulong(grow) * (p.in_dim >> 3);
    device const ushort *srow = scales + ulong(grow) * ng;
    device const ushort *brow = biases + ulong(grow) * ng;
    device const float  *xs   = x + ulong(t0 < T ? t0 : 0u) * p.in_dim;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const uint g = kt >> g_shift;
        const float sc = bf16_to_f32(srow[g]);
        const float bi = bf16_to_f32(brow[g]);
        const uint2 uv = wq[kt * 4u + lw];
        const uchar4 b0 = as_type<uchar4>(uv.x);
        const uchar4 b1 = as_type<uchar4>(uv.y);
        wt[lw * 256u + 0u * 32u + lrow] = fma(float(b0.x), sc, bi);
        wt[lw * 256u + 1u * 32u + lrow] = fma(float(b0.y), sc, bi);
        wt[lw * 256u + 2u * 32u + lrow] = fma(float(b0.z), sc, bi);
        wt[lw * 256u + 3u * 32u + lrow] = fma(float(b0.w), sc, bi);
        wt[lw * 256u + 4u * 32u + lrow] = fma(float(b1.x), sc, bi);
        wt[lw * 256u + 5u * 32u + lrow] = fma(float(b1.y), sc, bi);
        wt[lw * 256u + 6u * 32u + lrow] = fma(float(b1.z), sc, bi);
        wt[lw * 256u + 7u * 32u + lrow] = fma(float(b1.w), sc, bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kb = kt << 5;
        #pragma unroll
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_float8x8 a;
            simdgroup_load(a, xs + kb + sub * 8u, p.in_dim);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wt + sub * 256u + c * 8u, 32);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[c], wt + sg * 256u + c * 8u, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (rbase + lane < p.out_dim) {
        for (uint i = 0; i < 8u; ++i) {
            const uint t = t0 + i;
            if (t < T) y[ulong(t) * p.out_dim + rbase + lane] = wt[sg * 256u + i * 32u + lane];
        }
    }
}

kernel void mm_bf16_pf(
    device const float  *x       [[buffer(0)]],
    device const ushort *w       [[buffer(1)]],
    device float        *y       [[buffer(2)]],
    constant uint       &out_dim [[buffer(3)]],
    constant uint       &in_dim  [[buffer(4)]],
    constant uint       &T       [[buffer(5)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    threadgroup float wt[4 * 256];
    const uint t0 = tg.x * 32u + sg * 8u;
    const uint rbase = tg.y * 32u;
    const uint lrow = tid & 31u;
    const uint lw = tid >> 5;
    const uint grow = min(rbase + lrow, out_dim - 1u);
    const uint k_tiles = in_dim >> 5;

    device const uint4 *wq = reinterpret_cast<device const uint4 *>(w) + ulong(grow) * (in_dim >> 3);
    device const float *xs = x + ulong(t0 < T ? t0 : 0u) * in_dim;

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const uint4 uv = wq[kt * 4u + lw];
        wt[lw * 256u + 0u * 32u + lrow] = bf16_to_f32(uv.x & 0xFFFFu);
        wt[lw * 256u + 1u * 32u + lrow] = bf16_to_f32(uv.x >> 16);
        wt[lw * 256u + 2u * 32u + lrow] = bf16_to_f32(uv.y & 0xFFFFu);
        wt[lw * 256u + 3u * 32u + lrow] = bf16_to_f32(uv.y >> 16);
        wt[lw * 256u + 4u * 32u + lrow] = bf16_to_f32(uv.z & 0xFFFFu);
        wt[lw * 256u + 5u * 32u + lrow] = bf16_to_f32(uv.z >> 16);
        wt[lw * 256u + 6u * 32u + lrow] = bf16_to_f32(uv.w & 0xFFFFu);
        wt[lw * 256u + 7u * 32u + lrow] = bf16_to_f32(uv.w >> 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kb = kt << 5;
        #pragma unroll
        for (uint sub = 0; sub < 4u; ++sub) {
            simdgroup_float8x8 a;
            simdgroup_load(a, xs + kb + sub * 8u, in_dim);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wt + sub * 256u + c * 8u, 32);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[c], wt + sg * 256u + c * 8u, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (rbase + lane < out_dim) {
        for (uint i = 0; i < 8u; ++i) {
            const uint t = t0 + i;
            if (t < T) y[ulong(t) * out_dim + rbase + lane] = wt[sg * 256u + i * 32u + lane];
        }
    }
}

// In-place wide prefill PLE dilated conv1d (mutates conv_state in place for T tokens)
kernel void ple_conv_add_pf(
    device float        *hyper        [[buffer(0)]], // [T, 8192]
    device const float  *gated_values [[buffer(1)]], // [T, 8192]
    device const float  *normed       [[buffer(2)]], // [T, 8192]
    device float        *conv_state   [[buffer(3)]], // [9, 8192]
    device const ushort *conv_w       [[buffer(4)]], // [8192, 4] BF16
    constant uint       &width        [[buffer(5)]],
    constant uint       &T            [[buffer(6)]],
    uint c                            [[thread_position_in_grid]]
) {
    if (c >= width) return;
    float s[9];
    #pragma unroll
    for (uint t = 0; t < 9u; ++t) s[t] = conv_state[t * width + c];
    const float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    const float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    const float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    const float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);

    for (uint b = 0; b < T; ++b) {
        const ulong idx = ulong(b) * width + c;
        const float nb = normed[idx];
        const float cv = silu_f(s[0] * w0 + s[3] * w1 + s[6] * w2 + nb * w3);
        hyper[idx] += gated_values[idx] + cv;
        #pragma unroll
        for (uint t = 0; t < 8u; ++t) s[t] = s[t + 1u];
        s[8] = nb;
    }
    #pragma unroll
    for (uint t = 0; t < 9u; ++t) conv_state[t * width + c] = s[t];
}

// In-place wide prefill GDN depthwise conv1d
kernel void gdn_conv1d_step_pf(
    device const float  *qkv        [[buffer(0)]], // [T, 8192]
    device float        *conv_state [[buffer(1)]], // [3, 8192]
    device const ushort *conv_w     [[buffer(2)]], // [8192, 4] BF16
    device float        *conv_out   [[buffer(3)]], // [T, 8192]
    constant uint       &C          [[buffer(4)]],
    constant uint       &T          [[buffer(5)]],
    uint c                          [[thread_position_in_grid]]
) {
    if (c >= C) return;
    float s0 = conv_state[0u * C + c];
    float s1 = conv_state[1u * C + c];
    float s2 = conv_state[2u * C + c];
    const float w0 = bf16_to_f32(conv_w[c * 4u + 0u]);
    const float w1 = bf16_to_f32(conv_w[c * 4u + 1u]);
    const float w2 = bf16_to_f32(conv_w[c * 4u + 2u]);
    const float w3 = bf16_to_f32(conv_w[c * 4u + 3u]);
    for (uint b = 0; b < T; ++b) {
        const ulong idx = ulong(b) * C + c;
        const float xb = qkv[idx];
        conv_out[idx] = silu_f(s0 * w0 + s1 * w1 + s2 * w2 + xb * w3);
        s0 = s1; s1 = s2; s2 = xb;
    }
    conv_state[0u * C + c] = s0;
    conv_state[1u * C + c] = s1;
    conv_state[2u * C + c] = s2;
}

// In-place wide prefill GDN recurrent step: loads FP16 state matrix S into registers ONCE across all T tokens!
// Grid = (1, 32, 32), TPB = 128 (4 simdgroups = 4 dv rows per TG)
kernel void gdn_recurrent_step_pf(
    device const float  *conv_out [[buffer(0)]], // [T, 8192]
    device const float  *a_in     [[buffer(1)]], // [T, 32]
    device const float  *b_in     [[buffer(2)]], // [T, 32]
    device const ushort *A_log    [[buffer(3)]], // [32]
    device const ushort *dt_bias  [[buffer(4)]], // [32]
    device half         *state    [[buffer(5)]], // [32, 128, 128] FP16 in-place
    device float        *y_out    [[buffer(6)]], // [T, 4096]
    constant uint       &T        [[buffer(7)]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    const uint hv = tgid.z;
    const uint dv_idx = tgid.y * 4u + sg;
    const uint hk = hv >> 1;
    const float exp_A = exp(bf16_to_f32(A_log[hv]));
    const float dt_b = bf16_to_f32(dt_bias[hv]);

    const ulong st_off = (ulong(hv) * 128u + dv_idx) * 128u;
    device half4 *st4 = reinterpret_cast<device half4 *>(state + st_off);
    float4 sv = float4(st4[lane]);

    for (uint b = 0; b < T; ++b) {
        device const float *co = conv_out + ulong(b) * 8192u;
        float4 qv = reinterpret_cast<device const float4 *>(co + hk * 128u)[lane];
        float4 kv = reinterpret_cast<device const float4 *>(co + 2048u + hk * 128u)[lane];
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * rsqrt(128.0f);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        const float x_sp = a_in[b * 32u + hv] + dt_b;
        const float sp = x_sp > 20.0f ? x_sp : log(1.0f + exp(x_sp));
        const float g = exp(-exp_A * sp);
        const float beta = sigmoid_f(b_in[b * 32u + hv]);

        sv *= g;
        const float kv_mem = simd_sum(dot(sv, kv));
        const float delta = (co[4096u + hv * 128u + dv_idx] - kv_mem) * beta;
        sv = fma(kv, float4(delta), sv);
        const float out = simd_sum(dot(sv, qv));
        if (lane == 0u) y_out[ulong(b) * 4096u + hv * 128u + dv_idx] = out;
    }
    st4[lane] = half4(sv);
}

struct MoePrefillMeta {
    uint T;
    uint num_unique;
    uint expert_stride;
    uint hidden_dim;
    uint moe_inter;
    uint top_k;
    uint group_size; // 64 or 128
    uint flags;      // bit0: has_shared_expert, bit1: has_shared_gate
    uint gw_off, gs_off, gb_off;
    uint uw_off, us_off, ub_off;
    uint dw_off, ds_off, db_off;
    uint c_gw_off, c_gs_off, c_gb_off;
    uint c_uw_off, c_us_off, c_ub_off;
    uint c_dw_off, c_ds_off, c_db_off;
    uint uniq_slots[512];
    uint uniq_fmt[512];
    uint pair_off[512];
    uint pair_cnt[512];
    uint pair_tok[2048];
    uint pair_uniq[2048];
    float pair_w[2048];
    uint tok_pair_idx[2048]; // [b * top_k + k] -> pair index p
};

// Expert-Grouped Gate+Up+SwiGLU for wide prefill (wave [u_begin, u_end))
// Grid = ((moe_inter+3)/4, u_end - u_begin, 1), TPB = 128
kernel void moe_experts_gu_pf(
    device const float          *x        [[buffer(0)]],
    device const uchar          *exp_pool [[buffer(1)]],
    device float                *pf_h     [[buffer(2)]],
    device const MoePrefillMeta *meta     [[buffer(3)]],
    device const float          *x_had    [[buffer(4)]],
    constant uint               &u_begin  [[buffer(5)]],
    constant uint               &u_end    [[buffer(6)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint u = u_begin + tgid.y;
    if (u >= u_end) return;
    const uint row = tgid.x * 4u + sg_id;
    const uint moe_inter = meta->moe_inter;
    if (row >= moe_inter) return;

    const uint hidden_dim = meta->hidden_dim;
    const uint gs_sz = meta->group_size;
    const uint ng_in = hidden_dim / gs_sz;
    const uint hid4 = hidden_dim >> 2;
    const uint w_stride = hidden_dim >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    const uint p0 = meta->pair_off[u];
    const uint cnt = meta->pair_cnt[u];
    const bool is_cold = (meta->uniq_fmt[u] != 0u);
    device const uchar *ebase = exp_pool + ulong(meta->uniq_slots[u]) * ulong(meta->expert_stride);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(is_cold ? x_had : x);

    for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
        const uint n_blk = min(4u, cnt - c0);
        const uint t0 = meta->pair_tok[p0 + c0];
        const uint t1 = (n_blk > 1u) ? meta->pair_tok[p0 + c0 + 1u] : t0;
        const uint t2 = (n_blk > 2u) ? meta->pair_tok[p0 + c0 + 2u] : t0;
        const uint t3 = (n_blk > 3u) ? meta->pair_tok[p0 + c0 + 3u] : t0;

        float4 acc_g = float4(0.0f);
        float4 acc_u = float4(0.0f);

        if (!is_cold) {
            device const uint2  *gw = reinterpret_cast<device const uint2 *>(ebase + meta->gw_off) + ulong(row) * w_stride;
            device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + meta->gs_off) + ulong(row) * ng_in;
            device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + meta->gb_off) + ulong(row) * ng_in;
            device const uint2  *uw = reinterpret_cast<device const uint2 *>(ebase + meta->uw_off) + ulong(row) * w_stride;
            device const ushort *us = reinterpret_cast<device const ushort *>(ebase + meta->us_off) + ulong(row) * ng_in;
            device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + meta->ub_off) + ulong(row) * ng_in;

            for (uint g = g_off; g < ng_in; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                const uint2 bg = gw[widx];
                const uint2 bu = uw[widx];
                const float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
                const float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);

                const float4 g0 = float4(float(bg.x & 0xFu), float((bg.x >> 4) & 0xFu), float((bg.x >> 8) & 0xFu), float((bg.x >> 12) & 0xFu));
                const float4 g1 = float4(float((bg.x >> 16) & 0xFu), float((bg.x >> 20) & 0xFu), float((bg.x >> 24) & 0xFu), float((bg.x >> 28) & 0xFu));
                const float4 g2 = float4(float(bg.y & 0xFu), float((bg.y >> 4) & 0xFu), float((bg.y >> 8) & 0xFu), float((bg.y >> 12) & 0xFu));
                const float4 g3 = float4(float((bg.y >> 16) & 0xFu), float((bg.y >> 20) & 0xFu), float((bg.y >> 24) & 0xFu), float((bg.y >> 28) & 0xFu));

                const float4 u0 = float4(float(bu.x & 0xFu), float((bu.x >> 4) & 0xFu), float((bu.x >> 8) & 0xFu), float((bu.x >> 12) & 0xFu));
                const float4 u1 = float4(float((bu.x >> 16) & 0xFu), float((bu.x >> 20) & 0xFu), float((bu.x >> 24) & 0xFu), float((bu.x >> 28) & 0xFu));
                const float4 u2 = float4(float(bu.y & 0xFu), float((bu.y >> 4) & 0xFu), float((bu.y >> 8) & 0xFu), float((bu.y >> 12) & 0xFu));
                const float4 u3 = float4(float((bu.y >> 16) & 0xFu), float((bu.y >> 20) & 0xFu), float((bu.y >> 24) & 0xFu), float((bu.y >> 28) & 0xFu));

                {
                    const uint o = t0 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.x = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.x));
                    acc_u.x = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.x));
                }
                if (n_blk > 1u) {
                    const uint o = t1 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.y = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.y));
                    acc_u.y = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.y));
                }
                if (n_blk > 2u) {
                    const uint o = t2 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.z = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.z));
                    acc_u.z = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.z));
                }
                if (n_blk > 3u) {
                    const uint o = t3 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.w = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.w));
                    acc_u.w = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.w));
                }
            }
        } else {
            device const uint   *gw = reinterpret_cast<device const uint *>(ebase + meta->c_gw_off) + ulong(row) * w_stride;
            device const ushort *gs = reinterpret_cast<device const ushort *>(ebase + meta->c_gs_off) + ulong(row) * ng_in;
            device const ushort *gb = reinterpret_cast<device const ushort *>(ebase + meta->c_gb_off) + ulong(row) * ng_in;
            device const uint   *uw = reinterpret_cast<device const uint *>(ebase + meta->c_uw_off) + ulong(row) * w_stride;
            device const ushort *us = reinterpret_cast<device const ushort *>(ebase + meta->c_us_off) + ulong(row) * ng_in;
            device const ushort *ub = reinterpret_cast<device const ushort *>(ebase + meta->c_ub_off) + ulong(row) * ng_in;

            for (uint g = g_off; g < ng_in; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                float4 g0, g1, g2, g3, u0, u1, u2, u3;
                unpack_q2_16(gw[widx], g0, g1, g2, g3);
                unpack_q2_16(uw[widx], u0, u1, u2, u3);
                const float gsc = bf16_to_f32(gs[g]), gbi = bf16_to_f32(gb[g]);
                const float usc = bf16_to_f32(us[g]), ubi = bf16_to_f32(ub[g]);

                {
                    const uint o = t0 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.x = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.x));
                    acc_u.x = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.x));
                }
                if (n_blk > 1u) {
                    const uint o = t1 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.y = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.y));
                    acc_u.y = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.y));
                }
                if (n_blk > 2u) {
                    const uint o = t2 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.z = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.z));
                    acc_u.z = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.z));
                }
                if (n_blk > 3u) {
                    const uint o = t3 * hid4 + k4;
                    float4 a0 = x4[o], a1 = x4[o + 1u], a2 = x4[o + 2u], a3 = x4[o + 3u];
                    float4 sv = a0 + a1 + a2 + a3; float s = (sv.x + sv.y) + (sv.z + sv.w);
                    acc_g.w = fma(dot(a0, g0) + dot(a1, g1) + dot(a2, g2) + dot(a3, g3), gsc, fma(s, gbi, acc_g.w));
                    acc_u.w = fma(dot(a0, u0) + dot(a1, u1) + dot(a2, u2) + dot(a3, u3), usc, fma(s, ubi, acc_u.w));
                }
            }
        }

        acc_g = simd_sum(acc_g);
        acc_u = simd_sum(acc_u);
        if (lane == 0u) {
            pf_h[ulong(p0 + c0) * moe_inter + row] = silu_f(acc_g.x) * acc_u.x;
            if (n_blk > 1u) pf_h[ulong(p0 + c0 + 1u) * moe_inter + row] = silu_f(acc_g.y) * acc_u.y;
            if (n_blk > 2u) pf_h[ulong(p0 + c0 + 2u) * moe_inter + row] = silu_f(acc_g.z) * acc_u.z;
            if (n_blk > 3u) pf_h[ulong(p0 + c0 + 3u) * moe_inter + row] = silu_f(acc_g.w) * acc_u.w;
        }
    }
}

// In-place H128 rotation on pf_h for cold pairs belonging to experts in [u_begin, u_end)
// Grid = (moe_inter/128, num_pairs, 1), TPB = 128
kernel void hadamard128_rotate_h_pf(
    device float                *pf_h    [[buffer(0)]],
    device const MoePrefillMeta *meta    [[buffer(1)]],
    constant uint               &u_begin [[buffer(2)]],
    constant uint               &u_end   [[buffer(3)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint p = tgid.y;
    const uint u = meta->pair_uniq[p];
    if (u < u_begin || u >= u_end) return;
    if (meta->uniq_fmt[u] == 0u) return;

    const ulong base = ulong(p) * meta->moe_inter + ulong(tgid.x) * 128u;
    float v = pf_h[base + tid];
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1) {
        float other = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + other) : (other - v);
    }
    threadgroup float sm[128];
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 32u];
        v = ((tid & 32u) == 0u) ? (v + other) : (other - v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float other = sm[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (v + other) : (other - v);
    }
    pf_h[base + tid] = v * 0.08838834764831845f;
}

// Expert-Grouped Down Projection: supports any hidden/moe_inter/gs!
// Fast single-shot register reuse when ng_inter <= g_step (e.g. Qwen4 moe_inter=512); 4-token-blocked loop for larger moe_inter!
kernel void moe_experts_down_pf_grouped(
    device const float          *pf_h     [[buffer(0)]],
    device const uchar          *exp_pool [[buffer(1)]],
    device float                *pf_y     [[buffer(2)]],
    device const MoePrefillMeta *meta     [[buffer(3)]],
    constant uint               &u_begin  [[buffer(4)]],
    constant uint               &u_end    [[buffer(5)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    const uint u = u_begin + tgid.y;
    if (u >= u_end) return;
    const uint r0 = (tgid.x * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    const uint hidden_dim = meta->hidden_dim;
    if (r0 >= hidden_dim) return;
    const bool a1 = (r1 < hidden_dim);

    const uint moe_inter = meta->moe_inter;
    const uint gs_sz = meta->group_size;
    const uint ng_inter = moe_inter / gs_sz;
    const uint h4_stride = moe_inter >> 2;
    const uint w2_stride = moe_inter >> 4;
    const uint q3_stride = (moe_inter * 3u) >> 4;
    const uint g_shift = (gs_sz == 64u) ? 2u : 3u;
    const uint g_step  = (gs_sz == 64u) ? 8u : 4u;
    const uint k_shift = (gs_sz == 64u) ? 4u : 5u;
    const uint u16_per_g = (gs_sz == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift;
    const uint sub = lane & ((1u << g_shift) - 1u);

    const uint p0 = meta->pair_off[u];
    const uint cnt = meta->pair_cnt[u];
    const bool is_cold = (meta->uniq_fmt[u] != 0u);
    device const uchar *ebase = exp_pool + ulong(meta->uniq_slots[u]) * ulong(meta->expert_stride);
    device const float4 *h4 = reinterpret_cast<device const float4 *>(pf_h);

    if (ng_inter <= g_step) {
        const bool g_ok = (g_off < ng_inter);
        const uint k4 = (g_off << k_shift) + (sub << 2);
        const uint widx = (g_off << g_shift) + sub;

        float4 f0_r0 = float4(0.0f), f1_r0 = float4(0.0f), f2_r0 = float4(0.0f), f3_r0 = float4(0.0f);
        float4 f0_r1 = float4(0.0f), f1_r1 = float4(0.0f), f2_r1 = float4(0.0f), f3_r1 = float4(0.0f);
        float dsc0 = 0.0f, dbi0 = 0.0f, dsc1 = 0.0f, dbi1 = 0.0f;

        if (g_ok) {
            if (!is_cold) {
                device const uint2  *dw = reinterpret_cast<device const uint2 *>(ebase + meta->dw_off);
                device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + meta->ds_off);
                device const ushort *db = reinterpret_cast<device const ushort *>(ebase + meta->db_off);
                uint2 bd0 = dw[ulong(r0) * w2_stride + widx];
                dsc0 = bf16_to_f32(ds[r0 * ng_inter + g_off]); dbi0 = bf16_to_f32(db[r0 * ng_inter + g_off]);
                f0_r0 = float4(float(bd0.x & 0xFu), float((bd0.x >> 4) & 0xFu), float((bd0.x >> 8) & 0xFu), float((bd0.x >> 12) & 0xFu));
                f1_r0 = float4(float((bd0.x >> 16) & 0xFu), float((bd0.x >> 20) & 0xFu), float((bd0.x >> 24) & 0xFu), float((bd0.x >> 28) & 0xFu));
                f2_r0 = float4(float(bd0.y & 0xFu), float((bd0.y >> 4) & 0xFu), float((bd0.y >> 8) & 0xFu), float((bd0.y >> 12) & 0xFu));
                f3_r0 = float4(float((bd0.y >> 16) & 0xFu), float((bd0.y >> 20) & 0xFu), float((bd0.y >> 24) & 0xFu), float((bd0.y >> 28) & 0xFu));
                if (a1) {
                    uint2 bd1 = dw[ulong(r1) * w2_stride + widx];
                    dsc1 = bf16_to_f32(ds[r1 * ng_inter + g_off]); dbi1 = bf16_to_f32(db[r1 * ng_inter + g_off]);
                    f0_r1 = float4(float(bd1.x & 0xFu), float((bd1.x >> 4) & 0xFu), float((bd1.x >> 8) & 0xFu), float((bd1.x >> 12) & 0xFu));
                    f1_r1 = float4(float((bd1.x >> 16) & 0xFu), float((bd1.x >> 20) & 0xFu), float((bd1.x >> 24) & 0xFu), float((bd1.x >> 28) & 0xFu));
                    f2_r1 = float4(float(bd1.y & 0xFu), float((bd1.y >> 4) & 0xFu), float((bd1.y >> 8) & 0xFu), float((bd1.y >> 12) & 0xFu));
                    f3_r1 = float4(float((bd1.y >> 16) & 0xFu), float((bd1.y >> 20) & 0xFu), float((bd1.y >> 24) & 0xFu), float((bd1.y >> 28) & 0xFu));
                }
            } else {
                device const ushort *dw = reinterpret_cast<device const ushort *>(ebase + meta->c_dw_off);
                device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + meta->c_ds_off);
                device const ushort *db = reinterpret_cast<device const ushort *>(ebase + meta->c_db_off);
                const uint uoff = g_off * u16_per_g + sub * 3u;
                const ulong off0 = ulong(r0) * q3_stride + uoff;
                unpack_cold_dn16(dw, off0, meta->uniq_fmt[u], f0_r0, f1_r0, f2_r0, f3_r0);
                dsc0 = bf16_to_f32(ds[r0 * ng_inter + g_off]); dbi0 = bf16_to_f32(db[r0 * ng_inter + g_off]);
                if (a1) {
                    const ulong off1 = ulong(r1) * q3_stride + uoff;
                    unpack_cold_dn16(dw, off1, meta->uniq_fmt[u], f0_r1, f1_r1, f2_r1, f3_r1);
                    dsc1 = bf16_to_f32(ds[r1 * ng_inter + g_off]); dbi1 = bf16_to_f32(db[r1 * ng_inter + g_off]);
                }
            }
        }

        for (uint ci = 0u; ci < cnt; ++ci) {
            const uint p = p0 + ci;
            float p0_v = 0.0f, p1_v = 0.0f;
            if (g_ok) {
                const ulong hb = ulong(p) * h4_stride + k4;
                const float4 a0 = h4[hb], a1v = h4[hb + 1u], a2 = h4[hb + 2u], a3 = h4[hb + 3u];
                const float4 sv = a0 + a1v + a2 + a3;
                const float sa = (sv.x + sv.y) + (sv.z + sv.w);
                p0_v = fma(dot(a0, f0_r0) + dot(a1v, f1_r0) + dot(a2, f2_r0) + dot(a3, f3_r0), dsc0, sa * dbi0);
                if (a1) p1_v = fma(dot(a0, f0_r1) + dot(a1v, f1_r1) + dot(a2, f2_r1) + dot(a3, f3_r1), dsc1, sa * dbi1);
            }
            float v0 = simd_sum(p0_v);
            float v1 = simd_sum(p1_v);
            if (lane == 0u) {
                pf_y[ulong(p) * hidden_dim + r0] = v0;
                if (a1) pf_y[ulong(p) * hidden_dim + r1] = v1;
            }
        }
    } else {
        // General path for moe_inter > 512 (e.g. 768, 1024, 1408, 1536, 2880): 4-token blocked weight reuse!
        for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
            const uint n_blk = min(4u, cnt - c0);
            float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
            for (uint g = g_off; g < ng_inter; g += g_step) {
                const uint k4 = (g << k_shift) + (sub << 2);
                const uint widx = (g << g_shift) + sub;
                float4 f0_r0, f1_r0, f2_r0, f3_r0;
                float4 f0_r1, f1_r1, f2_r1, f3_r1;
                float dsc0, dbi0, dsc1 = 0.0f, dbi1 = 0.0f;
                if (!is_cold) {
                    device const uint2  *dw = reinterpret_cast<device const uint2 *>(ebase + meta->dw_off);
                    device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + meta->ds_off);
                    device const ushort *db = reinterpret_cast<device const ushort *>(ebase + meta->db_off);
                    uint2 bd0 = dw[ulong(r0) * w2_stride + widx];
                    dsc0 = bf16_to_f32(ds[r0 * ng_inter + g]); dbi0 = bf16_to_f32(db[r0 * ng_inter + g]);
                    f0_r0 = float4(float(bd0.x & 0xFu), float((bd0.x >> 4) & 0xFu), float((bd0.x >> 8) & 0xFu), float((bd0.x >> 12) & 0xFu));
                    f1_r0 = float4(float((bd0.x >> 16) & 0xFu), float((bd0.x >> 20) & 0xFu), float((bd0.x >> 24) & 0xFu), float((bd0.x >> 28) & 0xFu));
                    f2_r0 = float4(float(bd0.y & 0xFu), float((bd0.y >> 4) & 0xFu), float((bd0.y >> 8) & 0xFu), float((bd0.y >> 12) & 0xFu));
                    f3_r0 = float4(float((bd0.y >> 16) & 0xFu), float((bd0.y >> 20) & 0xFu), float((bd0.y >> 24) & 0xFu), float((bd0.y >> 28) & 0xFu));
                    if (a1) {
                        uint2 bd1 = dw[ulong(r1) * w2_stride + widx];
                        dsc1 = bf16_to_f32(ds[r1 * ng_inter + g]); dbi1 = bf16_to_f32(db[r1 * ng_inter + g]);
                        f0_r1 = float4(float(bd1.x & 0xFu), float((bd1.x >> 4) & 0xFu), float((bd1.x >> 8) & 0xFu), float((bd1.x >> 12) & 0xFu));
                        f1_r1 = float4(float((bd1.x >> 16) & 0xFu), float((bd1.x >> 20) & 0xFu), float((bd1.x >> 24) & 0xFu), float((bd1.x >> 28) & 0xFu));
                        f2_r1 = float4(float(bd1.y & 0xFu), float((bd1.y >> 4) & 0xFu), float((bd1.y >> 8) & 0xFu), float((bd1.y >> 12) & 0xFu));
                        f3_r1 = float4(float((bd1.y >> 16) & 0xFu), float((bd1.y >> 20) & 0xFu), float((bd1.y >> 24) & 0xFu), float((bd1.y >> 28) & 0xFu));
                    }
                } else {
                    device const ushort *dw = reinterpret_cast<device const ushort *>(ebase + meta->c_dw_off);
                    device const ushort *ds = reinterpret_cast<device const ushort *>(ebase + meta->c_ds_off);
                    device const ushort *db = reinterpret_cast<device const ushort *>(ebase + meta->c_db_off);
                    const uint uoff = g * u16_per_g + sub * 3u;
                    const ulong off0 = ulong(r0) * q3_stride + uoff;
                    unpack_cold_dn16(dw, off0, meta->uniq_fmt[u], f0_r0, f1_r0, f2_r0, f3_r0);
                    dsc0 = bf16_to_f32(ds[r0 * ng_inter + g]); dbi0 = bf16_to_f32(db[r0 * ng_inter + g]);
                    if (a1) {
                        const ulong off1 = ulong(r1) * q3_stride + uoff;
                        unpack_cold_dn16(dw, off1, meta->uniq_fmt[u], f0_r1, f1_r1, f2_r1, f3_r1);
                        dsc1 = bf16_to_f32(ds[r1 * ng_inter + g]); dbi1 = bf16_to_f32(db[r1 * ng_inter + g]);
                    }
                }
                for (uint bi = 0u; bi < n_blk; ++bi) {
                    const ulong hb = ulong(p0 + c0 + bi) * h4_stride + k4;
                    const float4 a0 = h4[hb], a1v = h4[hb + 1u], a2 = h4[hb + 2u], a3 = h4[hb + 3u];
                    const float4 sv = a0 + a1v + a2 + a3;
                    const float sa = (sv.x + sv.y) + (sv.z + sv.w);
                    acc0[bi] += fma(dot(a0, f0_r0) + dot(a1v, f1_r0) + dot(a2, f2_r0) + dot(a3, f3_r0), dsc0, sa * dbi0);
                    if (a1) acc1[bi] += fma(dot(a0, f0_r1) + dot(a1v, f1_r1) + dot(a2, f2_r1) + dot(a3, f3_r1), dsc1, sa * dbi1);
                }
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                for (uint bi = 0u; bi < n_blk; ++bi) {
                    const uint p = p0 + c0 + bi;
                    pf_y[ulong(p) * hidden_dim + r0] = acc0[bi];
                    if (a1) pf_y[ulong(p) * hidden_dim + r1] = acc1[bi];
                }
            }
        }
    }
}

// Lock-free final reduction: branch[b, d] = [shared_y * (has_gate ? sig(gate) : 1)] + sum_{k=0..top_k-1} w * pf_y[p, d]
// Grid = (hidden_dim, T, 1) dispatchThreads, TPB = 256
kernel void moe_pf_reduce_branch(
    device const float          *pf_y        [[buffer(0)]],
    device const float          *shared_y    [[buffer(1)]],
    device const float          *shared_gate [[buffer(2)]],
    device float                *branch      [[buffer(3)]],
    device const MoePrefillMeta *meta        [[buffer(4)]],
    uint2 gid                                [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint b = gid.y;
    const uint hidden_dim = meta->hidden_dim;
    if (d >= hidden_dim || b >= meta->T) return;
    float acc = 0.0f;
    if ((meta->flags & 1u) != 0u) {
        float sg = ((meta->flags & 2u) != 0u) ? sigmoid_f(shared_gate[b]) : 1.0f;
        acc = shared_y[ulong(b) * hidden_dim + d] * sg;
    }
    const uint tk = meta->top_k;
    for (uint k = 0u; k < tk; ++k) {
        const uint p = meta->tok_pair_idx[b * tk + k];
        acc = fma(meta->pair_w[p], pf_y[ulong(p) * hidden_dim + d], acc);
    }
    branch[ulong(b) * hidden_dim + d] = acc;
}

// ============================================================================
// Sprint 3B-1: GPU-Side Zero-Sync Router + RAM-Hit Resolution (T = 1..4)
// Computes exact top-k routing on GPU, writes Phase-0 (ready RAM hits)
// MoeExpertParams / MoeExpertParamsTN + indirect dispatch grid directly,
// and records selected (exp, weight) so CPU Phase-1 matches 100% identically.
// Grid = (1, 1, 1), TPB = 32 (single simdgroup, ~3-4 us on Apple Silicon).
// ============================================================================

struct GpuRouteDesc {
    uint layer;
    uint T;
    uint num_experts;
    uint top_k;
    uint router_flags;    // bit0: norm_topk, bit1: use_sigmoid, bit2: top_k_first
    uint expert_stride;   // 4096
    uint hidden_dim;
    uint moe_inter;
    uint group_size;
    uint moe_flags;
    uint gu_tgs;
    uint total_slots_mod; // experts_total_slots
    uint gw_off, gs_off, gb_off;
    uint uw_off, us_off, ub_off;
    uint dw_off, ds_off, db_off;
    uint c_gw_off, c_gs_off, c_gb_off;
    uint c_uw_off, c_us_off, c_ub_off;
    uint c_dw_off, c_ds_off, c_db_off;
};

struct GpuRouteOut {
    int   exp[64];
    float w[64];
};

kernel void gpu_router_resolve(
    device const float       *rlog           [[buffer(0)]], // [T, num_experts]
    device const short       *key_to_slot    [[buffer(1)]], // [total_layers * num_experts] (-1 = miss/in-flight)
    device const uint        *slot_off_4k    [[buffer(2)]], // [total_pool_slots]
    device const uchar       *exp_fmt_tbl    [[buffer(3)]], // [experts_total_slots]
    device uchar             *route_params_0 [[buffer(4)]], // Phase 0 MoeExpertParams (T=1) or MoeExpertParamsTN (T>=2)
    device uint              *route_ind_0    [[buffer(5)]], // [3] MTLDispatchThreadgroupsIndirectArguments
    device GpuRouteOut       *route_out      [[buffer(6)]], // [1] exact (exp, w) for CPU Phase 1
    constant GpuRouteDesc    &d              [[buffer(7)]],
    uint lane                                [[thread_index_in_simdgroup]]
) {
    threadgroup float sc[512];
    threadgroup int   sel_exp[64];
    threadgroup float sel_w[64];

    const uint E = d.num_experts;
    const uint tk = d.top_k;
    const uint T = d.T;
    const bool norm_topk   = (d.router_flags & 1u) != 0u;
    const bool use_sigmoid = (d.router_flags & 2u) != 0u;
    const bool top_k_first = (d.router_flags & 4u) != 0u;

    for (uint b = 0u; b < T; ++b) {
        device const float *rb = rlog + ulong(b) * E;
        if (use_sigmoid) {
            for (uint e = lane; e < E; e += 32u) sc[e] = sigmoid_f(rb[e]);
        } else if (top_k_first) {
            for (uint e = lane; e < E; e += 32u) sc[e] = rb[e];
        } else {
            float lmax = -1e38f;
            for (uint e = lane; e < E; e += 32u) lmax = max(lmax, rb[e]);
            float rmax = simd_max(lmax);
            float lsum = 0.0f;
            for (uint e = lane; e < E; e += 32u) {
                float ex = exp(rb[e] - rmax);
                sc[e] = ex;
                lsum += ex;
            }
            float inv_s = 1.0f / simd_sum(lsum);
            for (uint e = lane; e < E; e += 32u) sc[e] *= inv_s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < tk; ++k) {
            float bv = -1e38f;
            uint bi = 0xFFFFFFFFu;
            for (uint e = lane; e < E; e += 32u) {
                float v = sc[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            for (uint s = 16u; s > 0u; s >>= 1) {
                float ov = simd_shuffle_xor(bv, s);
                uint oi = simd_shuffle_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                sel_exp[b * tk + k] = int(bi);
                sel_w[b * tk + k] = bv;
                sc[bi] = -1e38f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) {
            if (top_k_first) {
                float rmax = sel_w[b * tk];
                float tw = 0.0f;
                for (uint k = 0u; k < tk; ++k) {
                    float ex = exp(sel_w[b * tk + k] - rmax);
                    sel_w[b * tk + k] = ex;
                    tw += ex;
                }
                float inv = (tw > 0.0f) ? (1.0f / tw) : 0.0f;
                for (uint k = 0u; k < tk; ++k) sel_w[b * tk + k] *= inv;
            } else if (norm_topk) {
                float tw = 0.0f;
                for (uint k = 0u; k < tk; ++k) tw += sel_w[b * tk + k];
                if (tw > 0.0f) {
                    float inv = 1.0f / tw;
                    for (uint k = 0u; k < tk; ++k) sel_w[b * tk + k] *= inv;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane != 0u) return;

    const uint n_req = T * tk;
    for (uint i = 0u; i < n_req; ++i) {
        route_out->exp[i] = sel_exp[i];
        route_out->w[i] = sel_w[i];
    }

    const uint layer_base = d.layer * E;
    if (T == 1u) {
        device MoeExpertParams *mp = reinterpret_cast<device MoeExpertParams *>(route_params_0);
        uint n_hits = 0u;
        for (uint k = 0u; k < tk; ++k) {
            int e = sel_exp[k];
            short s = key_to_slot[layer_base + uint(e)];
            if (s >= 0) {
                mp->slots[n_hits] = slot_off_4k[uint(s)];
                mp->weights[n_hits] = sel_w[k];
                uint fs = (layer_base + uint(e)) % d.total_slots_mod;
                mp->fmt[n_hits] = uint(exp_fmt_tbl[fs]);
                n_hits++;
            }
        }
        mp->expert_stride = d.expert_stride;
        mp->gw_off = d.gw_off; mp->gs_off = d.gs_off; mp->gb_off = d.gb_off;
        mp->uw_off = d.uw_off; mp->us_off = d.us_off; mp->ub_off = d.ub_off;
        mp->dw_off = d.dw_off; mp->ds_off = d.ds_off; mp->db_off = d.db_off;
        mp->c_gw_off = d.c_gw_off; mp->c_gs_off = d.c_gs_off; mp->c_gb_off = d.c_gb_off;
        mp->c_uw_off = d.c_uw_off; mp->c_us_off = d.c_us_off; mp->c_ub_off = d.c_ub_off;
        mp->c_dw_off = d.c_dw_off; mp->c_ds_off = d.c_ds_off; mp->c_db_off = d.c_db_off;
        mp->hidden_dim = d.hidden_dim;
        mp->moe_inter = d.moe_inter;
        mp->top_k = d.top_k;
        mp->group_size = d.group_size;
        mp->flags = d.moe_flags;
        mp->k_begin = 0u;
        mp->k_end = n_hits;
        mp->accum_mode = 0u;
        route_ind_0[0] = d.gu_tgs;
        route_ind_0[1] = n_hits;
        route_ind_0[2] = 1u;
    } else {
        device MoeExpertParamsTN *mp = reinterpret_cast<device MoeExpertParamsTN *>(route_params_0);
        int uniq_e[64];
        uint uniq_mask[64];
        float uniq_w[256];
        uint n_hits = 0u;
        for (uint b = 0u; b < T; ++b) {
            for (uint k = 0u; k < tk; ++k) {
                uint idx = b * tk + k;
                int e = sel_exp[idx];
                short s = key_to_slot[layer_base + uint(e)];
                if (s < 0) continue;
                int found = -1;
                for (uint u = 0u; u < n_hits; ++u) {
                    if (uniq_e[u] == e) { found = int(u); break; }
                }
                if (found < 0) {
                    found = int(n_hits++);
                    uniq_e[found] = e;
                    uniq_mask[found] = 0u;
                    for (uint bb = 0u; bb < 4u; ++bb) uniq_w[uint(found) * 4u + bb] = 0.0f;
                    mp->uniq_slots[found] = slot_off_4k[uint(s)];
                    uint fs = (layer_base + uint(e)) % d.total_slots_mod;
                    mp->uniq_fmt[found] = uint(exp_fmt_tbl[fs]);
                }
                uniq_mask[found] |= (1u << b);
                uniq_w[uint(found) * 4u + b] = sel_w[idx];
            }
        }
        mp->T = T;
        mp->num_unique = n_hits;
        for (uint u = 0u; u < n_hits; ++u) {
            mp->uniq_tok_mask[u] = uniq_mask[u];
            for (uint bb = 0u; bb < 4u; ++bb) mp->uniq_tok_w[u * 4u + bb] = uniq_w[u * 4u + bb];
        }
        mp->expert_stride = d.expert_stride;
        mp->gw_off = d.gw_off; mp->gs_off = d.gs_off; mp->gb_off = d.gb_off;
        mp->uw_off = d.uw_off; mp->us_off = d.us_off; mp->ub_off = d.ub_off;
        mp->dw_off = d.dw_off; mp->ds_off = d.ds_off; mp->db_off = d.db_off;
        mp->c_gw_off = d.c_gw_off; mp->c_gs_off = d.c_gs_off; mp->c_gb_off = d.c_gb_off;
        mp->c_uw_off = d.c_uw_off; mp->c_us_off = d.c_us_off; mp->c_ub_off = d.c_ub_off;
        mp->c_dw_off = d.c_dw_off; mp->c_ds_off = d.c_ds_off; mp->c_db_off = d.c_db_off;
        mp->u_begin = 0u;
        mp->u_end = n_hits;
        mp->accum_mode = 0u;
        mp->hidden_dim = d.hidden_dim;
        mp->moe_inter = d.moe_inter;
        mp->group_size = d.group_size;
        mp->flags = d.moe_flags;
        route_ind_0[0] = d.gu_tgs;
        route_ind_0[1] = n_hits;
        route_ind_0[2] = 1u;
    }
}

// ============================================================================
// D29: DFlash2 block drafter (SGLang DFlash2DraftModel). All shapes come from the packed sidecar manifest.
// ============================================================================

struct DfParams {
    uint hidden;      // draft hidden size
    uint rows;        // rows in this dispatch (T)
    uint n_taps;      // tap features per row
    uint slot;        // tap index (df_tap_copy)
    uint src_stride;  // floats between source rows
    uint heads;       // heads in the tensor (headnorm/rope)
    uint head_dim;
    uint ring;        // ring rows of the draft KV (0 = write in place)
    uint pos0;        // absolute position of row 0
    uint flags;       // bit0 rms-norm per head, bit1 rope, bit2 add residual (rmsnorm), bit3 scale
    float eps;
    float theta;
    float scale;
    uint groups;      // conv groups
    uint group_size;
    uint taps;        // conv taps
    uint side;        // conv side (0 = into sublayer, 1 = out of sublayer)
    uint block;       // draft block size
    uint q_heads;     // attention: query heads
    uint kv_heads;
    uint window;      // sliding window (0 = full)
    uint vocab;       // top-k: values per row
    uint k;           // top-k
    uint chunk;       // top-k: values per threadgroup chunk
};

// Copy target pre-attention vectors [T, hidden] into the tap buffer [T, n_taps, hidden] at column `slot`.
kernel void df_tap_copy(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                        constant DfParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.hidden || gid.y >= p.rows) return;
    dst[(ulong(gid.y) * p.n_taps + p.slot) * p.hidden + gid.x] = src[ulong(gid.y) * p.src_stride + gid.x];
}

// y = rmsnorm(x) * w, or with bit2: r += a, y = rmsnorm(r) * w. One threadgroup (256) per row.
kernel void df_rmsnorm(device float *r [[buffer(0)]], device const float *a [[buffer(1)]],
                       device const float *w [[buffer(2)]], device float *y [[buffer(3)]],
                       constant DfParams &p [[buffer(4)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    device float *x = r + ulong(row) * p.hidden;
    device const float *ad = a + ulong(row) * p.hidden;
    const bool add = (p.flags & 4u) != 0u;
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        float v = x[i];
        if (add) { v += ad[i]; x[i] = v; }
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < 8u; ++i) tot += part[i];
    const float inv = rsqrt(tot / float(p.hidden) + p.eps);
    device float *yo = y + ulong(row) * p.hidden;
    for (uint i = tid; i < p.hidden; i += 256u) yo[i] = x[i] * inv * w[i];
}

// Per (row, head): optional per-head rms-norm (weight w[head_dim]), optional neox RoPE at pos0 + row,
// optional scale; written in place or into a ring cache [ring, heads, head_dim] at slot (pos0 + row) % ring.
kernel void df_head_norm_rope(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                              device float *out [[buffer(2)]], constant DfParams &p [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.x, t = gid.y;
    if (h >= p.heads || t >= p.rows) return;
    const uint hd = p.head_dim, half_d = hd / 2u;
    device const float *xi = x + (ulong(t) * p.heads + h) * hd;
    const uint pos = p.pos0 + t;
    const ulong orow = (p.ring > 0u) ? ulong(pos % p.ring) : ulong(t);
    device float *xo = out + (orow * p.heads + h) * hd;
    float inv = 1.0f;
    if (p.flags & 1u) {
        float ss = 0.0f;
        for (uint i = 0; i < hd; ++i) ss += xi[i] * xi[i];
        inv = rsqrt(ss / float(hd) + p.eps);
    }
    const float sc = (p.flags & 8u) ? p.scale : 1.0f;
    if (p.flags & 2u) {
        for (uint i = 0; i < half_d; ++i) {
            float x1 = xi[i] * inv, x2 = xi[i + half_d] * inv;
            if (p.flags & 1u) { x1 *= w[i]; x2 *= w[i + half_d]; }
            const float inv_freq = precise::pow(p.theta, -float(2u * i) / float(hd));
            const float ang = float(pos) * inv_freq;
            const float c = precise::cos(ang), s = precise::sin(ang);
            xo[i] = (x1 * c - x2 * s) * sc;
            xo[i + half_d] = (x2 * c + x1 * s) * sc;
        }
    } else {
        for (uint i = 0; i < hd; ++i) {
            float v = xi[i] * inv;
            if (p.flags & 1u) v *= w[i];
            xo[i] = v * sc;
        }
    }
}

// Grouped dynamic depthwise convolution inside one draft block:
// out[t,c] = sum_tap (base[side,tap,c] + coef[t, side, tap, c / group_size]) * x[t - tap, c], x[t - tap] = 0
// when (t mod block) < tap. coef rows are [2, taps, groups] (the kernel projection output).
kernel void df_conv(device const float *x [[buffer(0)]], device const float *coef [[buffer(1)]],
                    device const float *base [[buffer(2)]], device float *out [[buffer(3)]],
                    constant DfParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= p.hidden || t >= p.rows) return;
    const uint g = c / p.group_size;
    device const float *cf = coef + ulong(t) * 2u * p.taps * p.groups + p.side * p.taps * p.groups;
    device const float *bs = base + ulong(p.side) * p.taps * p.hidden;
    const uint tb = t % p.block;
    float acc = 0.0f;
    for (uint tap = 0; tap < p.taps; ++tap) {
        if (tb < tap) break;
        acc += (bs[tap * p.hidden + c] + cf[tap * p.groups + g]) * x[ulong(t - tap) * p.hidden + c];
    }
    out[ulong(t) * p.hidden + c] = acc;
}

kernel void df_swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                      device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    out[i] = silu_f(gate[i]) * up[i];
}

// Block attention: one threadgroup (256) per (query head, row). Keys/values in ring caches
// [ring, kv_heads, head_dim]; row t sits at absolute position pos0 + t and sees positions <= its own (causal)
// within the sliding window. Online softmax over chunks of 1024 keys.
kernel void df_attn(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                    device const float *vc [[buffer(2)]], device float *o [[buffer(3)]],
                    constant DfParams &p [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[1024];
    threadgroup float red[8];
    threadgroup float qs[256];
    const uint h = tg.x, t = tg.y;
    const uint hd = p.head_dim;
    const uint kvh = h / (p.q_heads / p.kv_heads);
    const uint qpos = p.pos0 + t;
    const uint kstart = (p.window > 0u && qpos + 1u > p.window) ? (qpos + 1u - p.window) : 0u;
    const uint nkeys = qpos + 1u - kstart;
    device const float *qi = q + (ulong(t) * p.q_heads + h) * hd;
    for (uint i = tid; i < hd; i += 256u) qs[i] = qi[i] * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (uint c0 = 0; c0 < nkeys; c0 += 1024u) {
        const uint cn = min(1024u, nkeys - c0);
        float lmax = -INFINITY;
        for (uint j = tid; j < cn; j += 256u) {
            const uint kp = kstart + c0 + j;
            device const float *kr = kc + (ulong(kp % p.ring) * p.kv_heads + kvh) * hd;
            float s = 0.0f;
            for (uint d = 0; d < hd; ++d) s += qs[d] * kr[d];
            sc[j] = s;
            lmax = max(lmax, s);
        }
        lmax = simd_max(lmax);
        if (lane == 0) red[sg] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float cmax = red[0];
        for (uint i = 1; i < 8u; ++i) cmax = max(cmax, red[i]);
        const float mn = max(m, cmax);
        const float corr = exp(m - mn);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lsum = 0.0f;
        for (uint j = tid; j < cn; j += 256u) { const float e = exp(sc[j] - mn); sc[j] = e; lsum += e; }
        lsum = simd_sum(lsum);
        if (lane == 0) red[sg] = lsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float csum = 0.0f;
        for (uint i = 0; i < 8u; ++i) csum += red[i];
        l = l * corr + csum;
        if (tid < hd) {
            float a = 0.0f;
            for (uint j = 0; j < cn; ++j) {
                const uint kp = kstart + c0 + j;
                a += sc[j] * vc[(ulong(kp % p.ring) * p.kv_heads + kvh) * hd + tid];
            }
            acc = acc * corr + a;
        }
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < hd) o[(ulong(t) * p.q_heads + h) * hd + tid] = acc / l;
}

// Top-k (k <= 32) by k rounds of arg-max. Pass 1 (ids == nullptr input): rows of `vocab` logits, one
// threadgroup per (chunk, row). Pass 2: candidate (value, id) lists. Output per (row, chunk): k values + ids,
// descending.
kernel void df_topk(device const float *vals [[buffer(0)]], device const int *ids_in [[buffer(1)]],
                    device float *out_v [[buffer(2)]], device int *out_i [[buffer(3)]],
                    constant DfParams &p [[buffer(4)]], constant uint &has_ids [[buffer(5)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float v[4096];
    threadgroup float rv[8];
    threadgroup uint ri[8];
    const uint chunk = tg.x, row = tg.y;
    const uint beg = chunk * p.chunk;
    const uint n = min(p.chunk, p.vocab - min(beg, p.vocab));
    device const float *src = vals + ulong(row) * p.vocab + beg;
    for (uint j = tid; j < n; j += 256u) v[j] = src[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong ob = (ulong(row) * ntg.x + chunk) * p.k;
    for (uint r = 0; r < p.k; ++r) {
        float bv = -INFINITY; uint bi = 0xFFFFFFFFu;
        for (uint j = tid; j < n; j += 256u) {
            if (v[j] > bv || (v[j] == bv && j < bi)) { bv = v[j]; bi = j; }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { rv[sg] = bv; ri[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float fv = rv[0]; uint fi = ri[0];
            for (uint i = 1; i < 8u; ++i) if (rv[i] > fv || (rv[i] == fv && ri[i] < fi)) { fv = rv[i]; fi = ri[i]; }
            out_v[ob + r] = fv;
            out_i[ob + r] = (fi == 0xFFFFFFFFu) ? -1 : (has_ids ? ids_in[ulong(row) * p.vocab + beg + fi] : int(beg + fi));
            if (fi != 0xFFFFFFFFu) v[fi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// D30: batch-invariant matvec for multi-slot decode ("rows" kernels).
// One weight read serves up to 8 token rows. Every row runs the same unconditional scalar code (no per-row
// select on loads, no vector-lane packing of rows), so a row's result is bitwise the same whether it is decoded
// alone or next to 15 other slots, and whatever its position in the batch. Rows past batch_t read valid scratch
// rows and are discarded. Measured on M3 Ultra: the 4-row tn kernels pack rows into float4 lanes and lanes .z/.w
// round differently from .x/.y, which breaks that invariance.
// Grid = (out_dim + 7) / 8 threadgroups of 128 threads (4 simdgroups x 2 output rows), like the tn kernels.
// ============================================================================

constant constexpr uint kRowsMax = 8u;
constant uint kRowsPassFC [[function_constant(0)]];    // rows computed per weight read: 1, 2, 4 or 8
constant uint kRowsPass = is_function_constant_defined(kRowsPassFC) ? kRowsPassFC : kRowsMax;

inline void rows_qacc(float4 f0, float4 f1, float4 f2, float4 f3, float sc, float bi,
                      float4 a0, float4 a1, float4 a2, float4 a3, thread float &acc) {
    const float4 sv = a0 + a1 + a2 + a3;
    const float s = (sv.x + sv.y) + (sv.z + sv.w);
    const float d = dot(f0, a0) + dot(f1, a1) + dot(f2, a2) + dot(f3, a3);
    acc = fma(d, sc, fma(s, bi, acc));
}

inline void rows_store(thread float *acc0, thread float *acc1, device float *y, uint out_dim,
                       uint r0, bool a1, uint R, uint lane) {
    for (uint r = 0u; r < kRowsPass; ++r) {
        const float v0 = simd_sum(acc0[r]);
        const float v1 = simd_sum(acc1[r]);
        if (lane == 0u && r < R) {
            y[ulong(r) * out_dim + r0] = v0;
            if (a1) y[ulong(r) * out_dim + r0 + 1u] = v1;
        }
    }
}

kernel void qmv_q4_rows(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r0 + 1u < p.out_dim);
    const uint r1 = a1 ? r0 + 1u : r0;
    const uint gs = p.group_size, ng = p.in_dim / gs, in4 = p.in_dim >> 2, w2_stride = p.in_dim >> 4;
    device const uint2  *w0 = reinterpret_cast<device const uint2 *>(w) + ulong(r0) * w2_stride;
    device const uint2  *w1 = reinterpret_cast<device const uint2 *>(w) + ulong(r1) * w2_stride;
    device const ushort *s0 = scales + ulong(r0) * ng, *b0 = biases + ulong(r0) * ng;
    device const ushort *s1 = scales + ulong(r1) * ng, *b1 = biases + ulong(r1) * ng;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    const uint g_shift = (gs == 64u) ? 2u : 3u, g_step = (gs == 64u) ? 8u : 4u, k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift, sub = lane & ((1u << g_shift) - 1u);
    float acc0[kRowsMax], acc1[kRowsMax];
    for (uint r = 0u; r < kRowsPass; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;
        const uint2 wa = w0[widx], wb = w1[widx];
        const float4 f0 = float4(float(wa.x & 0xFu), float((wa.x >> 4) & 0xFu), float((wa.x >> 8) & 0xFu), float((wa.x >> 12) & 0xFu));
        const float4 f1 = float4(float((wa.x >> 16) & 0xFu), float((wa.x >> 20) & 0xFu), float((wa.x >> 24) & 0xFu), float((wa.x >> 28) & 0xFu));
        const float4 f2 = float4(float(wa.y & 0xFu), float((wa.y >> 4) & 0xFu), float((wa.y >> 8) & 0xFu), float((wa.y >> 12) & 0xFu));
        const float4 f3 = float4(float((wa.y >> 16) & 0xFu), float((wa.y >> 20) & 0xFu), float((wa.y >> 24) & 0xFu), float((wa.y >> 28) & 0xFu));
        const float4 e0 = float4(float(wb.x & 0xFu), float((wb.x >> 4) & 0xFu), float((wb.x >> 8) & 0xFu), float((wb.x >> 12) & 0xFu));
        const float4 e1 = float4(float((wb.x >> 16) & 0xFu), float((wb.x >> 20) & 0xFu), float((wb.x >> 24) & 0xFu), float((wb.x >> 28) & 0xFu));
        const float4 e2 = float4(float(wb.y & 0xFu), float((wb.y >> 4) & 0xFu), float((wb.y >> 8) & 0xFu), float((wb.y >> 12) & 0xFu));
        const float4 e3 = float4(float((wb.y >> 16) & 0xFu), float((wb.y >> 20) & 0xFu), float((wb.y >> 24) & 0xFu), float((wb.y >> 28) & 0xFu));
        const float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        const float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        for (uint r = 0u; r < kRowsPass; ++r) {
            device const float4 *xr = x4 + r * in4 + k4;
            const float4 a0 = xr[0], a1v = xr[1], a2 = xr[2], a3 = xr[3];
            rows_qacc(f0, f1, f2, f3, sc0, bi0, a0, a1v, a2, a3, acc0[r]);
            rows_qacc(e0, e1, e2, e3, sc1, bi1, a0, a1v, a2, a3, acc1[r]);
        }
    }
    rows_store(acc0, acc1, y, p.out_dim, r0, a1, p.batch_t, lane);
}

kernel void qmv_q8_rows(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r0 + 1u < p.out_dim);
    const uint r1 = a1 ? r0 + 1u : r0;
    const uint gs = p.group_size, ng = p.in_dim / gs, in4 = p.in_dim >> 2, w4_stride = p.in_dim >> 4;
    device const uint4  *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * w4_stride;
    device const uint4  *w1 = reinterpret_cast<device const uint4 *>(w) + ulong(r1) * w4_stride;
    device const ushort *s0 = scales + ulong(r0) * ng, *b0 = biases + ulong(r0) * ng;
    device const ushort *s1 = scales + ulong(r1) * ng, *b1 = biases + ulong(r1) * ng;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    const uint g_shift = (gs == 64u) ? 2u : 3u, g_step = (gs == 64u) ? 8u : 4u, k_shift = (gs == 64u) ? 4u : 5u;
    const uint g_off = lane >> g_shift, sub = lane & ((1u << g_shift) - 1u);
    float acc0[kRowsMax], acc1[kRowsMax];
    for (uint r = 0u; r < kRowsPass; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint widx = (g << g_shift) + sub;
        const uint4 wa = w0[widx], wb = w1[widx];
        const float4 f0 = float4(as_type<uchar4>(wa.x)), f1 = float4(as_type<uchar4>(wa.y));
        const float4 f2 = float4(as_type<uchar4>(wa.z)), f3 = float4(as_type<uchar4>(wa.w));
        const float4 e0 = float4(as_type<uchar4>(wb.x)), e1 = float4(as_type<uchar4>(wb.y));
        const float4 e2 = float4(as_type<uchar4>(wb.z)), e3 = float4(as_type<uchar4>(wb.w));
        const float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        const float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        for (uint r = 0u; r < kRowsPass; ++r) {
            device const float4 *xr = x4 + r * in4 + k4;
            const float4 a0 = xr[0], a1v = xr[1], a2 = xr[2], a3 = xr[3];
            rows_qacc(f0, f1, f2, f3, sc0, bi0, a0, a1v, a2, a3, acc0[r]);
            rows_qacc(e0, e1, e2, e3, sc1, bi1, a0, a1v, a2, a3, acc1[r]);
        }
    }
    rows_store(acc0, acc1, y, p.out_dim, r0, a1, p.batch_t, lane);
}

inline void unpack_q6_16f(uint u0, uint u1, uint u2, thread float4 &f0, thread float4 &f1, thread float4 &f2, thread float4 &f3) {
    f0 = float4(float(u0 & 0x3Fu), float((u0 >> 6) & 0x3Fu), float((u0 >> 12) & 0x3Fu), float((u0 >> 18) & 0x3Fu));
    f1 = float4(float((u0 >> 24) & 0x3Fu), float(((u0 >> 30) | (u1 << 2)) & 0x3Fu), float((u1 >> 4) & 0x3Fu), float((u1 >> 10) & 0x3Fu));
    f2 = float4(float((u1 >> 16) & 0x3Fu), float((u1 >> 22) & 0x3Fu), float(((u1 >> 28) | (u2 << 4)) & 0x3Fu), float((u2 >> 2) & 0x3Fu));
    f3 = float4(float((u2 >> 8) & 0x3Fu), float((u2 >> 14) & 0x3Fu), float((u2 >> 20) & 0x3Fu), float((u2 >> 26) & 0x3Fu));
}

kernel void qmv_q6_rows(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w      [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant QMVParams  &p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    if (r0 >= p.out_dim) return;
    const bool a1 = (r0 + 1u < p.out_dim);
    const uint r1 = a1 ? r0 + 1u : r0;
    const uint gs = p.group_size, ng = p.in_dim / gs, in4 = p.in_dim >> 2, u32_row = (p.in_dim * 3u) >> 4;
    device const uint   *w0 = reinterpret_cast<device const uint *>(w) + ulong(r0) * u32_row;
    device const uint   *w1 = reinterpret_cast<device const uint *>(w) + ulong(r1) * u32_row;
    device const ushort *s0 = scales + ulong(r0) * ng, *b0 = biases + ulong(r0) * ng;
    device const ushort *s1 = scales + ulong(r1) * ng, *b1 = biases + ulong(r1) * ng;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    const uint g_shift = (gs == 64u) ? 2u : 3u, g_step = (gs == 64u) ? 8u : 4u, k_shift = (gs == 64u) ? 4u : 5u;
    const uint u32_per_g = (gs == 64u) ? 12u : 24u;
    const uint g_off = lane >> g_shift, sub = lane & ((1u << g_shift) - 1u);
    float acc0[kRowsMax], acc1[kRowsMax];
    for (uint r = 0u; r < kRowsPass; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint g = g_off; g < ng; g += g_step) {
        const uint k4 = (g << k_shift) + (sub << 2);
        const uint uoff = g * u32_per_g + sub * 3u;
        float4 f0, f1, f2, f3, e0, e1, e2, e3;
        unpack_q6_16f(w0[uoff], w0[uoff + 1u], w0[uoff + 2u], f0, f1, f2, f3);
        unpack_q6_16f(w1[uoff], w1[uoff + 1u], w1[uoff + 2u], e0, e1, e2, e3);
        const float sc0 = bf16_to_f32(s0[g]), bi0 = bf16_to_f32(b0[g]);
        const float sc1 = bf16_to_f32(s1[g]), bi1 = bf16_to_f32(b1[g]);
        for (uint r = 0u; r < kRowsPass; ++r) {
            device const float4 *xr = x4 + r * in4 + k4;
            const float4 a0 = xr[0], a1v = xr[1], a2 = xr[2], a3 = xr[3];
            rows_qacc(f0, f1, f2, f3, sc0, bi0, a0, a1v, a2, a3, acc0[r]);
            rows_qacc(e0, e1, e2, e3, sc1, bi1, a0, a1v, a2, a3, acc1[r]);
        }
    }
    rows_store(acc0, acc1, y, p.out_dim, r0, a1, p.batch_t, lane);
}

kernel void mv_bf16_rows(
    device const float  *x       [[buffer(0)]],
    device const ushort *w       [[buffer(1)]],
    device float        *y       [[buffer(2)]],
    constant uint       &out_dim [[buffer(3)]],
    constant uint       &in_dim  [[buffer(4)]],
    constant uint       &T       [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    if (r0 >= out_dim) return;
    const bool a1 = (r0 + 1u < out_dim);
    const uint r1 = a1 ? r0 + 1u : r0;
    const uint in8 = in_dim >> 3, in4 = in_dim >> 2;
    device const uint4 *w0 = reinterpret_cast<device const uint4 *>(w) + ulong(r0) * in8;
    device const uint4 *w1 = reinterpret_cast<device const uint4 *>(w) + ulong(r1) * in8;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float acc0[kRowsMax], acc1[kRowsMax];
    for (uint r = 0u; r < kRowsPass; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint i = lane; i < in8; i += 32u) {
        const uint k = i * 2u;
        const uint4 wa = w0[i], wb = w1[i];
        const float4 fa = float4(bf16_to_f32(wa.x & 0xFFFFu), bf16_to_f32(wa.x >> 16), bf16_to_f32(wa.y & 0xFFFFu), bf16_to_f32(wa.y >> 16));
        const float4 fb = float4(bf16_to_f32(wa.z & 0xFFFFu), bf16_to_f32(wa.z >> 16), bf16_to_f32(wa.w & 0xFFFFu), bf16_to_f32(wa.w >> 16));
        const float4 ea = float4(bf16_to_f32(wb.x & 0xFFFFu), bf16_to_f32(wb.x >> 16), bf16_to_f32(wb.y & 0xFFFFu), bf16_to_f32(wb.y >> 16));
        const float4 eb = float4(bf16_to_f32(wb.z & 0xFFFFu), bf16_to_f32(wb.z >> 16), bf16_to_f32(wb.w & 0xFFFFu), bf16_to_f32(wb.w >> 16));
        for (uint r = 0u; r < kRowsPass; ++r) {
            const float4 xa = x4[r * in4 + k], xb = x4[r * in4 + k + 1u];
            acc0[r] += dot(xa, fa) + dot(xb, fb);
            acc1[r] += dot(xa, ea) + dot(xb, eb);
        }
    }
    rows_store(acc0, acc1, y, out_dim, r0, a1, T, lane);
}

// ============================================================================
// D30: GPU routing for B decode rows of different slots (B <= 16), all experts resident in RAM.
// Same top-k / weight math as gpu_router_resolve, then one expert-grouped MoePrefillMeta for the whole batch
// (an expert picked by several rows appears once) and the indirect grids of the gate-up and down waves.
// Also writes (exp, w) per (row, k) so a CPU-routed step can use bitwise the same routing.
// Grid = 1 threadgroup of 32 threads.
// ============================================================================
kernel void gpu_rows_route(
    device const float       *rlog        [[buffer(0)]], // [B, num_experts]
    device const short       *key_to_slot [[buffer(1)]],
    device const uint        *slot_off_4k [[buffer(2)]],
    device const uchar       *exp_fmt_tbl [[buffer(3)]],
    device MoePrefillMeta    *meta        [[buffer(4)]],
    device uint              *ind         [[buffer(5)]], // [6]: gate-up grid, down grid
    device int               *route_exp   [[buffer(6)]], // [B * top_k]
    device float             *route_w     [[buffer(7)]], // [B * top_k]
    constant GpuRouteDesc    &d           [[buffer(8)]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    threadgroup float sc[512];
    threadgroup int   sel_exp[256];
    threadgroup float sel_w[256];
    threadgroup int   e2u[512];

    const uint E = d.num_experts, tk = d.top_k, B = d.T;
    const bool norm_topk   = (d.router_flags & 1u) != 0u;
    const bool use_sigmoid = (d.router_flags & 2u) != 0u;
    const bool top_k_first = (d.router_flags & 4u) != 0u;

    for (uint b = 0u; b < B; ++b) {
        device const float *rb = rlog + ulong(b) * E;
        if (use_sigmoid) {
            for (uint e = lane; e < E; e += 32u) sc[e] = sigmoid_f(rb[e]);
        } else if (top_k_first) {
            for (uint e = lane; e < E; e += 32u) sc[e] = rb[e];
        } else {
            float lmax = -1e38f;
            for (uint e = lane; e < E; e += 32u) lmax = max(lmax, rb[e]);
            float rmax = simd_max(lmax);
            float lsum = 0.0f;
            for (uint e = lane; e < E; e += 32u) { float ex = exp(rb[e] - rmax); sc[e] = ex; lsum += ex; }
            float inv_s = 1.0f / simd_sum(lsum);
            for (uint e = lane; e < E; e += 32u) sc[e] *= inv_s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < tk; ++k) {
            float bv = -1e38f;
            uint bi = 0xFFFFFFFFu;
            for (uint e = lane; e < E; e += 32u) {
                float v = sc[e];
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            for (uint s = 16u; s > 0u; s >>= 1) {
                float ov = simd_shuffle_xor(bv, s);
                uint oi = simd_shuffle_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sel_exp[b * tk + k] = int(bi); sel_w[b * tk + k] = bv; sc[bi] = -1e38f; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            if (top_k_first) {
                float rmax = sel_w[b * tk], tw = 0.0f;
                for (uint k = 0u; k < tk; ++k) { float ex = exp(sel_w[b * tk + k] - rmax); sel_w[b * tk + k] = ex; tw += ex; }
                float inv = (tw > 0.0f) ? (1.0f / tw) : 0.0f;
                for (uint k = 0u; k < tk; ++k) sel_w[b * tk + k] *= inv;
            } else if (norm_topk) {
                float tw = 0.0f;
                for (uint k = 0u; k < tk; ++k) tw += sel_w[b * tk + k];
                if (tw > 0.0f) { float inv = 1.0f / tw; for (uint k = 0u; k < tk; ++k) sel_w[b * tk + k] *= inv; }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint e = lane; e < E; e += 32u) e2u[e] = -1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u) return;

    const uint n_req = B * tk;
    const uint layer_base = d.layer * E;
    uint nu = 0u;
    for (uint i = 0u; i < n_req; ++i) {
        route_exp[i] = sel_exp[i];
        route_w[i] = sel_w[i];
        const int e = sel_exp[i];
        if (e2u[e] < 0) {
            e2u[e] = int(nu);
            const uint key = layer_base + uint(e);
            meta->uniq_slots[nu] = slot_off_4k[uint(max(short(0), key_to_slot[key]))];
            meta->uniq_fmt[nu] = uint(exp_fmt_tbl[key % d.total_slots_mod]);
            meta->pair_cnt[nu] = 0u;
            nu++;
        }
        meta->pair_cnt[uint(e2u[e])] += 1u;
    }
    uint off = 0u;
    for (uint u = 0u; u < nu; ++u) { meta->pair_off[u] = off; off += meta->pair_cnt[u]; meta->pair_cnt[u] = 0u; }
    for (uint i = 0u; i < n_req; ++i) {  // pairs of one expert in ascending row order, as the CPU path fills them
        const uint u = uint(e2u[sel_exp[i]]);
        const uint p = meta->pair_off[u] + meta->pair_cnt[u];
        meta->pair_cnt[u] += 1u;
        meta->pair_tok[p] = i / tk;
        meta->pair_uniq[p] = u;
        meta->pair_w[p] = sel_w[i];
        meta->tok_pair_idx[i] = p;
    }
    meta->T = B;
    meta->num_unique = nu;
    meta->expert_stride = d.expert_stride;
    meta->hidden_dim = d.hidden_dim;
    meta->moe_inter = d.moe_inter;
    meta->top_k = tk;
    meta->group_size = d.group_size;
    meta->flags = d.moe_flags;
    meta->gw_off = d.gw_off; meta->gs_off = d.gs_off; meta->gb_off = d.gb_off;
    meta->uw_off = d.uw_off; meta->us_off = d.us_off; meta->ub_off = d.ub_off;
    meta->dw_off = d.dw_off; meta->ds_off = d.ds_off; meta->db_off = d.db_off;
    meta->c_gw_off = d.c_gw_off; meta->c_gs_off = d.c_gs_off; meta->c_gb_off = d.c_gb_off;
    meta->c_uw_off = d.c_uw_off; meta->c_us_off = d.c_us_off; meta->c_ub_off = d.c_ub_off;
    meta->c_dw_off = d.c_dw_off; meta->c_ds_off = d.c_ds_off; meta->c_db_off = d.c_db_off;
    ind[0] = (d.moe_inter + 3u) / 4u; ind[1] = nu; ind[2] = 1u;
    ind[3] = (d.hidden_dim + 7u) / 8u; ind[4] = nu; ind[5] = 1u;
}
