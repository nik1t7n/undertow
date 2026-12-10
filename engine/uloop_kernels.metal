#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Undertow-Loop Metal 3.1 Kernels (Generalized Looped Transformers)
// Supports Nanbeige4.3 (GQA, Pre-Norm), ByteDance Ouro (MHA, Sandwich-Norm, Exit Gate),
// and batched T=1..8 execution for prefill & Stage 2 Self-Speculative Loop Verification!
// =============================================================================

static inline float safe_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -40.0f, 40.0f)));
}

static inline float unpack_q4_u32_dot8(uint u, float4 a0, float4 a1) {
    float4 w0 = float4(float(u & 15u), float((u >> 4) & 15u), float((u >> 8) & 15u), float((u >> 12) & 15u));
    float4 w1 = float4(float((u >> 16) & 15u), float((u >> 20) & 15u), float((u >> 24) & 15u), float((u >> 28) & 15u));
    return dot(w0, a0) + dot(w1, a1);
}

// =============================================================================
// 1. Affine Q4 (group_size=32) Matrix-Vector (T=1) & Batched Matrix-Matrix (T=1..8)
//    1 group of 32 weights = 16 bytes = exactly one coalesced uint4 load!
// =============================================================================
kernel void uloop_q4_g32_gemv_t1(
    device const float* x      [[buffer(0)]],
    device const uint4* qdata  [[buffer(1)]],
    device const half*  scales [[buffer(2)]],
    device const half*  biases [[buffer(3)]],
    device float*       y      [[buffer(4)]],
    constant uint&      out_d  [[buffer(5)]],
    constant uint&      in_d   [[buffer(6)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r0 = (tgid * 4u + sg_id) * 2u;
    const uint r1 = r0 + 1u;
    if (r0 >= out_d) return;
    const bool a1 = (r1 < out_d);
    const uint ng = in_d >> 5; // in_d / 32

    device const uint4* w0 = qdata + size_t(r0) * ng;
    device const half*  s0 = scales + size_t(r0) * ng;
    device const half*  b0 = biases + size_t(r0) * ng;
    device const uint4* w1 = a1 ? (qdata + size_t(r1) * ng) : w0;
    device const half*  s1 = a1 ? (scales + size_t(r1) * ng) : s0;
    device const half*  b1 = a1 ? (biases + size_t(r1) * ng) : b0;

    device const float4* x4 = (device const float4*)x;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g = lane; g < ng; g += 32u) {
        uint k4 = g << 3; // 8 float4s = 32 floats
        float4 x0 = x4[k4 + 0u], x1 = x4[k4 + 1u], x2 = x4[k4 + 2u], x3 = x4[k4 + 3u];
        float4 x4v = x4[k4 + 4u], x5 = x4[k4 + 5u], x6 = x4[k4 + 6u], x7 = x4[k4 + 7u];
        float4 sv = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sx = (sv.x + sv.y) + (sv.z + sv.w);

        {
            uint4 wv = w0[g];
            float d = unpack_q4_u32_dot8(wv.x, x0, x1)
                    + unpack_q4_u32_dot8(wv.y, x2, x3)
                    + unpack_q4_u32_dot8(wv.z, x4v, x5)
                    + unpack_q4_u32_dot8(wv.w, x6, x7);
            acc0 = fma(d, float(s0[g]), fma(sx, float(b0[g]), acc0));
        }
        if (a1) {
            uint4 wv = w1[g];
            float d = unpack_q4_u32_dot8(wv.x, x0, x1)
                    + unpack_q4_u32_dot8(wv.y, x2, x3)
                    + unpack_q4_u32_dot8(wv.z, x4v, x5)
                    + unpack_q4_u32_dot8(wv.w, x6, x7);
            acc1 = fma(d, float(s1[g]), fma(sx, float(b1[g]), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    if (lane == 0u) y[r0] = acc0;
    if (a1) {
        acc1 = simd_sum(acc1);
        if (lane == 0u) y[r1] = acc1;
    }
}

// One Q4_G32 row dot product with exactly the arithmetic of uloop_q4_g32_gemv_t1 (same lane split, same
// expression tree, same fma chain and simd_sum), so the fused T=1 kernels below give bit-identical outputs.
static inline float q4_row_dot_t1(device const float4* x4, device const uint4* w, device const half* sc,
                                  device const half* bi, uint ng, uint lane)
{
    float acc = 0.0f;
    for (uint g = lane; g < ng; g += 32u) {
        uint k4 = g << 3;
        float4 x0 = x4[k4 + 0u], x1 = x4[k4 + 1u], x2 = x4[k4 + 2u], x3 = x4[k4 + 3u];
        float4 x4v = x4[k4 + 4u], x5 = x4[k4 + 5u], x6 = x4[k4 + 6u], x7 = x4[k4 + 7u];
        float4 sv = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sx = (sv.x + sv.y) + (sv.z + sv.w);
        uint4 wv = w[g];
        float d = unpack_q4_u32_dot8(wv.x, x0, x1)
                + unpack_q4_u32_dot8(wv.y, x2, x3)
                + unpack_q4_u32_dot8(wv.z, x4v, x5)
                + unpack_q4_u32_dot8(wv.w, x6, x7);
        acc = fma(d, float(sc[g]), fma(sx, float(bi[g]), acc));
    }
    return simd_sum(acc);
}

// Fused T=1 gate + up + SiLU: one simdgroup per output row computes both dot products and writes
// silu(gate) * up. Replaces 3 dispatches (gate, up, silu_mul) per layer pass; bit-identical (D17).
kernel void uloop_q4_g32_gateup_silu_t1(
    device const float* x  [[buffer(0)]],
    device const uint4* qg [[buffer(1)]], device const half* sg_ [[buffer(2)]], device const half* bg [[buffer(3)]],
    device const uint4* qu [[buffer(4)]], device const half* su [[buffer(5)]], device const half* bu [[buffer(6)]],
    device float* y [[buffer(7)]], constant uint& out_d [[buffer(8)]], constant uint& in_d [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid * 4u + sg_id;
    if (r >= out_d) return;
    const uint ng = in_d >> 5;
    device const float4* x4 = (device const float4*)x;
    const float g = q4_row_dot_t1(x4, qg + size_t(r) * ng, sg_ + size_t(r) * ng, bg + size_t(r) * ng, ng, lane);
    const float u = q4_row_dot_t1(x4, qu + size_t(r) * ng, su + size_t(r) * ng, bu + size_t(r) * ng, ng, lane);
    if (lane == 0u) y[r] = safe_silu(g) * u;
}

// Fused T=1 Q, K, V projections: rows [0, nq) -> Q, [nq, nq+nk) -> K, then V; 2 rows per simdgroup as in
// uloop_q4_g32_gemv_t1. Replaces 3 dispatches per layer pass; bit-identical (D17).
kernel void uloop_q4_g32_qkv_t1(
    device const float* x  [[buffer(0)]],
    device const uint4* qq [[buffer(1)]], device const half* sq [[buffer(2)]], device const half* bq [[buffer(3)]],
    device const uint4* qk [[buffer(4)]], device const half* sk [[buffer(5)]], device const half* bk [[buffer(6)]],
    device const uint4* qv [[buffer(7)]], device const half* sv_ [[buffer(8)]], device const half* bv [[buffer(9)]],
    device float* yq [[buffer(10)]], device float* yk [[buffer(11)]], device float* yv [[buffer(12)]],
    constant uint& nq [[buffer(13)]], constant uint& nk [[buffer(14)]], constant uint& in_d [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint ng = in_d >> 5;
    const uint total = nq + 2u * nk;
    device const float4* x4 = (device const float4*)x;
    for (uint i = 0; i < 2u; ++i) {
        const uint r = (tgid * 4u + sg_id) * 2u + i;
        if (r >= total) return;
        device const uint4* w; device const half* sc; device const half* bi; device float* y; uint lr;
        if (r < nq)           { lr = r;           w = qq; sc = sq;  bi = bq; y = yq; }
        else if (r < nq + nk) { lr = r - nq;      w = qk; sc = sk;  bi = bk; y = yk; }
        else                  { lr = r - nq - nk; w = qv; sc = sv_; bi = bv; y = yv; }
        const float d = q4_row_dot_t1(x4, w + size_t(lr) * ng, sc + size_t(lr) * ng, bi + size_t(lr) * ng, ng, lane);
        if (lane == 0u) y[lr] = d;
    }
}

// Batched Q4_G32 GEMM for T = 2..8 tokens, bit-identical to uloop_q4_g32_gemv_t1 per (row, token).
// Why: the self-speculative verify runs loops 1..R-1 on a batch of drafted tokens; with Neon's first batched kernel a
// 3-loop verify at T=5 took 61 ms on Ouro-1.4B (M5) against 43 ms for a whole 4-loop T=1 step, so drafting barely
// paid. It gave one row to a simdgroup and re-read all T input vectors for every 16-byte weight group
// (8*T x-loads per weight load) and dequantized each weight. Here a simdgroup owns 4 rows: each input vector is
// loaded once per group and reused by the 4 rows, and every (row, token) runs exactly the T=1 arithmetic (same lane
// split, same dot8 / sum order, same fma chain, same simd_sum), so verify logits equal decode logits bit for bit.
// Measured on M5 (16384x2048 Q4): T=2 0.23 ms, T=4 0.36, T=8 0.66 vs T=1 0.17. Used by exact mode and, where the
// load-time tuner finds it fastest (usually width 2), in fast mode; wider batches go to the split-K MMA kernel.
template<uint BT>
static inline void q4_g32_gemm_rows4(
    device const float* x, device const uint4* qdata, device const half* scales, device const half* biases,
    device float* y, uint out_d, uint in_d, uint T, uint tgid, uint sg_id, uint lane)
{
    const uint rbase = (tgid * 4u + sg_id) * 4u;
    if (rbase >= out_d) return;
    const uint ng = in_d >> 5;
    const uint in_d4 = in_d >> 2;
    uint rows[4];
    for (uint i = 0; i < 4u; ++i) rows[i] = min(rbase + i, out_d - 1u);   // clamp: tail rows compute, never store
    float acc[4][BT];
    for (uint i = 0; i < 4u; ++i) for (uint t = 0; t < BT; ++t) acc[i][t] = 0.0f;
    device const float4* x4 = (device const float4*)x;

    for (uint g = lane; g < ng; g += 32u) {
        uint4 wv[4]; float sc[4], bi[4];
        for (uint i = 0; i < 4u; ++i) {
            const size_t o = size_t(rows[i]) * ng + g;
            wv[i] = qdata[o]; sc[i] = float(scales[o]); bi[i] = float(biases[o]);
        }
        const uint k4 = g << 3;
        for (uint t = 0; t < BT; ++t) {
            if (t >= T) break;
            device const float4* xt = x4 + t * in_d4 + k4;
            float4 x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];
            float4 x4v = xt[4], x5 = xt[5], x6 = xt[6], x7 = xt[7];
            float4 sv = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            float sx = (sv.x + sv.y) + (sv.z + sv.w);
            for (uint i = 0; i < 4u; ++i) {
                float d = unpack_q4_u32_dot8(wv[i].x, x0, x1)
                        + unpack_q4_u32_dot8(wv[i].y, x2, x3)
                        + unpack_q4_u32_dot8(wv[i].z, x4v, x5)
                        + unpack_q4_u32_dot8(wv[i].w, x6, x7);
                acc[i][t] = fma(d, sc[i], fma(sx, bi[i], acc[i][t]));
            }
        }
    }
    for (uint t = 0; t < BT; ++t) {
        if (t >= T) break;
        for (uint i = 0; i < 4u; ++i) {
            float v = simd_sum(acc[i][t]);
            if (lane == 0u && rbase + i < out_d) y[t * out_d + rbase + i] = v;
        }
    }
}

kernel void uloop_q4_g32_gemm_r4_t4(
    device const float* x [[buffer(0)]], device const uint4* qdata [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& out_d [[buffer(5)]],
    constant uint& in_d [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_gemm_rows4<4u>(x, qdata, scales, biases, y, out_d, in_d, T, tgid, sg_id, lane);
}
kernel void uloop_q4_g32_gemm_r4_t8(
    device const float* x [[buffer(0)]], device const uint4* qdata [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& out_d [[buffer(5)]],
    constant uint& in_d [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_gemm_rows4<8u>(x, qdata, scales, biases, y, out_d, in_d, T, tgid, sg_id, lane);
}

// Batched Q4_G32 GEMM on simdgroup matrices (8x8x8 MMA), fast mode, T = 1 .. 8*NT tokens.
// Each simdgroup owns 32 output rows. Per 8-wide k subtile every lane dequantizes 8 weights of its row into a
// 1 KB threadgroup tile, then NT token tiles x 4 row tiles of MMA consume it, so the 4-bit unpack (the cost floor
// of the T=1 kernel too) is paid once for up to 8*NT tokens. Small tiles keep many threadgroups resident per core.
// Input rows beyond T are clamped to row T-1 and their outputs are not stored.
// Measured on M5, 16384x2048 Q4 (GPU timestamps): T=1 GEMV 0.20-0.23 ms; this kernel 0.29-0.31 ms flat for
// T=4..8 (x1.24-1.31), the bit-exact rows4 kernel 0.33-0.41 at T=4 and 0.67-0.96 at T=8. A 1 KB tile beat a
// 4 KB one; half-precision staging was slower and lost accuracy; NT=2 (16 tokens) gave only ~15% per token
// and NT=4 spilled registers (25x slower), so only NT=1 is instantiated (D17).
// Accumulation order differs from the T=1 kernel: results match it to float rounding (max rel 1.5e-3), not bits.
template <uint NT>
static inline void q4_g32_gemm_mma(
    device const float* x, device const uint4* qdata, device const half* scales, device const half* biases,
    device float* y, uint out_d, uint in_d, uint T, uint tgid, uint sg_id, uint lane,
    threadgroup float (*wt_all)[8 * 32])
{
    threadgroup float* wt = wt_all[sg_id];
    const uint rbase = (tgid * 4u + sg_id) * 32u;
    if (rbase >= out_d) return;
    const uint row = min(rbase + lane, out_d - 1u);
    const uint ng = in_d >> 5;
    const uint TT = min(T, 8u * NT);
    simdgroup_float8x8 acc[NT][4];
    #pragma unroll
    for (uint m = 0; m < NT; ++m)
        #pragma unroll
        for (uint c = 0; c < 4u; ++c) acc[m][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const uint4* wrow = qdata + size_t(row) * ng;
    device const half* srow = scales + size_t(row) * ng;
    device const half* brow = biases + size_t(row) * ng;
    device const float* xm[NT];
    #pragma unroll
    for (uint m = 0; m < NT; ++m) xm[m] = x + size_t(min(m * 8u, TT - 1u)) * in_d;   // tiles past T read a valid row
    for (uint g = 0; g < ng; ++g) {
        const uint4 wv = wrow[g];
        const float sc = float(srow[g]), bi = float(brow[g]);
        const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint kb = g << 5;
        #pragma unroll
        for (uint w = 0; w < 4u; ++w) {
            const uint u = words[w];
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) wt[n * 32u + lane] = float((u >> (4u * n)) & 15u) * sc + bi;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a[NT];
            #pragma unroll
            for (uint m = 0; m < NT; ++m) simdgroup_load(a[m], xm[m] + kb + w * 8u, in_d);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 bm;
                simdgroup_load(bm, wt + c * 8u, 32);
                #pragma unroll
                for (uint m = 0; m < NT; ++m) simdgroup_multiply_accumulate(acc[m][c], a[m], bm, acc[m][c]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint m = 0; m < NT; ++m) {
        #pragma unroll
        for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[m][c], wt + c * 8u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rbase + lane < out_d) {
            for (uint t = m * 8u; t < TT && t < m * 8u + 8u; ++t) y[t * out_d + rbase + lane] = wt[(t - m * 8u) * 32u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ULOOP_MMA_KERNEL(NAME, NT) \
kernel void NAME( \
    device const float* x [[buffer(0)]], device const uint4* qdata [[buffer(1)]], \
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]], \
    device float* y [[buffer(4)]], constant uint& out_d [[buffer(5)]], \
    constant uint& in_d [[buffer(6)]], constant uint& T [[buffer(7)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float wt_all[4][8 * 32]; \
    q4_g32_gemm_mma<NT>(x, qdata, scales, biases, y, out_d, in_d, T, tgid, sg_id, lane, wt_all); \
}
ULOOP_MMA_KERNEL(uloop_q4_g32_gemm_mma, 1)

// Split-K simdgroup-matrix GEMM, T = 1..8: one threadgroup of 8 simdgroups owns 32 output rows and simdgroup s
// takes k groups s, s+8, s+16, ...; the 8 partial 8x32 tiles are summed through threadgroup memory. The
// unsplit kernels walk the whole input serially per simdgroup, which on an M3 Ultra cost 7-11x a T=1 GEMV for
// in_dim 5632-10752 (latency, not bandwidth); split-K cuts that chain 8x and launches 4x more threadgroups (D17).
kernel void uloop_q4_g32_gemm_mma_sk(
    device const float* x [[buffer(0)]], device const uint4* qdata [[buffer(1)]],
    device const half* scales [[buffer(2)]], device const half* biases [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint& out_d [[buffer(5)]],
    constant uint& in_d [[buffer(6)]], constant uint& T [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint NSG = 8u;
    threadgroup float wt_all[NSG][8 * 32];
    threadgroup float* wt = wt_all[sg];
    const uint rbase = tgid * 32u;
    const uint row = min(rbase + lane, out_d - 1u);
    const uint ng = in_d >> 5;
    const uint TT = min(T, 8u);
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const uint4* wrow = qdata + size_t(row) * ng;
    device const half* srow = scales + size_t(row) * ng;
    device const half* brow = biases + size_t(row) * ng;
    for (uint g = sg; g < ng; g += NSG) {
        const uint4 wv = wrow[g];
        const float sc = float(srow[g]), bi = float(brow[g]);
        const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint kb = g << 5;
        #pragma unroll
        for (uint w = 0; w < 4u; ++w) {
            const uint u = words[w];
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) wt[n * 32u + lane] = float((u >> (4u * n)) & 15u) * sc + bi;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a;
            simdgroup_load(a, x + kb + w * 8u, in_d);
            #pragma unroll
            for (uint c = 0; c < 4u; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wt + c * 8u, 32);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint c = 0; c < 4u; ++c) simdgroup_store(acc[c], wt + c * 8u, 32);   // [t 0..7][row 0..31]
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 256 threads, one (t, row) each: sum the 8 partial tiles
    const uint t = tid >> 5, r = tid & 31u;
    if (t < TT && rbase + r < out_d) {
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < NSG; ++i) sum += wt_all[i][t * 32u + r];
        y[t * out_d + rbase + r] = sum;
    }
}

// Fast GPU Argmax per row in [T, V] -> out_ids[T] (avoids scanning 166K floats on CPU!)
kernel void uloop_argmax_f32(
    device const float* logits  [[buffer(0)]],
    device int*         out_ids [[buffer(1)]],
    constant uint&      V       [[buffer(2)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float s_val[32];
    threadgroup int   s_idx[32];
    device const float* lr = logits + size_t(row) * V;

    float best_v = -1e30f;
    int   best_i = 0;
    for (uint i = tid; i < V; i += tcount) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }

    // Simdgroup reduction
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint n_sg = tcount >> 5;
        float v = (tid < n_sg) ? s_val[tid] : -1e30f;
        int   idx = (tid < n_sg) ? s_idx[tid] : 0;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int   oi = simd_shuffle_down(idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (tid == 0u) out_ids[row] = idx;
    }
}

// =============================================================================
// 2. Norms, Residual Add (Pre-Norm & Sandwich-Norm), SwiGLU
// =============================================================================
kernel void uloop_rmsnorm_f32(
    device const float* x   [[buffer(0)]],
    device const float* w   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant uint&      D   [[buffer(3)]],
    constant float&     eps [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float shared[32];
    uint D4 = D >> 2;
    device const float4* x4 = (device const float4*)(x + size_t(row) * D);
    device float4*       y4 = (device float4*)(out + size_t(row) * D);
    device const float4* w4 = (device const float4*)w;

    float sum2 = 0.0f;
    for (uint i = tid; i < D4; i += tcount) {
        float4 v = x4[i];
        sum2 += dot(v, v);
    }
    sum2 = simd_sum(sum2);
    if ((tid & 31u) == 0u) shared[tid >> 5] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < (tcount >> 5)) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = shared[0];

    for (uint i = tid; i < D4; i += tcount) {
        y4[i] = x4[i] * inv * w4[i];
    }
}

// Fused Sandwich-Norm residual add: h[row] += rmsnorm(x[row], w2)
kernel void uloop_rmsnorm_add_f32(
    device float*       h   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device const float* w   [[buffer(2)]],
    constant uint&      D   [[buffer(3)]],
    constant float&     eps [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float shared[32];
    uint D4 = D >> 2;
    device float4*       h4 = (device float4*)(h + size_t(row) * D);
    device const float4* x4 = (device const float4*)(x + size_t(row) * D);
    device const float4* w4 = (device const float4*)w;

    float sum2 = 0.0f;
    for (uint i = tid; i < D4; i += tcount) {
        float4 v = x4[i];
        sum2 += dot(v, v);
    }
    sum2 = simd_sum(sum2);
    if ((tid & 31u) == 0u) shared[tid >> 5] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < (tcount >> 5)) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = shared[0];

    for (uint i = tid; i < D4; i += tcount) {
        h4[i] += x4[i] * inv * w4[i];
    }
}

kernel void uloop_add_inplace_f32(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint&      N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint idx4 = gid * 4u;
    if (idx4 + 3u < N) {
        ((device float4*)a)[gid] += ((device const float4*)b)[gid];
    } else {
        for (uint k = 0u; k < 4u && idx4 + k < N; ++k) a[idx4 + k] += b[idx4 + k];
    }
}

kernel void uloop_silu_mul_f32(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    constant uint&      N    [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint idx4 = gid * 4u;
    if (idx4 + 3u < N) {
        float4 g = ((device float4*)gate)[gid];
        float4 u = ((device const float4*)up)[gid];
        float4 y;
        y.x = safe_silu(g.x) * u.x;
        y.y = safe_silu(g.y) * u.y;
        y.z = safe_silu(g.z) * u.z;
        y.w = safe_silu(g.w) * u.w;
        ((device float4*)gate)[gid] = y;
    } else {
        for (uint k = 0u; k < 4u && idx4 + k < N; ++k) {
            gate[idx4 + k] = safe_silu(gate[idx4 + k]) * up[idx4 + k];
        }
    }
}

// =============================================================================
// 3. RoPE (half-split NeoX/Llama) + FP16 KV-Cache Write (indexed by kv_slot)
//    KV layout: [kv_slot, max_seq, Hkv, Dh]
// =============================================================================
kernel void uloop_rope_kv_write(
    device float*       Q       [[buffer(0)]], // [T, Hq * Dh]
    device const float* K_in    [[buffer(1)]], // [T, Hkv * Dh]
    device const float* V_in    [[buffer(2)]], // [T, Hkv * Dh]
    device half*        K_cache [[buffer(3)]], // [total_kv_slots, max_seq, Hkv, Dh]
    device half*        V_cache [[buffer(4)]], // [total_kv_slots, max_seq, Hkv, Dh]
    constant uint&      T       [[buffer(5)]],
    constant uint&      pos0    [[buffer(6)]],
    constant uint&      Hq      [[buffer(7)]],
    constant uint&      Hkv     [[buffer(8)]],
    constant uint&      Dh      [[buffer(9)]],
    constant uint&      kv_slot [[buffer(10)]],
    constant uint&      max_seq [[buffer(11)]],
    constant float&     log_theta [[buffer(12)]], // log(rope_theta)
    uint3 gid [[thread_position_in_grid]])        // (d in [0..Dh/2), h in [0..Hq), t in [0..T))
{
    uint halfD = Dh >> 1;
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= halfD || h >= Hq || t >= T) return;

    float pos = float(pos0 + t);
    float inv_freq = exp(-float(2u * d) / float(Dh) * log_theta);
    float ang = pos * inv_freq;
    float cs = cos(ang);
    float sn = sin(ang);

    // Rotate Q in-place
    size_t q_off = (size_t(t) * Hq + h) * Dh;
    float q0 = Q[q_off + d];
    float q1 = Q[q_off + d + halfD];
    Q[q_off + d]         = q0 * cs - q1 * sn;
    Q[q_off + d + halfD] = q1 * cs + q0 * sn;

    // Rotate K and write K, V into FP16 KV cache
    if (h < Hkv) {
        size_t kv_in_off = (size_t(t) * Hkv + h) * Dh;
        float k0 = K_in[kv_in_off + d];
        float k1 = K_in[kv_in_off + d + halfD];
        size_t dst_off = (((size_t(kv_slot) * max_seq + (pos0 + t)) * Hkv) + h) * Dh;
        K_cache[dst_off + d]         = half(k0 * cs - k1 * sn);
        K_cache[dst_off + d + halfD] = half(k1 * cs + k0 * sn);
        V_cache[dst_off + d]         = half(V_in[kv_in_off + d]);
        V_cache[dst_off + d + halfD] = half(V_in[kv_in_off + d + halfD]);
    }
}

// Split-position variant (flash-decoding inside one threadgroup): 8 simdgroups per (t, hq), simdgroup s takes
// positions s, s+8, s+16, ... with its own running max / sum / accumulator, then the 8 partial states are merged.
// The old kernel walked every position in one dependent chain (simd_sum + 2 exp per position): on M5 it cost
// ~7 of 42 ms per Ouro token at a 60-token context and grows with context (D17). The split depends only on the
// position index, never on T, so a token gets identical attention in a T=1 step and inside a batched verify.
// It replaced a serial kernel (one simdgroup per head walking every position): Ouro on an M3 Ultra at a 3.6K
// context decoded 5.2 -> 30.7 tok/s and prefilled 77 -> 317 tok/s.
template <uint NSG>
static inline void gqa_attn_d128_split(
    device const float* Q, device const half* K_cache, device const half* V_cache, device float* Out,
    uint T, uint pos0, uint Hq, uint Hkv, uint kv_slot, uint max_seq, uint2 tgid, uint sg, uint lane,
    threadgroup float* sm, threadgroup float* sl, threadgroup float4 (*sacc)[32])
{
    uint t  = tgid.x;
    uint hq = tgid.y;
    if (t >= T || hq >= Hq) return;
    uint hkv = hq / (Hq / Hkv);
    uint seq_end = pos0 + t + 1u;
    const float scale = 0.088388347648f;
    float4 qv = ((device const float4*)(Q + (size_t(t) * Hq + hq) * 128u))[lane] * scale;
    size_t slot_base = size_t(kv_slot) * max_seq * Hkv * 128u;
    size_t pos_stride = size_t(Hkv) * 128u;
    device const half* k_slot = K_cache + slot_base + size_t(hkv) * 128u;
    device const half* v_slot = V_cache + slot_base + size_t(hkv) * 128u;

    float m = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint p = sg; p < seq_end; p += NSG) {
        float4 kv = float4(((device const half4*)(k_slot + size_t(p) * pos_stride))[lane]);
        float score = simd_sum(dot(qv, kv));
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        float4 vv = float4(((device const half4*)(v_slot + size_t(p) * pos_stride))[lane]);
        acc = acc * alpha + vv * beta;
        m = m_new;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l_sum; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float M = sm[0];
    for (uint i = 1; i < NSG; ++i) M = max(M, sm[i]);
    float L = 0.0f; float4 A = float4(0.0f);
    for (uint i = 0; i < NSG; ++i) { float w = exp(sm[i] - M); L += sl[i] * w; A += sacc[i][lane] * w; }
    ((device float4*)(Out + (size_t(t) * Hq + hq) * 128u))[lane] = A * (1.0f / max(L, 1e-12f));
}

#define ULOOP_ATTN_KERNEL(NAME, NSG) \
kernel void NAME( \
    device const float* Q [[buffer(0)]], device const half* K_cache [[buffer(1)]], \
    device const half* V_cache [[buffer(2)]], device float* Out [[buffer(3)]], \
    constant uint& T [[buffer(4)]], constant uint& pos0 [[buffer(5)]], constant uint& Hq [[buffer(6)]], \
    constant uint& Hkv [[buffer(7)]], constant uint& kv_slot [[buffer(8)]], constant uint& max_seq [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float sm[NSG], sl[NSG]; \
    threadgroup float4 sacc[NSG][32]; \
    gqa_attn_d128_split<NSG>(Q, K_cache, V_cache, Out, T, pos0, Hq, Hkv, kv_slot, max_seq, tgid, sg, lane, sm, sl, sacc); \
}
ULOOP_ATTN_KERNEL(uloop_gqa_attn_d128_s8, 8)
ULOOP_ATTN_KERNEL(uloop_gqa_attn_d128_s16, 16)
ULOOP_ATTN_KERNEL(uloop_gqa_attn_d128_s32, 32)

// Embedding gather on the GPU: out[t] = float(emb[toks[t]]). The embedding table is the bundle's f16 file mapped
// read-only (file-backed pages, not app memory), so a draft chain can feed each drafted token back into the next
// pass without a CPU round trip (D17).
kernel void uloop_embed_gather_f16(
    device const half*  emb  [[buffer(0)]],
    device const int*   toks [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint&      D    [[buffer(3)]],
    constant uint&      V    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x, t = gid.y;
    if (d >= D) return;
    const uint tok = uint(clamp(toks[t], 0, int(V) - 1));
    out[size_t(t) * D + d] = float(emb[size_t(tok) * D + d]);
}

kernel void uloop_copy_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = src[gid];
}
