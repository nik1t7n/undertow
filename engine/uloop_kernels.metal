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

// Batched Q4_G32 GEMM for T in [1..8]: reads each weight row ONCE from DRAM for all T tokens!
// 4 simdgroups (128 threads) -> 4 output rows per threadgroup.
kernel void uloop_q4_g32_gemm_batch(
    device const float* x      [[buffer(0)]], // [T, in_d]
    device const uint4* qdata  [[buffer(1)]],
    device const half*  scales [[buffer(2)]],
    device const half*  biases [[buffer(3)]],
    device float*       y      [[buffer(4)]], // [T, out_d]
    constant uint&      out_d  [[buffer(5)]],
    constant uint&      in_d   [[buffer(6)]],
    constant uint&      T      [[buffer(7)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sg_id;
    if (row >= out_d) return;
    const uint ng = in_d >> 5;
    const uint in_d4 = in_d >> 2;

    device const uint4* w_row = qdata + size_t(row) * ng;
    device const half*  s_row = scales + size_t(row) * ng;
    device const half*  b_row = biases + size_t(row) * ng;
    device const float4* x4_base = (device const float4*)x;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane; g < ng; g += 32u) {
        uint4 wv = w_row[g];
        float sc = float(s_row[g]);
        float bi = float(b_row[g]);

        // Unpack 32 weights ONCE into 8 float4 registers, then reuse across all T tokens!
        float4 w0 = float4(float(wv.x & 15u), float((wv.x >> 4) & 15u), float((wv.x >> 8) & 15u), float((wv.x >> 12) & 15u)) * sc + bi;
        float4 w1 = float4(float((wv.x >> 16) & 15u), float((wv.x >> 20) & 15u), float((wv.x >> 24) & 15u), float((wv.x >> 28) & 15u)) * sc + bi;
        float4 w2 = float4(float(wv.y & 15u), float((wv.y >> 4) & 15u), float((wv.y >> 8) & 15u), float((wv.y >> 12) & 15u)) * sc + bi;
        float4 w3 = float4(float((wv.y >> 16) & 15u), float((wv.y >> 20) & 15u), float((wv.y >> 24) & 15u), float((wv.y >> 28) & 15u)) * sc + bi;
        float4 w4 = float4(float(wv.z & 15u), float((wv.z >> 4) & 15u), float((wv.z >> 8) & 15u), float((wv.z >> 12) & 15u)) * sc + bi;
        float4 w5 = float4(float((wv.z >> 16) & 15u), float((wv.z >> 20) & 15u), float((wv.z >> 24) & 15u), float((wv.z >> 28) & 15u)) * sc + bi;
        float4 w6 = float4(float(wv.w & 15u), float((wv.w >> 4) & 15u), float((wv.w >> 8) & 15u), float((wv.w >> 12) & 15u)) * sc + bi;
        float4 w7 = float4(float((wv.w >> 16) & 15u), float((wv.w >> 20) & 15u), float((wv.w >> 24) & 15u), float((wv.w >> 28) & 15u)) * sc + bi;

        uint k4 = g << 3;
        for (uint t = 0u; t < T; ++t) {
            device const float4* xt = x4_base + size_t(t) * in_d4 + k4;
            acc[t] += dot(w0, xt[0]) + dot(w1, xt[1]) + dot(w2, xt[2]) + dot(w3, xt[3])
                    + dot(w4, xt[4]) + dot(w5, xt[5]) + dot(w6, xt[6]) + dot(w7, xt[7]);
        }
    }

    for (uint t = 0u; t < T; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) y[size_t(t) * out_d + row] = s;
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

// =============================================================================
// 4. Causal GQA / MHA FlashAttention (head_dim = 128, FP16 KV -> FP32 Out)
//    1 simdgroup (32 lanes) per (t, hq), 4 dims per lane = 128 dims in registers!
// =============================================================================
kernel void uloop_gqa_attn_d128(
    device const float* Q       [[buffer(0)]], // [T, Hq * 128]
    device const half*  K_cache [[buffer(1)]], // [total_kv_slots, max_seq, Hkv, 128]
    device const half*  V_cache [[buffer(2)]],
    device float*       Out     [[buffer(3)]], // [T, Hq * 128]
    constant uint&      T       [[buffer(4)]],
    constant uint&      pos0    [[buffer(5)]],
    constant uint&      Hq      [[buffer(6)]],
    constant uint&      Hkv     [[buffer(7)]],
    constant uint&      kv_slot [[buffer(8)]],
    constant uint&      max_seq [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (t, hq)
    uint  lane [[thread_index_in_simdgroup]])
{
    uint t  = tgid.x;
    uint hq = tgid.y;
    if (t >= T || hq >= Hq) return;
    uint hkv = hq / (Hq / Hkv);
    uint seq_end = pos0 + t + 1u;
    const float scale = 0.088388347648f; // 1 / sqrt(128)

    device const float4* q_ptr = (device const float4*)(Q + (size_t(t) * Hq + hq) * 128u);
    float4 qv = q_ptr[lane] * scale;

    float m = -1e30f;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);

    size_t slot_base = size_t(kv_slot) * max_seq * Hkv * 128u;
    size_t pos_stride = size_t(Hkv) * 128u;
    device const half* k_slot = K_cache + slot_base + size_t(hkv) * 128u;
    device const half* v_slot = V_cache + slot_base + size_t(hkv) * 128u;

    for (uint p = 0u; p < seq_end; ++p) {
        device const half4* kp = (device const half4*)(k_slot + size_t(p) * pos_stride);
        float4 kv = float4(kp[lane]);
        float score = simd_sum(dot(qv, kv));

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;

        device const half4* vp = (device const half4*)(v_slot + size_t(p) * pos_stride);
        float4 vv = float4(vp[lane]);
        acc = acc * alpha + vv * beta;
        m = m_new;
    }

    acc *= (1.0f / max(l_sum, 1e-12f));
    device float4* out_ptr = (device float4*)(Out + (size_t(t) * Hq + hq) * 128u);
    out_ptr[lane] = acc;
}
