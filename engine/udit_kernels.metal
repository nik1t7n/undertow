#include <metal_stdlib>
using namespace metal;

// =============================================================================
// 1. Bit-exact FP8 E4M3FN -> BF16 dequantization with per-row FP32 scale
//    FP8 E4M3FN: 1 sign, 4 exp (bias=7), 3 mantissa; 0x7F/0xFF = NaN, max = 448.0
// =============================================================================
static inline float fp8_e4m3fn_to_float(uchar b) {
    uint sign = (b >> 7) & 1u;
    uint exp  = (b >> 3) & 0xFu;
    uint mant = b & 0x7u;
    float val;
    if (exp == 0u) {
        val = float(mant) * 0.001953125f; // mant * 2^-9
    } else if (exp == 15u && mant == 7u) {
        val = 0.0f;
    } else {
        uint f32_exp  = (exp + 120u) << 23;
        uint f32_mant = mant << 20;
        val = as_type<float>(f32_exp | f32_mant);
    }
    return sign ? -val : val;
}

kernel void dequant_fp8_to_bf16(
    device const uchar4* src   [[buffer(0)]],
    device const float*  scale [[buffer(1)]],
    device bfloat4*      dst   [[buffer(2)]],
    constant uint&       rows  [[buffer(3)]],
    constant uint&       cols4 [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint r  = gid.y;
    if (r >= rows || c4 >= cols4) return;
    float s = scale[r];
    uint idx = r * cols4 + c4;
    uchar4 b = src[idx];
    bfloat4 out;
    out.x = bfloat(fp8_e4m3fn_to_float(b.x) * s);
    out.y = bfloat(fp8_e4m3fn_to_float(b.y) * s);
    out.z = bfloat(fp8_e4m3fn_to_float(b.z) * s);
    out.w = bfloat(fp8_e4m3fn_to_float(b.w) * s);
    dst[idx] = out;
}

kernel void dequant_fp8_to_bf16_scalar(
    device const uchar* src   [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat*      dst   [[buffer(2)]],
    constant uint&      rows  [[buffer(3)]],
    constant uint&      cols  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint r = gid.y;
    if (r >= rows || c >= cols) return;
    uint idx = r * cols + c;
    dst[idx] = bfloat(fp8_e4m3fn_to_float(src[idx]) * scale[r]);
}

// =============================================================================
// 2. Norms, Modulations, Bias, Activations (Native BF16 I/O, FP32 accumulation)
// =============================================================================
kernel void rmsnorm_mod_bf16(
    device const bfloat* x         [[buffer(0)]],
    device const float*  w         [[buffer(1)]],
    device const float*  mod_scale [[buffer(2)]],
    device bfloat*       out       [[buffer(3)]],
    constant uint&       D         [[buffer(4)]],
    constant float&      eps       [[buffer(5)]],
    constant uint&       use_mod   [[buffer(6)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float shared[32];
    device const bfloat* xr = x + size_t(row) * D;
    device bfloat*       yr = out + size_t(row) * D;

    float sum2 = 0.0f;
    for (uint i = tid; i < D; i += tcount) {
        float v = float(xr[i]);
        sum2 += v * v;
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

    if (use_mod) {
        for (uint i = tid; i < D; i += tcount) {
            yr[i] = bfloat(float(xr[i]) * inv * w[i] * mod_scale[i]);
        }
    } else {
        for (uint i = tid; i < D; i += tcount) {
            yr[i] = bfloat(float(xr[i]) * inv * w[i]);
        }
    }
}

kernel void rmsnorm_gated_add_bf16(
    device bfloat*       h    [[buffer(0)]],
    device const bfloat* x    [[buffer(1)]],
    device const float*  w    [[buffer(2)]],
    device const float*  gate [[buffer(3)]],
    constant uint&       D    [[buffer(4)]],
    constant float&      eps  [[buffer(5)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float shared[32];
    device const bfloat* xr = x + size_t(row) * D;
    device bfloat*       hr = h + size_t(row) * D;

    float sum2 = 0.0f;
    for (uint i = tid; i < D; i += tcount) {
        float v = float(xr[i]);
        sum2 += v * v;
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

    for (uint i = tid; i < D; i += tcount) {
        float normed = float(xr[i]) * inv * w[i];
        hr[i] = bfloat(float(hr[i]) + gate[i] * normed);
    }
}

kernel void layernorm_mod_bf16(
    device const bfloat* x     [[buffer(0)]],
    device const float*  scale [[buffer(1)]],
    device bfloat*       out   [[buffer(2)]],
    constant uint&       D     [[buffer(3)]],
    constant float&      eps   [[buffer(4)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float s_sum[32];
    threadgroup float s_sq[32];
    device const bfloat* xr = x + size_t(row) * D;
    device bfloat*       yr = out + size_t(row) * D;

    float sum = 0.0f, sum2 = 0.0f;
    for (uint i = tid; i < D; i += tcount) {
        float v = float(xr[i]);
        sum += v;
        sum2 += v * v;
    }
    sum  = simd_sum(sum);
    sum2 = simd_sum(sum2);
    if ((tid & 31u) == 0u) { s_sum[tid >> 5] = sum; s_sq[tid >> 5] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float a = (tid < (tcount >> 5)) ? s_sum[tid] : 0.0f;
        float b = (tid < (tcount >> 5)) ? s_sq[tid]  : 0.0f;
        a = simd_sum(a);
        b = simd_sum(b);
        if (tid == 0u) {
            float mean = a / float(D);
            float var  = max(b / float(D) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0]  = rsqrt(var + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0];
    float inv  = s_sq[0];
    for (uint i = tid; i < D; i += tcount) {
        yr[i] = bfloat((float(xr[i]) - mean) * inv * scale[i]);
    }
}

kernel void add_inplace_bf16(
    device bfloat*       a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    constant uint&       N [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) a[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

static inline float safe_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

static inline float safe_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -40.0f, 40.0f)));
}

kernel void silu_mul_bf16(
    device const bfloat* w1  [[buffer(0)]],
    device const bfloat* w3  [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant uint&       N   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float a = float(w1[gid]);
    float b = float(w3[gid]);
    out[gid] = bfloat(safe_silu(a) * b);
}

kernel void add_bias_bf16(
    device bfloat*      y    [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint&      M    [[buffer(2)]],
    constant uint&      N    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y >= M || gid.x >= N) return;
    size_t idx = size_t(gid.y) * N + gid.x;
    y[idx] = bfloat(float(y[idx]) + bias[gid.x]);
}

kernel void adaln_split_act(
    device const bfloat* raw  [[buffer(0)]],
    device const float*  bias [[buffer(1)]],
    device float*        out  [[buffer(2)]],
    constant uint&       D    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= D) return;
    out[0*D + gid] = 1.0f + float(raw[0*D + gid]) + bias[0*D + gid];
    out[1*D + gid] = safe_tanh(float(raw[1*D + gid]) + bias[1*D + gid]);
    out[2*D + gid] = 1.0f + float(raw[2*D + gid]) + bias[2*D + gid];
    out[3*D + gid] = safe_tanh(float(raw[3*D + gid]) + bias[3*D + gid]);
}

// =============================================================================
// 3. QK-RMSNorm + MRoPE / RoPE Unpacking (BF16)
// =============================================================================
kernel void dit_qkv_norm_mrope(
    device const bfloat* qkv     [[buffer(0)]],
    device const float*  norm_q  [[buffer(1)]],
    device const float*  norm_k  [[buffer(2)]],
    device const float*  cos_tab [[buffer(3)]],
    device const float*  sin_tab [[buffer(4)]],
    device bfloat*       Q_out   [[buffer(5)]],
    device bfloat*       K_out   [[buffer(6)]],
    device bfloat*       V_out   [[buffer(7)]],
    constant uint&       L       [[buffer(8)]],
    constant uint&       H       [[buffer(9)]],
    constant uint&       D       [[buffer(10)]],
    constant float&      eps     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint l = tgid.x;
    uint h = tgid.y;
    if (l >= L || h >= H) return;
    uint halfD = D >> 1;

    size_t base_l = size_t(l) * (3u * H * D);
    device const bfloat* q_src = qkv + base_l + (0u * H + h) * D;
    device const bfloat* k_src = qkv + base_l + (1u * H + h) * D;
    device const bfloat* v_src = qkv + base_l + (2u * H + h) * D;

    float q0 = float(q_src[tid]), q1 = float(q_src[tid + halfD]);
    float k0 = float(k_src[tid]), k1 = float(k_src[tid + halfD]);

    threadgroup float sq_q[4];
    threadgroup float sq_k[4];
    float lq = simd_sum(q0 * q0 + q1 * q1);
    float lk = simd_sum(k0 * k0 + k1 * k1);
    if ((tid & 31u) == 0u) { sq_q[tid >> 5] = lq; sq_k[tid >> 5] = lk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = rsqrt((sq_q[0] + sq_q[1] + sq_q[2] + sq_q[3]) / float(D) + eps);
    float inv_k = rsqrt((sq_k[0] + sq_k[1] + sq_k[2] + sq_k[3]) / float(D) + eps);

    q0 *= inv_q * norm_q[tid];
    q1 *= inv_q * norm_q[tid + halfD];
    k0 *= inv_k * norm_k[tid];
    k1 *= inv_k * norm_k[tid + halfD];

    device const float* cs = cos_tab + size_t(l) * D;
    device const float* sn = sin_tab + size_t(l) * D;
    float c0 = cs[tid], c1 = cs[tid + halfD];
    float s0 = sn[tid], s1 = sn[tid + halfD];

    size_t dst_base = (size_t(h) * L + l) * D;
    Q_out[dst_base + tid]         = bfloat(q0 * c0 - q1 * s0);
    Q_out[dst_base + tid + halfD] = bfloat(q1 * c1 + q0 * s1);
    K_out[dst_base + tid]         = bfloat(k0 * c0 - k1 * s0);
    K_out[dst_base + tid + halfD] = bfloat(k1 * c1 + q0 * 0.0f + k0 * s1);
    V_out[dst_base + tid]         = v_src[tid];
    V_out[dst_base + tid + halfD] = v_src[tid + halfD];
}

// Offset variant for Cond-KV Freeze: processes only L_q image tokens (starting at seq pos_off),
// writes Q_out with stride L_q and writes K_out/V_out into full KV buffers at [pos_off .. pos_off + L_q) with stride L_kv.
kernel void dit_qkv_norm_mrope_offset(
    device const bfloat* qkv     [[buffer(0)]],
    device const float*  norm_q  [[buffer(1)]],
    device const float*  norm_k  [[buffer(2)]],
    device const float*  cos_tab [[buffer(3)]],
    device const float*  sin_tab [[buffer(4)]],
    device bfloat*       Q_out   [[buffer(5)]],
    device bfloat*       K_out   [[buffer(6)]],
    device bfloat*       V_out   [[buffer(7)]],
    constant uint&       L_q     [[buffer(8)]],
    constant uint&       L_kv    [[buffer(9)]],
    constant uint&       pos_off [[buffer(10)]],
    constant uint&       H       [[buffer(11)]],
    constant uint&       D       [[buffer(12)]],
    constant float&      eps     [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint l = tgid.x;
    uint h = tgid.y;
    if (l >= L_q || h >= H) return;
    uint halfD = D >> 1;

    size_t base_l = size_t(l) * (3u * H * D);
    device const bfloat* q_src = qkv + base_l + (0u * H + h) * D;
    device const bfloat* k_src = qkv + base_l + (1u * H + h) * D;
    device const bfloat* v_src = qkv + base_l + (2u * H + h) * D;

    float q0 = float(q_src[tid]), q1 = float(q_src[tid + halfD]);
    float k0 = float(k_src[tid]), k1 = float(k_src[tid + halfD]);

    threadgroup float sq_q[4];
    threadgroup float sq_k[4];
    float lq = simd_sum(q0 * q0 + q1 * q1);
    float lk = simd_sum(k0 * k0 + k1 * k1);
    if ((tid & 31u) == 0u) { sq_q[tid >> 5] = lq; sq_k[tid >> 5] = lk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = rsqrt((sq_q[0] + sq_q[1] + sq_q[2] + sq_q[3]) / float(D) + eps);
    float inv_k = rsqrt((sq_k[0] + sq_k[1] + sq_k[2] + sq_k[3]) / float(D) + eps);

    q0 *= inv_q * norm_q[tid];
    q1 *= inv_q * norm_q[tid + halfD];
    k0 *= inv_k * norm_k[tid];
    k1 *= inv_k * norm_k[tid + halfD];

    uint abs_l = pos_off + l;
    device const float* cs = cos_tab + size_t(abs_l) * D;
    device const float* sn = sin_tab + size_t(abs_l) * D;
    float c0 = cs[tid], c1 = cs[tid + halfD];
    float s0 = sn[tid], s1 = sn[tid + halfD];

    size_t q_dst  = (size_t(h) * L_q  + l)     * D;
    size_t kv_dst = (size_t(h) * L_kv + abs_l) * D;
    Q_out[q_dst + tid]          = bfloat(q0 * c0 - q1 * s0);
    Q_out[q_dst + tid + halfD]  = bfloat(q1 * c1 + q0 * s1);
    K_out[kv_dst + tid]         = bfloat(k0 * c0 - k1 * s0);
    K_out[kv_dst + tid + halfD] = bfloat(k1 * c1 + k0 * s1);
    V_out[kv_dst + tid]         = v_src[tid];
    V_out[kv_dst + tid + halfD] = v_src[tid + halfD];
}

// Save (dir=0) or Restore (dir=1) static conditioning KV slice [H, cond_len, D] <-> full KV [H, L_kv, D]
kernel void dit_kv_cache_io(
    device bfloat*  full_k  [[buffer(0)]],
    device bfloat*  full_v  [[buffer(1)]],
    device bfloat*  cache_k [[buffer(2)]],
    device bfloat*  cache_v [[buffer(3)]],
    constant uint&  cond_len [[buffer(4)]],
    constant uint&  L_kv    [[buffer(5)]],
    constant uint&  H       [[buffer(6)]],
    constant uint&  D       [[buffer(7)]],
    constant uint&  restore [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x, l = gid.y, h = gid.z;
    if (d >= D || l >= cond_len || h >= H) return;
    size_t fi = (size_t(h) * L_kv + l) * D + d;
    size_t ci = (size_t(h) * cond_len + l) * D + d;
    if (restore == 0u) {
        cache_k[ci] = full_k[fi];
        cache_v[ci] = full_v[fi];
    } else {
        full_k[fi] = cache_k[ci];
        full_v[fi] = cache_v[ci];
    }
}

kernel void qwen3_qk_norm_rope(
    device const bfloat* q_in    [[buffer(0)]],
    device const bfloat* k_in    [[buffer(1)]],
    device const bfloat* v_in    [[buffer(2)]],
    device const float*  q_norm  [[buffer(3)]],
    device const float*  k_norm  [[buffer(4)]],
    device const float*  cos_tab [[buffer(5)]],
    device const float*  sin_tab [[buffer(6)]],
    device bfloat*       Q_out   [[buffer(7)]],
    device bfloat*       K_out   [[buffer(8)]],
    device bfloat*       V_out   [[buffer(9)]],
    constant uint&       L       [[buffer(10)]],
    constant uint&       Hq      [[buffer(11)]],
    constant uint&       Hkv     [[buffer(12)]],
    constant uint&       D       [[buffer(13)]],
    constant float&      eps     [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint l = tgid.x;
    uint h = tgid.y;
    if (l >= L || h >= Hq) return;
    uint halfD = D >> 1;

    device const float* cs = cos_tab + size_t(l) * D;
    device const float* sn = sin_tab + size_t(l) * D;
    float c0 = cs[tid], c1 = cs[tid + halfD];
    float s0 = sn[tid], s1 = sn[tid + halfD];

    device const bfloat* qs = q_in + (size_t(l) * Hq + h) * D;
    float q0 = float(qs[tid]), q1 = float(qs[tid + halfD]);
    threadgroup float sq[2];
    float lq = simd_sum(q0 * q0 + q1 * q1);
    if ((tid & 31u) == 0u) sq[tid >> 5] = lq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = rsqrt((sq[0] + sq[1]) / float(D) + eps);
    q0 *= inv_q * q_norm[tid];
    q1 *= inv_q * q_norm[tid + halfD];
    size_t q_dst = (size_t(h) * L + l) * D;
    Q_out[q_dst + tid]         = bfloat(q0 * c0 - q1 * s0);
    Q_out[q_dst + tid + halfD] = bfloat(q1 * c1 + q0 * s1);

    if (h < Hkv) {
        device const bfloat* ks = k_in + (size_t(l) * Hkv + h) * D;
        device const bfloat* vs = v_in + (size_t(l) * Hkv + h) * D;
        float k0 = float(ks[tid]), k1 = float(ks[tid + halfD]);
        float lk = simd_sum(k0 * k0 + k1 * k1);
        if ((tid & 31u) == 0u) sq[tid >> 5] = lk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = rsqrt((sq[0] + sq[1]) / float(D) + eps);
        k0 *= inv_k * k_norm[tid];
        k1 *= inv_k * k_norm[tid + halfD];
        size_t kv_dst = (size_t(h) * L + l) * D;
        K_out[kv_dst + tid]         = bfloat(k0 * c0 - k1 * s0);
        K_out[kv_dst + tid + halfD] = bfloat(k1 * c1 + k0 * s1);
        V_out[kv_dst + tid]         = vs[tid];
        V_out[kv_dst + tid + halfD] = vs[tid + halfD];
    }
}

// =============================================================================
// 4. Causal GQA FlashAttention for Qwen3-VL text encoder (BF16, head_dim=128)
// =============================================================================
kernel void flash_attn_causal_gqa_d128(
    device const bfloat* Q   [[buffer(0)]],
    device const bfloat* K   [[buffer(1)]],
    device const bfloat* V   [[buffer(2)]],
    device bfloat*       Out [[buffer(3)]],
    constant uint&       L   [[buffer(4)]],
    constant uint&       Hq  [[buffer(5)]],
    constant uint&       Hkv [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint q_pos = tgid.x;
    uint hq    = tgid.y;
    if (q_pos >= L || hq >= Hq) return;
    uint hkv = hq / (Hq / Hkv);
    const float scale = 0.088388347648f;

    device const bfloat* q_ptr = Q + (size_t(hq) * L + q_pos) * 128u;
    float4 qv = float4(q_ptr[lane*4+0], q_ptr[lane*4+1], q_ptr[lane*4+2], q_ptr[lane*4+3]) * scale;

    float m = -1e30f;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);

    device const bfloat* k_head = K + size_t(hkv) * L * 128u;
    device const bfloat* v_head = V + size_t(hkv) * L * 128u;

    for (uint k_pos = 0; k_pos <= q_pos; ++k_pos) {
        device const bfloat* kp = k_head + size_t(k_pos) * 128u;
        float4 kv = float4(kp[lane*4+0], kp[lane*4+1], kp[lane*4+2], kp[lane*4+3]);
        float score = simd_sum(dot(qv, kv));

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;

        device const bfloat* vp = v_head + size_t(k_pos) * 128u;
        float4 vv = float4(vp[lane*4+0], vp[lane*4+1], vp[lane*4+2], vp[lane*4+3]);
        acc = acc * alpha + vv * beta;
        m = m_new;
    }

    acc *= (1.0f / l_sum);
    device bfloat* op = Out + (size_t(q_pos) * Hq + hq) * 128u;
    op[lane*4+0] = bfloat(acc.x);
    op[lane*4+1] = bfloat(acc.y);
    op[lane*4+2] = bfloat(acc.z);
    op[lane*4+3] = bfloat(acc.w);
}

// =============================================================================
// 5. Flux2 KL AutoEncoder (VAE) Metal Kernels (FP32 for exact color fidelity)
// =============================================================================
kernel void vae_groupnorm_f32(
    device const float* x     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device const float* b     [[buffer(2)]],
    device float*       out   [[buffer(3)]],
    constant uint&      C     [[buffer(4)]],
    constant uint&      HW    [[buffer(5)]],
    constant uint&      G     [[buffer(6)]],
    constant uint&      silu  [[buffer(7)]],
    uint g      [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    if (g >= G) return;
    threadgroup float s_sum[32];
    threadgroup float s_sq[32];

    uint cpg = C / G;
    uint c0  = g * cpg;
    size_t N = size_t(cpg) * HW;
    device const float* xg = x + size_t(c0) * HW;

    float sum = 0.0f, sum2 = 0.0f;
    for (size_t i = tid; i < N; i += tcount) {
        float v = xg[i];
        sum += v;
        sum2 += v * v;
    }
    sum  = simd_sum(sum);
    sum2 = simd_sum(sum2);
    if ((tid & 31u) == 0u) { s_sum[tid >> 5] = sum; s_sq[tid >> 5] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float a  = (tid < (tcount >> 5)) ? s_sum[tid] : 0.0f;
        float b2 = (tid < (tcount >> 5)) ? s_sq[tid]  : 0.0f;
        a = simd_sum(a); b2 = simd_sum(b2);
        if (tid == 0u) {
            float mean = a / float(N);
            float var  = max(b2 / float(N) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sq[0]  = rsqrt(var + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sq[0];

    device float* yg = out + size_t(c0) * HW;
    for (size_t i = tid; i < N; i += tcount) {
        uint c = c0 + uint(i / HW);
        float v = (xg[i] - mean) * inv * w[c] + b[c];
        if (silu) v = v / (1.0f + exp(-v));
        yg[i] = v;
    }
}

kernel void vae_im2col_strip_f32(
    device const float* x      [[buffer(0)]],
    device float*       col    [[buffer(1)]],
    constant uint&      Cin    [[buffer(2)]],
    constant uint&      Hin    [[buffer(3)]],
    constant uint&      Win    [[buffer(4)]],
    constant uint&      Wout   [[buffer(5)]],
    constant uint&      y0     [[buffer(6)]],
    constant uint&      stripH [[buffer(7)]],
    constant uint&      stride [[buffer(8)]],
    constant uint&      pad    [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint wo = gid.x, sy = gid.y, kidx = gid.z;
    if (wo >= Wout || sy >= stripH || kidx >= Cin * 9u) return;
    uint ci = kidx / 9u;
    uint rem = kidx - ci * 9u;
    int kh = int(rem / 3u);
    int kw = int(rem % 3u);
    int ih = int((y0 + sy) * stride) - int(pad) + kh;
    int iw = int(wo * stride) - int(pad) + kw;
    float v = 0.0f;
    if (ih >= 0 && ih < int(Hin) && iw >= 0 && iw < int(Win)) {
        v = x[(size_t(ci) * Hin + uint(ih)) * Win + uint(iw)];
    }
    size_t N = size_t(stripH) * Wout;
    col[size_t(kidx) * N + size_t(sy) * Wout + wo] = v;
}

kernel void vae_scatter_strip_f32(
    device const float* strip  [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device const float* res    [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant uint&      Cout   [[buffer(4)]],
    constant uint&      Hout   [[buffer(5)]],
    constant uint&      Wout   [[buffer(6)]],
    constant uint&      y0     [[buffer(7)]],
    constant uint&      stripH [[buffer(8)]],
    constant uint&      add_r  [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint wo = gid.x, sy = gid.y, co = gid.z;
    if (wo >= Wout || sy >= stripH || co >= Cout) return;
    size_t sidx = (size_t(co) * stripH + sy) * Wout + wo;
    size_t didx = (size_t(co) * Hout + (y0 + sy)) * Wout + wo;
    float v = strip[sidx] + bias[co];
    if (add_r) v += res[didx];
    out[didx] = v;
}

kernel void vae_upsample_2x_f32(
    device const float* x   [[buffer(0)]],
    device float*       out [[buffer(1)]],
    constant uint&      C   [[buffer(2)]],
    constant uint&      H   [[buffer(3)]],
    constant uint&      W   [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint wo = gid.x, ho = gid.y, c = gid.z;
    if (wo >= W * 2u || ho >= H * 2u || c >= C) return;
    size_t sidx = (size_t(c) * H + (ho >> 1)) * W + (wo >> 1);
    size_t didx = (size_t(c) * (H * 2u) + ho) * (W * 2u) + wo;
    out[didx] = x[sidx];
}

kernel void vae_mid_attn_f32(
    device const float* Q   [[buffer(0)]],
    device const float* K   [[buffer(1)]],
    device const float* V   [[buffer(2)]],
    device float*       Out [[buffer(3)]],
    constant uint&      C   [[buffer(4)]],
    constant uint&      N   [[buffer(5)]],
    uint q_idx [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (q_idx >= N) return;
    const float scale = rsqrt(float(C));
    float qv[16], acc[16];
    for (uint i = 0; i < 16u; ++i) {
        uint c = lane + i * 32u;
        qv[i] = (c < C) ? Q[size_t(c) * N + q_idx] * scale : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -1e30f, l_sum = 0.0f;
    for (uint k_idx = 0; k_idx < N; ++k_idx) {
        float dot_p = 0.0f;
        for (uint i = 0; i < 16u; ++i) {
            uint c = lane + i * 32u;
            if (c < C) dot_p += qv[i] * K[size_t(c) * N + k_idx];
        }
        float score = simd_sum(dot_p);
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta  = exp(score - m_new);
        l_sum = l_sum * alpha + beta;
        for (uint i = 0; i < 16u; ++i) {
            uint c = lane + i * 32u;
            float vv = (c < C) ? V[size_t(c) * N + k_idx] : 0.0f;
            acc[i] = acc[i] * alpha + vv * beta;
        }
        m = m_new;
    }
    float inv_l = 1.0f / l_sum;
    for (uint i = 0; i < 16u; ++i) {
        uint c = lane + i * 32u;
        if (c < C) Out[size_t(c) * N + q_idx] = acc[i] * inv_l;
    }
}

kernel void vae_crop_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant uint&      C   [[buffer(2)]],
    constant uint&      H   [[buffer(3)]],
    constant uint&      W   [[buffer(4)]],
    constant uint&      y0  [[buffer(5)]],
    constant uint&      x0  [[buffer(6)]],
    constant uint&      th  [[buffer(7)]],
    constant uint&      tw  [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint x = gid.x, y = gid.y, c = gid.z;
    if (x >= tw || y >= th || c >= C) return;
    dst[(size_t(c) * th + y) * tw + x] = src[(size_t(c) * H + (y0 + y)) * W + (x0 + x)];
}
