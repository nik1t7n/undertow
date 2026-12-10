#include <metal_stdlib>
using namespace metal;

// =============================================================================
// 1. Bit-exact FP8 E4M3FN -> BF16 dequantization via 1 KiB constant LUT
//    Zero branches; supports both row-major [N, K] and coalesced transposed [K, N].
// =============================================================================
constant float kFp8E4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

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
    out.x = bfloat(kFp8E4M3Lut[b.x] * s);
    out.y = bfloat(kFp8E4M3Lut[b.y] * s);
    out.z = bfloat(kFp8E4M3Lut[b.z] * s);
    out.w = bfloat(kFp8E4M3Lut[b.w] * s);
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
    dst[idx] = bfloat(kFp8E4M3Lut[src[idx]] * scale[r]);
}

// Coalesced 32x32 tiled FP8 [rows=N, cols=K] -> transposed BF16 [K, N]
// Eliminates MPSGraph transposeTensor overhead (+5% GEMM speed, lower MPSHeap).
kernel void dequant_fp8_to_bf16_transposed(
    device const uchar* src   [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat*      dst   [[buffer(2)]],
    constant uint&      rows  [[buffer(3)]],
    constant uint&      cols  [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid  [[thread_position_in_threadgroup]])
{
    threadgroup bfloat tile[32][33];
    uint tileCol = tgid.x * 32u;
    uint tileRow = tgid.y * 32u;
    uint tx = tid.x; // 0..31
    uint ty = tid.y; // 0..7

    for (uint j = 0u; j < 32u; j += 8u) {
        uint r = tileRow + ty + j;
        uint c = tileCol + tx;
        bfloat val = bfloat(0.0f);
        if (r < rows && c < cols) {
            val = bfloat(kFp8E4M3Lut[src[size_t(r) * cols + c]] * scale[r]);
        }
        tile[ty + j][tx] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 32u; j += 8u) {
        uint out_r = tileCol + ty + j; // K dim
        uint out_c = tileRow + tx;     // N dim
        if (out_r < cols && out_c < rows) {
            dst[size_t(out_r) * rows + out_c] = tile[tx][ty + j];
        }
    }
}

// =============================================================================
// 2. Norms, Modulations, Bias, Activations (Vectorized BF16 I/O, FP32 accum)
// =============================================================================
static inline float safe_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

static inline float safe_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -40.0f, 40.0f)));
}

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
    if ((D & 3u) == 0u) {
        uint D4 = D >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        for (uint i = tid; i < D4; i += tcount) {
            float4 v = float4(xr4[i]);
            sum2 += dot(v, v);
        }
    } else {
        for (uint i = tid; i < D; i += tcount) {
            float v = float(xr[i]);
            sum2 += v * v;
        }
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

    if ((D & 3u) == 0u) {
        uint D4 = D >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        device bfloat4*       yr4 = (device bfloat4*)yr;
        device const float4*  w4  = (device const float4*)w;
        if (use_mod) {
            device const float4* m4 = (device const float4*)mod_scale;
            for (uint i = tid; i < D4; i += tcount) {
                yr4[i] = bfloat4(float4(xr4[i]) * inv * w4[i] * m4[i]);
            }
        } else {
            for (uint i = tid; i < D4; i += tcount) {
                yr4[i] = bfloat4(float4(xr4[i]) * inv * w4[i]);
            }
        }
    } else if (use_mod) {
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
    if ((D & 3u) == 0u) {
        uint D4 = D >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        for (uint i = tid; i < D4; i += tcount) {
            float4 v = float4(xr4[i]);
            sum2 += dot(v, v);
        }
    } else {
        for (uint i = tid; i < D; i += tcount) {
            float v = float(xr[i]);
            sum2 += v * v;
        }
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

    if ((D & 3u) == 0u) {
        uint D4 = D >> 2;
        device const bfloat4* xr4 = (device const bfloat4*)xr;
        device bfloat4*       hr4 = (device bfloat4*)hr;
        device const float4*  w4  = (device const float4*)w;
        device const float4*  g4  = (device const float4*)gate;
        for (uint i = tid; i < D4; i += tcount) {
            float4 normed = float4(xr4[i]) * inv * w4[i];
            hr4[i] = bfloat4(float4(hr4[i]) + g4[i] * normed);
        }
    } else {
        for (uint i = tid; i < D; i += tcount) {
            float normed = float(xr[i]) * inv * w[i];
            hr[i] = bfloat(float(hr[i]) + gate[i] * normed);
        }
    }
}

// Fused attention_norm2 gated residual add + ffn_norm1 modulated RMSNorm in one pass!
// Saves one full DRAM read/write pass over hBuf and one encoder barrier on every DiT layer.
kernel void rmsnorm_gated_add_and_norm_bf16(
    device bfloat*       h        [[buffer(0)]],
    device const bfloat* x        [[buffer(1)]],
    device const float*  w_add    [[buffer(2)]],
    device const float*  gate     [[buffer(3)]],
    device const float*  w_next   [[buffer(4)]],
    device const float*  mod_next [[buffer(5)]],
    device bfloat*       out_next [[buffer(6)]],
    constant uint&       D        [[buffer(7)]],
    constant float&      eps      [[buffer(8)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tid    [[thread_position_in_threadgroup]],
    uint tcount [[threads_per_threadgroup]])
{
    threadgroup float shared[32];
    uint D4 = D >> 2;
    device const bfloat4* xr4 = (device const bfloat4*)(x + size_t(row) * D);
    device bfloat4*       hr4 = (device bfloat4*)(h + size_t(row) * D);
    device bfloat4*       yr4 = (device bfloat4*)(out_next + size_t(row) * D);
    device const float4*  wa4 = (device const float4*)w_add;
    device const float4*  g4  = (device const float4*)gate;
    device const float4*  wn4 = (device const float4*)w_next;
    device const float4*  m4  = (device const float4*)mod_next;

    // Pass 1: RMS of x (projO)
    float sum2_x = 0.0f;
    for (uint i = tid; i < D4; i += tcount) {
        float4 v = float4(xr4[i]);
        sum2_x += dot(v, v);
    }
    sum2_x = simd_sum(sum2_x);
    if ((tid & 31u) == 0u) shared[tid >> 5] = sum2_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < (tcount >> 5)) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_x = shared[0];

    // Pass 2: Update h in-place + accumulate exact post-BF16 RMS of updated h
    float sum2_h = 0.0f;
    for (uint i = tid; i < D4; i += tcount) {
        float4 normed = float4(xr4[i]) * inv_x * wa4[i];
        bfloat4 hb = bfloat4(float4(hr4[i]) + g4[i] * normed);
        hr4[i] = hb;
        float4 hf = float4(hb);
        sum2_h += dot(hf, hf);
    }
    sum2_h = simd_sum(sum2_h);
    if ((tid & 31u) == 0u) shared[tid >> 5] = sum2_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < (tcount >> 5)) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_h = shared[0];

    // Pass 3: Write modulated ffn_norm1 output (hr4 hits L1 cache directly!)
    for (uint i = tid; i < D4; i += tcount) {
        yr4[i] = bfloat4(float4(hr4[i]) * inv_h * wn4[i] * m4[i]);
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

kernel void silu_mul_bf16(
    device const bfloat* w1  [[buffer(0)]],
    device const bfloat* w3  [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant uint&       N   [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint idx4 = gid * 4u;
    if (idx4 + 3u < N) {
        float4 a = float4(((device const bfloat4*)w1)[gid]);
        float4 b = float4(((device const bfloat4*)w3)[gid]);
        float4 y;
        y.x = safe_silu(a.x) * b.x;
        y.y = safe_silu(a.y) * b.y;
        y.z = safe_silu(a.z) * b.z;
        y.w = safe_silu(a.w) * b.w;
        ((device bfloat4*)out)[gid] = bfloat4(y);
    } else {
        for (uint k = 0u; k < 4u && idx4 + k < N; ++k) {
            float a = float(w1[idx4 + k]);
            float b = float(w3[idx4 + k]);
            out[idx4 + k] = bfloat(safe_silu(a) * b);
        }
    }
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
    K_out[dst_base + tid + halfD] = bfloat(k1 * c1 + k0 * s1);
    V_out[dst_base + tid]         = v_src[tid];
    V_out[dst_base + tid + halfD] = v_src[tid + halfD];
}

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
// 5. Flux2 KL AutoEncoder (VAE) Metal Kernels
//    FP32 GroupNorm/Residual/Bias + Hybrid FP16 Conv2d path for 2x VAE speed!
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

    float sum = 0.0f, sum2 = 0.0f;
    if ((HW & 3u) == 0u) {
        uint HW4 = HW >> 2;
        for (uint co = 0u; co < cpg; ++co) {
            device const float4* xc = (device const float4*)(x + size_t(c0 + co) * HW);
            for (uint i = tid; i < HW4; i += tcount) {
                float4 v = xc[i];
                sum  += v.x + v.y + v.z + v.w;
                sum2 += dot(v, v);
            }
        }
    } else {
        device const float* xg = x + size_t(c0) * HW;
        for (size_t i = tid; i < N; i += tcount) {
            float v = xg[i];
            sum  += v;
            sum2 += v * v;
        }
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

    if ((HW & 3u) == 0u) {
        uint HW4 = HW >> 2;
        for (uint co = 0u; co < cpg; ++co) {
            uint c = c0 + co;
            float wc = w[c] * inv;
            float bc = b[c] - mean * wc;
            device const float4* xc = (device const float4*)(x + size_t(c) * HW);
            device float4*       yc = (device float4*)(out + size_t(c) * HW);
            if (silu) {
                for (uint i = tid; i < HW4; i += tcount) {
                    float4 v = xc[i] * wc + bc;
                    v.x = safe_silu(v.x);
                    v.y = safe_silu(v.y);
                    v.z = safe_silu(v.z);
                    v.w = safe_silu(v.w);
                    yc[i] = v;
                }
            } else {
                for (uint i = tid; i < HW4; i += tcount) {
                    yc[i] = xc[i] * wc + bc;
                }
            }
        }
    } else {
        for (uint co = 0u; co < cpg; ++co) {
            uint c = c0 + co;
            float wc = w[c] * inv;
            float bc = b[c] - mean * wc;
            device const float* xc = x + size_t(c) * HW;
            device float*       yc = out + size_t(c) * HW;
            for (uint i = tid; i < HW; i += tcount) {
                float v = xc[i] * wc + bc;
                if (silu) v = safe_silu(v);
                yc[i] = v;
            }
        }
    }
}

kernel void f32_to_f16_buf(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint idx4 = gid * 4u;
    if (idx4 + 3u < N) {
        float4 v = ((device const float4*)src)[gid];
        ((device half4*)dst)[gid] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    } else {
        for (uint k = 0u; k < 4u && idx4 + k < N; ++k) {
            dst[idx4 + k] = half(clamp(src[idx4 + k], -65504.0f, 65504.0f));
        }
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

kernel void vae_im2col_strip_f16(
    device const float* x      [[buffer(0)]],
    device half*        col    [[buffer(1)]],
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
    col[size_t(kidx) * N + size_t(sy) * Wout + wo] = half(clamp(v, -65504.0f, 65504.0f));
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

kernel void vae_scatter_strip_f16_to_f32(
    device const half*  strip  [[buffer(0)]],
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
    float v = float(strip[sidx]) + bias[co];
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
