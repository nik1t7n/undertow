// uomni: bare-metal Metal 3 kernels for Qwen3-Omni-30B-A3B speech-to-speech.
// Sections: AuT audio encoder (aut_*), MoE decoder shared by Thinker and Talker (tk_*),
// CodePredictor (cp_*), Code2Wav vocoder (c2w_* and the unprefixed conv/norm helpers).
// Weights are MLX affine Q4 (group 64) with BF16 scales/biases, or plain BF16; activations are FP32.
#include <metal_stdlib>
using namespace metal;

static inline float bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

// Abramowitz & Stegun 7.1.26 (max error 1.5e-7), matches MLX nn.gelu (erf form)
static inline float exact_erf(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

static inline float exact_gelu(float v) { return 0.5f * v * (1.0f + exact_erf(v * 0.7071067811865475f)); }

// ============================== AuT audio encoder ==============================
// 1. Unpack BF16 -> FP32
kernel void aut_unpack_bf16(
    device const uint16_t* src [[buffer(0)]],
    device float*          dst [[buffer(1)]],
    constant uint32_t&     N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) dst[gid] = bf16_to_f32(src[gid]);
}

// 2. Conv2d im2col (3x3, stride=2, pad=1) on NHWC layout:
//    in [B, H_in, W_in, C_in] -> col [B * H_out * W_out, 9 * C_in]
//    Note: MLX Conv2d weight is [C_out, 3, 3, C_in] (row-major: kh, kw, c_in),
//    so flattening W to [C_out, 9 * C_in] matches col directly with ZERO transpose!
kernel void aut_im2col_3x3_s2(
    device const float* x     [[buffer(0)]],
    device float*       col   [[buffer(1)]],
    constant uint32_t&  B     [[buffer(2)]],
    constant uint32_t&  H_in  [[buffer(3)]],
    constant uint32_t&  W_in  [[buffer(4)]],
    constant uint32_t&  C_in  [[buffer(5)]],
    constant uint32_t&  H_out [[buffer(6)]],
    constant uint32_t&  W_out [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // x = k_idx (0..9*C_in-1), y = row (0..B*H_out*W_out-1)
) {
    uint col_w = 9u * C_in;
    uint rows = B * H_out * W_out;
    uint j = gid.x, row = gid.y;
    if (j >= col_w || row >= rows) return;

    uint c = j % C_in;
    uint kk = j / C_in;
    uint kh = kk / 3u;
    uint kw = kk - kh * 3u;

    uint hw = H_out * W_out;
    uint b  = row / hw;
    uint rem = row - b * hw;
    uint oh = rem / W_out;
    uint ow = rem - oh * W_out;

    int ih = (int)(oh * 2u + kh) - 1;
    int iw = (int)(ow * 2u + kw) - 1;
    float v = 0.0f;
    if (ih >= 0 && (uint)ih < H_in && iw >= 0 && (uint)iw < W_in) {
        v = x[(((b * H_in + (uint)ih) * W_in + (uint)iw) * C_in) + c];
    }
    col[row * col_w + j] = v;
}

// 3. Add BF16 bias + GELU in-place: y [M, C]
kernel void aut_bias_gelu(
    device float*          y [[buffer(0)]],
    device const uint16_t* b [[buffer(1)]],
    constant uint32_t&     M [[buffer(2)]],
    constant uint32_t&     C [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < C && gid.y < M) {
        uint idx = gid.y * C + gid.x;
        y[idx] = exact_gelu(y[idx] + bf16_to_f32(b[gid.x]));
    }
}

// 4. Add BF16 bias in-place: y [M, C]
kernel void aut_add_bias(
    device float*          y [[buffer(0)]],
    device const uint16_t* b [[buffer(1)]],
    constant uint32_t&     M [[buffer(2)]],
    constant uint32_t&     C [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < C && gid.y < M) {
        y[gid.y * C + gid.x] += bf16_to_f32(b[gid.x]);
    }
}

// 5. Rearrange [B, H=16, W, C=480] -> [B * W, C * H = 7680] matching transpose(0, 2, 3, 1).reshape(B, W, C*H)
kernel void aut_rearrange_conv_out(
    device const float* src [[buffer(0)]], // [B, H, W, C]
    device float*       dst [[buffer(1)]], // [B * W, C * H]
    constant uint32_t&  B   [[buffer(2)]],
    constant uint32_t&  H   [[buffer(3)]],
    constant uint32_t&  W   [[buffer(4)]],
    constant uint32_t&  C   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // x = c*H + h, y = b*W + w
) {
    uint D = C * H;
    uint BW = B * W;
    if (gid.x >= D || gid.y >= BW) return;
    uint c = gid.x / H;
    uint h = gid.x - c * H;
    uint b = gid.y / W;
    uint w = gid.y - b * W;
    dst[gid.y * D + gid.x] = src[(((b * H + h) * W + w) * C) + c];
}

// 6. LayerNorm (BF16 weight & bias, eps=1e-5): x [T, D] -> y [T, D]
kernel void aut_layer_norm(
    device const float*    x   [[buffer(0)]],
    device const uint16_t* w   [[buffer(1)]],
    device const uint16_t* b   [[buffer(2)]],
    device float*          y   [[buffer(3)]],
    constant uint32_t&     D   [[buffer(4)]],
    constant float&        eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8], sv[8];
    uint row = tgid;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) sum += x[row * D + i];
    sum = simd_sum(sum);
    if (lane == 0) sm[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += sm[s];
        sm[0] = tot / (float)D;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sm[0];
    float var = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float d = x[row * D + i] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) sv[simd_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += sv[s];
        sv[0] = rsqrt(tot / (float)D + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sv[0];
    for (uint i = tid; i < D; i += 256) {
        y[row * D + i] = (x[row * D + i] - mean) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
    }
}

// 7. Bidirectional Windowed Multi-Head Attention (H=20, Dh=64, window_size=104):
//    Q, K, V [T, H * Dh] -> O [T, H * Dh]
kernel void aut_window_attn(
    device const float*    Q       [[buffer(0)]],
    device const float*    K       [[buffer(1)]],
    device const float*    V       [[buffer(2)]],
    device float*          O       [[buffer(3)]],
    constant uint32_t&     T       [[buffer(4)]],
    constant uint32_t&     H       [[buffer(5)]],
    constant uint32_t&     Dh      [[buffer(6)]],
    constant uint32_t&     win_sz  [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // x = h, y = t
) {
    uint h = gid.x, t = gid.y;
    if (h >= H || t >= T) return;
    float scale = rsqrt((float)Dh);
    uint w_idx = t / win_sz;
    uint s0 = w_idx * win_sz;
    uint s1 = min(s0 + win_sz, T);
    uint q_off = (t * H + h) * Dh;

    float max_s = -1e30f;
    for (uint s = s0; s < s1; ++s) {
        uint k_off = (s * H + h) * Dh;
        float dotv = 0.0f;
        for (uint d = 0; d < Dh; ++d) dotv += Q[q_off + d] * K[k_off + d];
        max_s = max(max_s, dotv * scale);
    }
    float sum_e = 0.0f;
    float acc[64];
    for (uint d = 0; d < Dh; ++d) acc[d] = 0.0f;
    for (uint s = s0; s < s1; ++s) {
        uint k_off = (s * H + h) * Dh;
        float dotv = 0.0f;
        for (uint d = 0; d < Dh; ++d) dotv += Q[q_off + d] * K[k_off + d];
        float w = exp(dotv * scale - max_s);
        sum_e += w;
        for (uint d = 0; d < Dh; ++d) acc[d] += w * V[k_off + d];
    }
    float inv = 1.0f / sum_e;
    for (uint d = 0; d < Dh; ++d) O[q_off + d] = acc[d] * inv;
}

// 8. Residual add: a[i] += b[i]
kernel void aut_add_inplace(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint32_t&  N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) a[gid] += b[gid];
}

// ============================== MoE decoder (Thinker + Talker) ==============================
// 1. RMSNorm [D] with BF16 weight
kernel void tk_rmsnorm_f32(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device float*        y   [[buffer(2)]],
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    threadgroup float sh[256];
    float s = 0.0f;
    for (uint i = tid; i < D; i += tg) { float v = x[i]; s += v * v; }
    sh[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / float(D) + eps);
    for (uint i = tid; i < D; i += tg) y[i] = x[i] * inv * bf16_to_f32(w[i]);
}

// 2. MLX Q4 affine (group_size=64, BF16 scales/biases) matvec: y[M] = W[M, K] @ x[K]
// 2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG (handles arbitrary M, including M=1 for shared_expert_gate!)
kernel void tk_q4_matvec_f32(
    device const uint*   W [[buffer(0)]], // [M, K/8]
    device const ushort* S [[buffer(1)]], // [M, K/64] BF16
    device const ushort* B [[buffer(2)]], // [M, K/64] BF16
    device const float*  x [[buffer(3)]], // [K]
    device float*        y [[buffer(4)]], // [M]
    constant uint&       M [[buffer(5)]],
    constant uint&       K [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid.x * 4 + simd_id) * 2;
    if (r0 >= M) return;
    uint r1 = min(r0 + 1, M - 1);
    uint ng = K / 64;
    uint ws = K / 8;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = lane; g < ng; g += 32) {
        float s0 = bf16_to_f32(S[r0 * ng + g]), b0 = bf16_to_f32(B[r0 * ng + g]);
        float s1 = bf16_to_f32(S[r1 * ng + g]), b1 = bf16_to_f32(B[r1 * ng + g]);
        float g0 = 0.0f, g1 = 0.0f, xs = 0.0f;
        uint wbase0 = r0 * ws + g * 8;
        uint wbase1 = r1 * ws + g * 8;
        uint xbase  = g * 64;
        for (uint c = 0; c < 8; ++c) {
            uint u0 = W[wbase0 + c];
            uint u1 = W[wbase1 + c];
            for (uint j = 0; j < 8; ++j) {
                float xv = x[xbase + c * 8 + j];
                xs += xv;
                g0 += xv * float((u0 >> (j * 4)) & 0xFu);
                g1 += xv * float((u1 >> (j * 4)) & 0xFu);
            }
        }
        a0 += g0 * s0 + xs * b0;
        a1 += g1 * s1 + xs * b1;
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        y[r0] = a0;
        if (r0 + 1 < M) y[r1] = a1;
    }
}

// 3. Fused Q/K RMSNorm + split-half RoPE (theta 1e6) + KV cache write. head_dim = 128.
// Grid: nQ + nKV threadgroups x 128 threads. For audio + text input all three MRoPE axes equal the
// sequence position, so interleaved MRoPE reduces to plain split-half RoPE.
kernel void tk_qknorm_rope_kv(
    device float*        Q      [[buffer(0)]], // [nQ, 128]
    device float*        K      [[buffer(1)]], // [nKV, 128]
    device const float*  V      [[buffer(2)]], // [nKV, 128]
    device const ushort* q_nw   [[buffer(3)]], // [128]
    device const ushort* k_nw   [[buffer(4)]], // [128]
    device float*        kCache [[buffer(5)]], // [max_pos, nKV, 128]
    device float*        vCache [[buffer(6)]], // [max_pos, nKV, 128]
    constant uint&       pos    [[buffer(7)]],
    constant float&      eps    [[buffer(8)]],
    constant uint&       nQ     [[buffer(9)]],
    constant uint&       nKV    [[buffer(10)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh[128];
    bool is_q = (h < nQ);
    uint hh = is_q ? h : (h - nQ);
    device float* vec = is_q ? (Q + hh * 128) : (K + hh * 128);
    device const ushort* nw = is_q ? q_nw : k_nw;

    float v = vec[tid];
    sh[tid] = v * v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 64; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / 128.0f + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = v * inv * bf16_to_f32(nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pair = (tid < 64) ? tid : (tid - 64);
    float freq = float(pos) / pow(1000000.0f, float(pair * 2) / 128.0f);
    float c = cos(freq), s = sin(freq);
    float x1 = sh[pair], x2 = sh[pair + 64];
    float rot = (tid < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    if (is_q) {
        vec[tid] = rot;
    } else {
        kCache[(pos * nKV + hh) * 128 + tid] = rot;
        vCache[(pos * nKV + hh) * 128 + tid] = V[hh * 128 + tid];
    }
}

// 4. Online-softmax GQA attention for one query token, any seqLen. Grid: nQ threadgroups x 128 threads.
kernel void tk_gqa_attn_f32(
    device const float* Q      [[buffer(0)]], // [nQ, 128]
    device const float* kCache [[buffer(1)]], // [max_pos, nKV, 128]
    device const float* vCache [[buffer(2)]], // [max_pos, nKV, 128]
    device float*       O      [[buffer(3)]], // [nQ, 128]
    constant uint&      seqLen [[buffer(4)]],
    constant uint&      nQ     [[buffer(5)]],
    constant uint&      nKV    [[buffer(6)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float red[128];
    threadgroup float sc_bcast;
    uint kvh = qh / (nQ / nKV);
    float qv = Q[qh * 128 + tid];
    float scale = 1.0f / sqrt(128.0f);

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint t = 0; t < seqLen; ++t) {
        float kv = kCache[(t * nKV + kvh) * 128 + tid];
        red[tid] = qv * kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 64; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) sc_bcast = red[0] * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = sc_bcast;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m, sc);
        float alpha = exp(m - m_new);
        float p = exp(sc - m_new);
        acc = acc * alpha + p * vCache[(t * nKV + kvh) * 128 + tid];
        l = l * alpha + p;
        m = m_new;
    }
    O[qh * 128 + tid] = acc / l;
}

// 5. Router softmax + top-k (norm_topk_prob) over nE <= 256 logits -> k ids + k renormalized weights.
kernel void tk_router_topk_f32(
    device const float* logits [[buffer(0)]], // [nE]
    device int*         ids    [[buffer(1)]], // [k]
    device float*       wts    [[buffer(2)]], // [k]
    constant uint&      nE     [[buffer(3)]],
    constant uint&      k      [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float probs[256];
    if (tid < nE) probs[tid] = logits[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -1e30f;
        for (uint i = 0; i < nE; ++i) mx = max(mx, probs[i]);
        float sm = 0.0f;
        for (uint i = 0; i < nE; ++i) { probs[i] = exp(probs[i] - mx); sm += probs[i]; }
        for (uint i = 0; i < nE; ++i) probs[i] /= sm;
        float psum = 0.0f;
        for (uint j = 0; j < k; ++j) {
            int bi = 0;
            float bv = -1.0f;
            for (uint i = 0; i < nE; ++i) if (probs[i] > bv) { bv = probs[i]; bi = int(i); }
            ids[j] = bi;
            wts[j] = bv;
            psum += bv;
            probs[bi] = -2.0f;
        }
        for (uint j = 0; j < k; ++j) wts[j] /= psum;
    }
}

// 5b. y += bf16 bias; optional SiLU after the add (Talker text/hidden projection MLPs)
kernel void tk_add_bias_act_f32(device float* y [[buffer(0)]], device const ushort* b [[buffer(1)]], constant uint& N [[buffer(2)]], constant uint& act [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < N) { float v = y[i] + bf16_to_f32(b[i]); y[i] = act ? v / (1.0f + exp(-v)) : v; }
}

// 6. Scaled residual add: y[i] += scale * x[i] (and sigmoid-gated shared expert add)
kernel void tk_silu_mul_f32(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]], constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < N) { float g = gate[i]; gate[i] = (g / (1.0f + exp(-g))) * up[i]; }
}

kernel void tk_add_inplace_f32(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < N) a[i] += b[i];
}

kernel void tk_add_scaled_f32(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant float& s [[buffer(2)]], constant uint& N [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < N) a[i] += s * b[i];
}

kernel void tk_add_sigmoid_gated_f32(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* gate_logit [[buffer(2)]], constant uint& N [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < N) {
        float g = 1.0f / (1.0f + exp(-gate_logit[0]));
        a[i] += g * b[i];
    }
}

// ============================== CodePredictor ==============================
// 1. RMSNorm [D] with BF16 weight
kernel void cp_rmsnorm_f32(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device float*        y   [[buffer(2)]],
    constant uint&       D   [[buffer(3)]],
    constant float&      eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    threadgroup float sh[256];
    float s = 0.0f;
    for (uint i = tid; i < D; i += tg) { float v = x[i]; s += v * v; }
    sh[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tg >> 1; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / float(D) + eps);
    for (uint i = tid; i < D; i += tg) y[i] = x[i] * inv * bf16_to_f32(w[i]);
}

// 2. Fast BF16 matvec (2 rows per simdgroup, 4 simdgroups/TG = 8 rows/TG, vectorized ushort4)
kernel void cp_bf16_matvec_f32(
    device const ushort4* W [[buffer(0)]],
    device const float4*  x [[buffer(1)]],
    device float*         y [[buffer(2)]],
    constant uint&        M [[buffer(3)]],
    constant uint&        K [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tgid.x * 4 + simd_id) * 2;
    if (r0 >= M) return;
    uint r1 = min(r0 + 1, M - 1);
    uint k4 = K >> 2;
    float a0 = 0.0f, a1 = 0.0f;
    device const ushort4* w0 = W + (size_t)r0 * k4;
    device const ushort4* w1 = W + (size_t)r1 * k4;
    for (uint i = lane; i < k4; i += 32) {
        float4 xv = x[i];
        ushort4 u0 = w0[i];
        ushort4 u1 = w1[i];
        float4 f0 = float4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w));
        float4 f1 = float4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w));
        a0 += dot(f0, xv);
        a1 += dot(f1, xv);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        y[r0] = a0;
        if (r0 + 1 < M) y[r1] = a1;
    }
}

// 3. Fused Q/K RMSNorm (head_dim=128) + Split-Half RoPE (theta=1e6) + KV Cache Write
// Grid: (nQ + nKV) threadgroups x 128 threads (1 TG per head!)
kernel void cp_qknorm_rope_kv(
    device float*        Q      [[buffer(0)]], // [16, 128]
    device float*        K      [[buffer(1)]], // [8, 128]
    device const float*  V      [[buffer(2)]], // [8, 128]
    device const ushort* q_nw   [[buffer(3)]], // [128]
    device const ushort* k_nw   [[buffer(4)]], // [128]
    device float*        kCache [[buffer(5)]], // [max_pos, 8, 128]
    device float*        vCache [[buffer(6)]], // [max_pos, 8, 128]
    constant uint&       pos    [[buffer(7)]],
    constant float&      eps    [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]] // 0..127
) {
    threadgroup float sh[128];
    bool is_q = (h < 16);
    uint hh = is_q ? h : (h - 16);
    device float* vec = is_q ? (Q + hh * 128) : (K + hh * 128);
    device const ushort* nw = is_q ? q_nw : k_nw;

    float v = vec[tid];
    sh[tid] = v * v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 64; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(sh[0] / 128.0f + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup); // every thread reads sh[0] before thread 0 overwrites it
    float normed = v * inv * bf16_to_f32(nw[tid]);
    sh[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Split-half RoPE: pair (i, i+64) for i in 0..63
    uint half_d = 64;
    uint pair = (tid < half_d) ? tid : (tid - half_d);
    float freq = float(pos) / pow(1000000.0f, float(pair * 2) / 128.0f);
    float c = cos(freq), s = sin(freq);
    float x1 = sh[pair];
    float x2 = sh[pair + half_d];
    float rot = (tid < half_d) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    if (is_q) {
        vec[tid] = rot;
    } else {
        kCache[(pos * 8 + hh) * 128 + tid] = rot;
        vCache[(pos * 8 + hh) * 128 + tid] = V[hh * 128 + tid];
    }
}

// 4. Single-query GQA Attention (16 Q heads, 8 KV heads -> 2 Q per KV, seq_len = pos+1 <= 16)
// Grid: 16 threadgroups x 128 threads (1 TG per Q head, 1 thread per head_dim element!)
kernel void cp_gqa_attn_f32(
    device const float* Q      [[buffer(0)]], // [16, 128]
    device const float* kCache [[buffer(1)]], // [max_pos, 8, 128]
    device const float* vCache [[buffer(2)]], // [max_pos, 8, 128]
    device float*       O      [[buffer(3)]], // [16, 128]
    constant uint&      seqLen [[buffer(4)]],
    uint qh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]] // 0..127
) {
    threadgroup float red[128];
    threadgroup float scores[32];
    uint kvh = qh >> 1;
    float qv = Q[qh * 128 + tid];
    float scale = 1.0f / sqrt(128.0f);

    float max_s = -1e30f;
    for (uint t = 0; t < seqLen; ++t) {
        float kv = kCache[(t * 8 + kvh) * 128 + tid];
        red[tid] = qv * kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 64; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            float sc = red[0] * scale;
            scores[t] = sc;
            if (sc > max_s) max_s = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum_e = 0.0f;
        for (uint t = 0; t < seqLen; ++t) {
            float e = exp(scores[t] - max_s);
            scores[t] = e;
            sum_e += e;
        }
        float inv_s = 1.0f / sum_e;
        for (uint t = 0; t < seqLen; ++t) scores[t] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint t = 0; t < seqLen; ++t) {
        acc += scores[t] * vCache[(t * 8 + kvh) * 128 + tid];
    }
    O[qh * 128 + tid] = acc;
}

// 5. Residual add + SwiGLU helpers
kernel void cp_add_inplace_f32(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < N) a[i] += b[i];
}

kernel void cp_silu_mul_f32(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]], constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < N) {
        float g = gate[i];
        gate[i] = (g / (1.0f + exp(-g))) * up[i];
    }
}

// 6. GPU Argmax over logits [V=2048] -> writes token id into out_codes[slot]
kernel void cp_argmax_f32(
    device const float* logits    [[buffer(0)]],
    device int*         out_codes [[buffer(1)]],
    constant uint&      V         [[buffer(2)]],
    constant uint&      slot      [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    threadgroup float bv[256];
    threadgroup int   bi[256];
    float mv = -1e30f;
    int   mi = 0;
    for (uint i = tid; i < V; i += tg) {
        float v = logits[i];
        if (v > mv) { mv = v; mi = int(i); }
    }
    bv[tid] = mv; bi[tid] = mi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tg >> 1; st > 0; st >>= 1) {
        if (tid < st && bv[tid + st] > bv[tid]) {
            bv[tid] = bv[tid + st];
            bi[tid] = bi[tid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_codes[slot] = bi[0];
}

// 7. GPU Embedding lookup (BF16 [2048, 1024]) using token id stored in out_codes[slot], AND accumulate into sum_emb
kernel void cp_embed_and_accum_bf16(
    device const ushort* embTable  [[buffer(0)]],
    device const int*    out_codes [[buffer(1)]],
    device float*        dst_x     [[buffer(2)]],
    device float*        sum_emb   [[buffer(3)]],
    constant uint&       slot      [[buffer(4)]],
    constant uint&       D         [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < D) {
        int tok = out_codes[slot];
        float v = bf16_to_f32(embTable[(size_t)tok * D + i]);
        dst_x[i] = v;
        sum_emb[i] += v;
    }
}

// ============================== Code2Wav vocoder ==============================
// 1. Code embedding lookup: codes [16, T] -> mean over 16 Q4 (gs=64) rows -> out [T, 1024]
kernel void c2w_code_embed_q4(
    device const int32_t*  codes  [[buffer(0)]], // [16 * T], row-major [q][t]
    device const uint32_t* W      [[buffer(1)]], // [32768, 128] packed 8x4-bit
    device const uint16_t* scales [[buffer(2)]], // [32768, 16] bf16
    device const uint16_t* biases [[buffer(3)]], // [32768, 16] bf16
    device float*          out    [[buffer(4)]], // [T, 1024]
    constant uint32_t&     T      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // x = d (0..1023), y = t (0..T-1)
) {
    uint d = gid.x, t = gid.y;
    if (d >= 1024 || t >= T) return;
    uint g = d >> 6;          // d / 64 (0..15)
    uint w_col = d >> 3;      // d / 8  (0..127)
    uint shift = (d & 7u) * 4u;
    float sum = 0.0f;
    for (uint q = 0; q < 16; ++q) {
        uint row = (uint)codes[q * T + t] + q * 2048u;
        uint word = W[row * 128u + w_col];
        float qv = (float)((word >> shift) & 0xFu);
        float sc = bf16_to_f32(scales[row * 16u + g]);
        float bi = bf16_to_f32(biases[row * 16u + g]);
        sum += qv * sc + bi;
    }
    out[t * 1024u + d] = sum * (1.0f / 16.0f);
}

// 2. RMSNorm (BF16 weight): x [T, D] -> y [T, D]
kernel void rms_norm_f32(
    device const float*    x   [[buffer(0)]],
    device const uint16_t* w   [[buffer(1)]],
    device float*          y   [[buffer(2)]],
    constant uint32_t&     D   [[buffer(3)]],
    constant float&        eps [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[8];
    uint row = tgid;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float v = x[row * D + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) smem[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += smem[s];
        smem[0] = rsqrt(tot / (float)D + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem[0];
    for (uint i = tid; i < D; i += 256) {
        y[row * D + i] = x[row * D + i] * inv * bf16_to_f32(w[i]);
    }
}

// 3. LayerNorm (BF16 weight & bias): x [T, D] -> y [T, D]
kernel void layer_norm_f32(
    device const float*    x   [[buffer(0)]],
    device const uint16_t* w   [[buffer(1)]],
    device const uint16_t* b   [[buffer(2)]],
    device float*          y   [[buffer(3)]],
    constant uint32_t&     D   [[buffer(4)]],
    constant float&        eps [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smem_m[8];
    threadgroup float smem_v[8];
    uint row = tgid;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += 256) sum += x[row * D + i];
    sum = simd_sum(sum);
    if (lane == 0) smem_m[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += smem_m[s];
        smem_m[0] = tot / (float)D;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem_m[0];
    float var = 0.0f;
    for (uint i = tid; i < D; i += 256) {
        float d = x[row * D + i] - mean;
        var += d * d;
    }
    var = simd_sum(var);
    if (lane == 0) smem_v[simd_id] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < 8; ++s) tot += smem_v[s];
        smem_v[0] = rsqrt(tot / (float)D + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = smem_v[0];
    for (uint i = tid; i < D; i += 256) {
        y[row * D + i] = (x[row * D + i] - mean) * inv * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
    }
}

// 4. Q4 (gs=64) dequantize to FP32 matrix [M, K] so MPSMatrixMultiplication runs at 10+ TFLOPS!
kernel void dequant_q4_to_f32(
    device const uint32_t* W      [[buffer(0)]], // [M, K/8]
    device const uint16_t* scales [[buffer(1)]], // [M, K/64] bf16
    device const uint16_t* biases [[buffer(2)]], // [M, K/64] bf16
    device float*          out    [[buffer(3)]], // [M, K]
    constant uint32_t&     M      [[buffer(4)]],
    constant uint32_t&     K      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // x = k/8, y = m
) {
    uint w_col = gid.x, m = gid.y;
    uint k_words = K >> 3;
    if (w_col >= k_words || m >= M) return;
    uint g = w_col >> 3; // 8 words = 64 elems
    uint n_groups = K >> 6;
    float sc = bf16_to_f32(scales[m * n_groups + g]);
    float bi = bf16_to_f32(biases[m * n_groups + g]);
    uint word = W[m * k_words + w_col];
    uint base = m * K + w_col * 8u;
    for (uint j = 0; j < 8; ++j) {
        out[base + j] = (float)((word >> (j * 4u)) & 0xFu) * sc + bi;
    }
}

// 5. BF16 to FP32 unpack (for Conv1d / ConvTranspose1d weights)
kernel void unpack_bf16_to_f32(
    device const uint16_t* src [[buffer(0)]],
    device float*          dst [[buffer(1)]],
    constant uint32_t&     N   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) dst[gid] = bf16_to_f32(src[gid]);
}

// 6. Add BF16 bias [C] to [T, C] in-place
kernel void add_bias_bf16_f32(
    device float*          y [[buffer(0)]],
    device const uint16_t* b [[buffer(1)]],
    constant uint32_t&     T [[buffer(2)]],
    constant uint32_t&     C [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < C && gid.y < T) {
        y[gid.y * C + gid.x] += bf16_to_f32(b[gid.x]);
    }
}

// 7. RoPE (rotate_half) on Q/K [T, H * Dh] in-place, theta=10000
kernel void rope_c2w_f32(
    device float*      qk    [[buffer(0)]],
    constant uint32_t& T     [[buffer(1)]],
    constant uint32_t& H     [[buffer(2)]],
    constant uint32_t& Dh    [[buffer(3)]],
    constant float&    theta [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]] // x = i (0..Dh/2-1), y = h (0..H-1), z = t (0..T-1)
) {
    uint half_d = Dh >> 1;
    uint i = gid.x, h = gid.y, t = gid.z;
    if (i >= half_d || h >= H || t >= T) return;
    float freq = (float)t * pow(theta, -2.0f * (float)i / (float)Dh);
    float c = cos(freq), s = sin(freq);
    uint base = (t * H + h) * Dh;
    float x0 = qk[base + i];
    float x1 = qk[base + i + half_d];
    qk[base + i]          = x0 * c - x1 * s;
    qk[base + i + half_d] = x1 * c + x0 * s;
}

// 8. Causal Sliding-Window Attention for Code2Wav pre_transformer (T <= 128, H=16, Dh=64)
kernel void c2w_attn_f32(
    device const float* Q   [[buffer(0)]], // [T, H, Dh]
    device const float* K   [[buffer(1)]], // [T, H, Dh]
    device const float* V   [[buffer(2)]], // [T, H, Dh]
    device float*       O   [[buffer(3)]], // [T, H, Dh]
    constant uint32_t&  T   [[buffer(4)]],
    constant uint32_t&  H   [[buffer(5)]],
    constant uint32_t&  Dh  [[buffer(6)]],
    constant uint32_t&  win [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // x = h, y = t
) {
    uint h = gid.x, t = gid.y;
    if (h >= H || t >= T) return;
    float scale = rsqrt((float)Dh);
    uint s_start = (t + 1 > win) ? (t + 1 - win) : 0;
    uint q_off = (t * H + h) * Dh;

    float max_s = -1e30f;
    for (uint s = s_start; s <= t; ++s) {
        uint k_off = (s * H + h) * Dh;
        float dotv = 0.0f;
        for (uint d = 0; d < Dh; ++d) dotv += Q[q_off + d] * K[k_off + d];
        max_s = max(max_s, dotv * scale);
    }
    float sum_e = 0.0f;
    float acc[64];
    for (uint d = 0; d < Dh; ++d) acc[d] = 0.0f;
    for (uint s = s_start; s <= t; ++s) {
        uint k_off = (s * H + h) * Dh;
        float dotv = 0.0f;
        for (uint d = 0; d < Dh; ++d) dotv += Q[q_off + d] * K[k_off + d];
        float w = exp(dotv * scale - max_s);
        sum_e += w;
        for (uint d = 0; d < Dh; ++d) acc[d] += w * V[k_off + d];
    }
    float inv = 1.0f / sum_e;
    for (uint d = 0; d < Dh; ++d) O[q_off + d] = acc[d] * inv;
}

// 9. Residual + LayerScale (BF16 scale [D]): res[t,d] += x[t,d] * scale[d]
kernel void add_layerscale_bf16_f32(
    device float*          res   [[buffer(0)]],
    device const float*    x     [[buffer(1)]],
    device const uint16_t* scale [[buffer(2)]],
    constant uint32_t&     T     [[buffer(3)]],
    constant uint32_t&     D     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x < D && gid.y < T) {
        uint idx = gid.y * D + gid.x;
        res[idx] += x[idx] * bf16_to_f32(scale[gid.x]);
    }
}

// 10. SiLU(gate) * up
kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant uint32_t&  N    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        float g = gate[gid];
        float s = g / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
        out[gid] = s * up[gid];
    }
}



kernel void gelu_inplace_f32(
    device float*      x [[buffer(0)]],
    constant uint32_t& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        float v = x[gid];
        x[gid] = 0.5f * v * (1.0f + exact_erf(v * 0.7071067811865475f));
    }
}

// 12. Depthwise Causal Conv1d (K=7, dilation=1, groups=C): x [T, C] -> y [T, C]
//     weight [C, 7] bf16, bias [C] bf16
kernel void dw_causal_conv1d_k7_f32(
    device const float*    x [[buffer(0)]],
    device const uint16_t* w [[buffer(1)]],
    device const uint16_t* b [[buffer(2)]],
    device float*          y [[buffer(3)]],
    constant uint32_t&     T [[buffer(4)]],
    constant uint32_t&     C [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]] // x = c, y = t
) {
    uint c = gid.x, t = gid.y;
    if (c >= C || t >= T) return;
    float acc = bf16_to_f32(b[c]);
    for (int k = 0; k < 7; ++k) {
        int ti = (int)t - (6 - k);
        if (ti >= 0) acc += x[(uint)ti * C + c] * bf16_to_f32(w[c * 7u + (uint)k]);
    }
    y[t * C + c] = acc;
}

// 13. SnakeBeta: x [T, C] -> y [T, C] (alpha, beta are bf16 [C])
kernel void snake_beta_f32(
    device const float*    x     [[buffer(0)]],
    device const uint16_t* alpha [[buffer(1)]],
    device const uint16_t* beta  [[buffer(2)]],
    device float*          y     [[buffer(3)]],
    constant uint32_t&     T     [[buffer(4)]],
    constant uint32_t&     C     [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= C || t >= T) return;
    float v = x[t * C + c];
    float a = exp(bf16_to_f32(alpha[c]));
    float b = exp(bf16_to_f32(beta[c]));
    float s = sin(v * a);
    y[t * C + c] = v + (s * s) / (b + 1e-9f);
}

// 14. Causal Conv1d im2col strip builder:
//     x [T_total, C_in] -> col [T_strip, K * C_in] for output t in [t0, t0 + T_strip)
//     Causal left pad = (K - 1) * dilation: sample index ti = t - (K - 1 - k) * dilation
kernel void im2col_causal_1d_f32(
    device const float* x       [[buffer(0)]],
    device float*       col     [[buffer(1)]],
    constant uint32_t&  T_total [[buffer(2)]],
    constant uint32_t&  C_in    [[buffer(3)]],
    constant uint32_t&  K       [[buffer(4)]],
    constant uint32_t&  dil     [[buffer(5)]],
    constant uint32_t&  t0      [[buffer(6)]],
    constant uint32_t&  T_strip [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // x = k * C_in + c, y = ts (0..T_strip-1)
) {
    uint col_w = K * C_in;
    uint j = gid.x, ts = gid.y;
    if (j >= col_w || ts >= T_strip) return;
    uint k = j / C_in;
    uint c = j - k * C_in;
    int t_out = (int)(t0 + ts);
    int ti = t_out - (int)((K - 1u - k) * dil);
    col[ts * col_w + j] = (ti >= 0 && (uint)ti < T_total) ? x[(uint)ti * C_in + c] : 0.0f;
}

// 15. CausalTransConvNet overlap-add gather:
//     GEMM produced G [T_in, C_out * K] where G[t_in, c_out * K + k] = dot(x[t_in], W[c_out, k, :])
//     Output y [T_in * S, C_out] (right_pad = K - S truncated):
//     y[t_out, c_out] = bias[c_out] + sum_{k: t_out >= k && (t_out - k) % S == 0} G[(t_out - k)/S, c_out * K + k]
kernel void transconv1d_gather_f32(
    device const float*    G     [[buffer(0)]], // [T_in, C_out * K]
    device const uint16_t* bias  [[buffer(1)]], // [C_out] bf16
    device float*          y     [[buffer(2)]], // [T_out, C_out]
    constant uint32_t&     T_in  [[buffer(3)]],
    constant uint32_t&     C_out [[buffer(4)]],
    constant uint32_t&     K     [[buffer(5)]],
    constant uint32_t&     S     [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]] // x = c_out, y = t_out (0..T_in*S - 1)
) {
    uint c = gid.x, t_out = gid.y;
    uint T_out = T_in * S;
    if (c >= C_out || t_out >= T_out) return;
    float acc = bf16_to_f32(bias[c]);
    // For k = t_out % S, t_out % S + S, ... < K
    uint rem = t_out % S;
    for (uint k = rem; k < K; k += S) {
        if (t_out >= k) {
            uint t_in = (t_out - k) / S;
            if (t_in < T_in) {
                acc += G[(t_in * C_out + c) * K + k];
            }
        }
    }
    y[t_out * C_out + c] = acc;
}

// 16. Residual add in-place: a[i] += b[i]
kernel void add_inplace_f32(
    device float*       a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint32_t&  N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) a[gid] += b[gid];
}

// 17. Clamp [-1, 1]
kernel void clamp_wav_f32(
    device float*      x [[buffer(0)]],
    constant uint32_t& N [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) x[gid] = clamp(x[gid], -1.0f, 1.0f);
}
