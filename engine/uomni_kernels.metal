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
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    threadgroup float sh[256];
    x += (size_t)row * D;
    y += (size_t)row * D;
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

// 2. MLX affine Q4 / Q8 (group_size=64, BF16 scales/biases) matvec: y[M] = W[M, K] @ x[K]
// 2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG (handles arbitrary M, including M=1 for shared_expert_gate!)
// BITS 8 serves the Talker tensors packed at 8 bits (its EOS head and small dense layers, see D21).
template <uint BITS>
kernel void tk_qx_matvec_f32(
    device const uint*   W [[buffer(0)]], // [M, K * BITS / 32]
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
    constexpr uint VPW = 32 / BITS, WPG = 64 / VPW, MASK = (1u << BITS) - 1u;
    uint r0 = (tgid.x * 4 + simd_id) * 2;
    if (r0 >= M) return;
    uint r1 = min(r0 + 1, M - 1);
    uint ng = K / 64;
    uint ws = K / VPW;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = lane; g < ng; g += 32) {
        float s0 = bf16_to_f32(S[r0 * ng + g]), b0 = bf16_to_f32(B[r0 * ng + g]);
        float s1 = bf16_to_f32(S[r1 * ng + g]), b1 = bf16_to_f32(B[r1 * ng + g]);
        float g0 = 0.0f, g1 = 0.0f, xs = 0.0f;
        uint wbase0 = r0 * ws + g * WPG;
        uint wbase1 = r1 * ws + g * WPG;
        uint xbase  = g * 64;
        for (uint c = 0; c < WPG; ++c) {
            uint u0 = W[wbase0 + c];
            uint u1 = W[wbase1 + c];
            for (uint j = 0; j < VPW; ++j) {
                float xv = x[xbase + c * VPW + j];
                xs += xv;
                g0 += xv * float((u0 >> (j * BITS)) & MASK);
                g1 += xv * float((u1 >> (j * BITS)) & MASK);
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
#define QX_MATVEC_ARGS device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], \
    device const ushort* B [[buffer(2)]], device const float* x [[buffer(3)]], device float* y [[buffer(4)]], \
    constant uint& M [[buffer(5)]], constant uint& K [[buffer(6)]], uint3 tgid [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template [[host_name("tk_q4_matvec_f32")]] kernel void tk_qx_matvec_f32<4>(QX_MATVEC_ARGS);
template [[host_name("tk_q8_matvec_f32")]] kernel void tk_qx_matvec_f32<8>(QX_MATVEC_ARGS);

// 3. Fused Q/K RMSNorm + split-half RoPE (theta 1e6) + KV cache write. head_dim = 128.
// Grid: (nQ + nKV, T) threadgroups x 128 threads. For audio + text input all three MRoPE axes equal the
// sequence position, so interleaved MRoPE reduces to plain split-half RoPE.
kernel void tk_qknorm_rope_kv(
    device float*        Q      [[buffer(0)]], // [nQ, 128]
    device float*        K      [[buffer(1)]], // [nKV, 128]
    device const float*  V      [[buffer(2)]], // [nKV, 128]
    device const ushort* q_nw   [[buffer(3)]], // [128]
    device const ushort* k_nw   [[buffer(4)]], // [128]
    device float*        kCache [[buffer(5)]], // [max_pos, nKV, 128]
    device float*        vCache [[buffer(6)]], // [max_pos, nKV, 128]
    constant uint&       pos0   [[buffer(7)]],
    constant float&      eps    [[buffer(8)]],
    constant uint&       nQ     [[buffer(9)]],
    constant uint&       nKV    [[buffer(10)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh[128];
    uint h = tg2.x, t = tg2.y, pos = pos0 + t;  // row t of a T-row block at positions pos0..pos0+T-1
    Q += (size_t)t * nQ * 128;
    K += (size_t)t * nKV * 128;
    V += (size_t)t * nKV * 128;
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

// 4. Causal GQA attention for T query rows at positions pos0..pos0+T-1 (T = 1 in decode).
// Grid: (nQ, T) threadgroups x 128 threads = 4 simdgroups; each simdgroup walks every 4th key with an online
// softmax (lane holds 4 of the 128 dims), then the 4 partial states merge through threadgroup memory.
kernel void tk_attn_rows_f32(
    device const float* Q      [[buffer(0)]], // [T, nQ, 128]
    device const float* kCache [[buffer(1)]], // [max_pos, nKV, 128]
    device const float* vCache [[buffer(2)]], // [max_pos, nKV, 128]
    device float*       O      [[buffer(3)]], // [T, nQ, 128]
    constant uint&      pos0   [[buffer(4)]],
    constant uint&      nQ     [[buffer(5)]],
    constant uint&      nKV    [[buffer(6)]],
    uint2 tg2 [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[4], sl[4];
    threadgroup float4 sacc[4][32];
    uint qh = tg2.x, t = tg2.y, seqLen = pos0 + t + 1, kvh = qh / (nQ / nKV);
    float4 q = ((device const float4*)(Q + ((size_t)t * nQ + qh) * 128))[lane] * (1.0f / sqrt(128.0f));
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (uint j = sg; j < seqLen; j += 4) {
        size_t off = ((size_t)j * nKV + kvh) * 128;
        float sc = simd_sum(dot(q, ((device const float4*)(kCache + off))[lane]));
        float m_new = max(m, sc);
        float alpha = exp(m - m_new), p = exp(sc - m_new);
        acc = acc * alpha + p * ((device const float4*)(vCache + off))[lane];
        l = l * alpha + p;
        m = m_new;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float L = 0.0f;
        float4 A = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            if (sl[i] == 0.0f) continue;
            float f = exp(sm[i] - M);
            L += sl[i] * f;
            A += sacc[i][lane] * f;
        }
        ((device float4*)(O + ((size_t)t * nQ + qh) * 128))[lane] = A / L;
    }
}

// 5. Router softmax + top-k (norm_topk_prob) over nE <= 256 logits, one row per threadgroup (T rows).
// Threadgroup = nE threads; ties go to the lowest expert index, like a first-max serial scan.
kernel void tk_router_topk_f32(
    device const float* logits [[buffer(0)]], // [T, nE]
    device int*         ids    [[buffer(1)]], // [T, k]
    device float*       wts    [[buffer(2)]], // [T, k]
    constant uint&      nE     [[buffer(3)]],
    constant uint&      k      [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    threadgroup float rv[8];
    threadgroup uint ri[8];
    threadgroup float bc[2];
    threadgroup float selv[32];
    threadgroup uint seli[32];
    logits += (size_t)row * nE;
    ids += (size_t)row * k;
    wts += (size_t)row * k;
    float v = tid < nE ? logits[tid] : -INFINITY;
    float mx = simd_max(v);
    if (lane == 0) rv[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float M = rv[0]; for (uint i = 1; i < nsg; ++i) M = max(M, rv[i]); bc[0] = M; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = tid < nE ? exp(v - bc[0]) : 0.0f;
    float ssum = simd_sum(e);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) rv[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float S = 0.0f; for (uint i = 0; i < nsg; ++i) S += rv[i]; bc[1] = S; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p = tid < nE ? e / bc[1] : -1.0f;
    float psum = 0.0f;
    for (uint j = 0; j < k; ++j) {
        float bm = simd_max(p);
        uint bi = simd_min(p == bm ? tid : 0xFFFFFFFFu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) { rv[sg] = bm; ri[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float BM = rv[0];
        uint BI = ri[0];
        for (uint i = 1; i < nsg; ++i) if (rv[i] > BM || (rv[i] == BM && ri[i] < BI)) { BM = rv[i]; BI = ri[i]; }
        if (tid == 0) { selv[j] = BM; seli[j] = BI; }
        psum += BM;
        if (tid == BI) p = -2.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < k) { ids[tid] = int(seli[tid]); wts[tid] = selv[tid] / psum; }
}

// 5b. y += bf16 bias; optional SiLU after the add (Talker text/hidden projection MLPs)
kernel void tk_add_bias_act_f32(device float* y [[buffer(0)]], device const ushort* b [[buffer(1)]], constant uint& N [[buffer(2)]], constant uint& act [[buffer(3)]], constant uint& total [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < total) { float v = y[i] + bf16_to_f32(b[i % N]); y[i] = act ? v / (1.0f + exp(-v)) : v; }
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

kernel void tk_add_sigmoid_gated_f32(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* gate_logit [[buffer(2)]], constant uint& N [[buffer(3)]], constant uint& D [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < N) {
        float g = 1.0f / (1.0f + exp(-gate_logit[i / D]));
        a[i] += g * b[i];
    }
}

// ---------- Stage 2: whole-token encoding, batched prefill, GPU sampling ----------
// Q4 group (64 values = 8 words) dot product with a float vector; xs accumulates sum(x) for the bias term.
static inline float q4_group_dot(uint4 wa, uint4 wb, device const float4* x4, thread float& xs) {
    uint w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    float acc = 0.0f;
    for (uint c = 0; c < 8; ++c) {
        float4 a = x4[c * 2], b = x4[c * 2 + 1];
        uint u = w[c];
        acc += a.x * float(u & 15u) + a.y * float((u >> 4) & 15u) + a.z * float((u >> 8) & 15u) + a.w * float((u >> 12) & 15u)
             + b.x * float((u >> 16) & 15u) + b.y * float((u >> 20) & 15u) + b.z * float((u >> 24) & 15u) + b.w * float(u >> 28);
        xs += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
    }
    return acc;
}

// Lane partial of one Q4 row (K = multiple of 64) dotted with x; caller simd_sums.
static inline float q4_row_dot(device const uint* W, device const ushort* S, device const ushort* B, uint row, uint K,
                               device const float* x, uint lane) {
    uint ng = K / 64;
    device const uint4* Wr = (device const uint4*)(W + (size_t)row * (K / 8));
    float a = 0.0f;
    for (uint g = lane; g < ng; g += 32) {
        float xs = 0.0f;
        float d = q4_group_dot(Wr[g * 2], Wr[g * 2 + 1], (device const float4*)(x + g * 64), xs);
        a += d * bf16_to_f32(S[(size_t)row * ng + g]) + xs * bf16_to_f32(B[(size_t)row * ng + g]);
    }
    return a;
}

// Expert pool geometry shared by the MoE kernels (byte offsets of the three Q4 matrices inside one expert blob).
struct MoEP {
    uint D, inter, topK, layer_base;
    ulong stride;
    uint gw, gs, gb, uw, us, ub, dw, ds, db;
};

// Decode MoE, all top-k experts in one dispatch: h[k] = silu(gate_k x) * (up_k x). Grid: (ceil(inter/8), topK) x 128.
// Expert slots come from the GPU router ids through slotOf, so no CPU round trip when every expert is resident.
kernel void tk_moe_gu_f32(
    device const uchar* pool [[buffer(0)]], device const int* slotOf [[buffer(1)]], device const int* ids [[buffer(2)]],
    device const float* x [[buffer(3)]], device float* h [[buffer(4)]], constant MoEP& p [[buffer(5)]],
    uint2 tg2 [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint k = tg2.y, r0 = (tg2.x * 4 + sg) * 2;
    if (r0 >= p.inter) return;
    device const uchar* base = pool + (ulong)slotOf[p.layer_base + ids[k]] * p.stride;
    device const uint* GW = (device const uint*)(base + p.gw);
    device const ushort* GS = (device const ushort*)(base + p.gs);
    device const ushort* GB = (device const ushort*)(base + p.gb);
    device const uint* UW = (device const uint*)(base + p.uw);
    device const ushort* US = (device const ushort*)(base + p.us);
    device const ushort* UB = (device const ushort*)(base + p.ub);
    for (uint r = r0; r < min(r0 + 2, p.inter); ++r) {
        float g = simd_sum(q4_row_dot(GW, GS, GB, r, p.D, x, lane));
        float u = simd_sum(q4_row_dot(UW, US, UB, r, p.D, x, lane));
        if (lane == 0) h[k * p.inter + r] = (g / (1.0f + exp(-g))) * u;
    }
}

// Decode MoE down projection + weighted sum over top-k + residual add into x. Grid: ceil(D/8) x 128.
kernel void tk_moe_down_f32(
    device const uchar* pool [[buffer(0)]], device const int* slotOf [[buffer(1)]], device const int* ids [[buffer(2)]],
    device const float* wts [[buffer(3)]], device const float* h [[buffer(4)]], device float* x [[buffer(5)]],
    constant MoEP& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4 + sg) * 2;
    if (r0 >= p.D) return;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = 0; k < p.topK; ++k) {
        device const uchar* base = pool + (ulong)slotOf[p.layer_base + ids[k]] * p.stride;
        device const uint* DW = (device const uint*)(base + p.dw);
        device const ushort* DS = (device const ushort*)(base + p.ds);
        device const ushort* DB = (device const ushort*)(base + p.db);
        float w = wts[k];
        acc0 += w * q4_row_dot(DW, DS, DB, r0, p.inter, h + k * p.inter, lane);
        if (r0 + 1 < p.D) acc1 += w * q4_row_dot(DW, DS, DB, r0 + 1, p.inter, h + k * p.inter, lane);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        x[r0] += acc0;
        if (r0 + 1 < p.D) x[r0 + 1] += acc1;
    }
}

// Tiled Q4 GEMM for prefill blocks: Y[row(n), m] = sum_k X[xrow(n), k] * W[m, k], 32 weight rows x 32 token rows
// per threadgroup, K in steps of 32 through threadgroup memory, 8x8 simdgroup matrix FMAs (FP32).
// Dense mode: one weight matrix (gbase = 0), token n -> X row n, Y row n.
// Grouped mode (MoE prefill): threadgroup z = unique expert u, its weights at uslot[u] * stride in the pool,
// its tokens are pairs[ustart[u] .. ustart[u+1]); X row = pair / x_div, Y row = pair.
struct GemmP {
    uint M, K, N;      // N: token rows (dense)
    uint grouped, x_div;
    ulong stride;
    uint wo, so, bo;   // byte offsets of weight / scales / biases inside the matrix base
};

template <uint BITS>
kernel void tk_qx_gemm_f32(
    device const uchar* base [[buffer(0)]], device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
    constant GemmP& p [[buffer(3)]], device const int* uslot [[buffer(4)]], device const int* ustart [[buffer(5)]],
    device const int* pairs [[buffer(6)]],
    uint3 tg3 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint VPW = 32 / BITS, MASK = (1u << BITS) - 1u;
    threadgroup float Ws[32][33];
    threadgroup float Xs[32][33];
    threadgroup float Os[32][33];
    threadgroup int xr[32], yr[32];
    uint m0 = tg3.x * 32, n0 = tg3.y * 32;
    int nstart = 0, ncount = int(p.N);
    device const uchar* mb = base;
    if (p.grouped) {
        nstart = ustart[tg3.z];
        ncount = ustart[tg3.z + 1] - nstart;
        mb = base + (ulong)uslot[tg3.z] * p.stride;
    }
    if (int(n0) >= ncount) return;
    if (tid < 32) {
        int n = int(n0 + tid);
        if (n < ncount) {
            int pr = p.grouped ? pairs[nstart + n] : n;
            xr[tid] = p.grouped ? pr / int(p.x_div) : pr;
            yr[tid] = pr;
        } else { xr[tid] = -1; yr[tid] = -1; }
    }
    device const uint* W = (device const uint*)(mb + p.wo);
    device const ushort* S = (device const ushort*)(mb + p.so);
    device const ushort* B = (device const ushort*)(mb + p.bo);
    uint ng = p.K / 64, wpr = p.K / VPW;
    uint lr = tid / 4, part = tid % 4;  // loader: tile row (weight row or token) and 8-wide k chunk
    simdgroup_float8x8 C[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) C[i][j] = simdgroup_float8x8(0.0f);
    uint sg_t = sg % 2, sg_m = sg / 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        uint kk = k0 + part * 8;
        uint m = m0 + lr;
        if (m < p.M) {
            float sc = bf16_to_f32(S[(size_t)m * ng + kk / 64]), bi = bf16_to_f32(B[(size_t)m * ng + kk / 64]);
            for (uint j = 0; j < 8; ++j) {
                uint u = W[(size_t)m * wpr + (kk + j) / VPW];
                Ws[lr][part * 8 + j] = float((u >> (((kk + j) % VPW) * BITS)) & MASK) * sc + bi;
            }
        } else {
            for (uint j = 0; j < 8; ++j) Ws[lr][part * 8 + j] = 0.0f;
        }
        int xrow = xr[lr];
        if (xrow >= 0) {
            device const float4* x4 = (device const float4*)(X + (size_t)xrow * p.K + kk);
            float4 a = x4[0], b = x4[1];
            Xs[lr][part * 8 + 0] = a.x; Xs[lr][part * 8 + 1] = a.y; Xs[lr][part * 8 + 2] = a.z; Xs[lr][part * 8 + 3] = a.w;
            Xs[lr][part * 8 + 4] = b.x; Xs[lr][part * 8 + 5] = b.y; Xs[lr][part * 8 + 6] = b.z; Xs[lr][part * 8 + 7] = b.w;
        } else {
            for (uint j = 0; j < 8; ++j) Xs[lr][part * 8 + j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_float8x8 A[2], Bm[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(A[i], &Xs[sg_t * 16 + i * 8][k8], 33);
            for (uint j = 0; j < 2; ++j) simdgroup_load(Bm[j], &Ws[sg_m * 16 + j * 8][k8], 33, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(C[i][j], A[i], Bm[j], C[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(C[i][j], &Os[sg_t * 16 + i * 8][sg_m * 16 + j * 8], 33);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 1024; e += 128) {
        uint t = e / 32, r = e % 32;
        int y = yr[t];
        if (y >= 0 && m0 + r < p.M) Y[(size_t)y * p.M + m0 + r] = Os[t][r];
    }
}

#define QX_GEMM_ARGS device const uchar* base [[buffer(0)]], device const float* X [[buffer(1)]], \
    device float* Y [[buffer(2)]], constant GemmP& p [[buffer(3)]], device const int* uslot [[buffer(4)]], \
    device const int* ustart [[buffer(5)]], device const int* pairs [[buffer(6)]], \
    uint3 tg3 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]
template [[host_name("tk_q4_gemm_f32")]] kernel void tk_qx_gemm_f32<4>(QX_GEMM_ARGS);
template [[host_name("tk_q8_gemm_f32")]] kernel void tk_qx_gemm_f32<8>(QX_GEMM_ARGS);

// X[t, i] += sum_k wts[t, k] * Yp[t * topK + k, i]. Grid: T * D threads.
kernel void tk_moe_combine_f32(
    device float* X [[buffer(0)]], device const float* Yp [[buffer(1)]], device const float* wts [[buffer(2)]],
    constant uint& D [[buffer(3)]], constant uint& topK [[buffer(4)]], constant uint& N [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= N) return;
    uint t = i / D, c = i % D;
    float acc = 0.0f;
    for (uint k = 0; k < topK; ++k) acc += wts[t * topK + k] * Yp[((size_t)t * topK + k) * D + c];
    X[i] += acc;
}

// One row of a Q4 / Q8 embedding table, the row id read on the GPU: out[i] (and out2[i]) = dequant(W[ids[idx]]).
template <uint BITS>
kernel void tk_qx_embed_f32(
    device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], device const ushort* B [[buffer(2)]],
    device const int* ids [[buffer(3)]], constant uint& idx [[buffer(4)]], device float* out [[buffer(5)]],
    device float* out2 [[buffer(6)]], constant uint& K [[buffer(7)]], uint i [[thread_position_in_grid]]
) {
    constexpr uint VPW = 32 / BITS, MASK = (1u << BITS) - 1u;
    if (i >= K) return;
    uint row = uint(ids[idx]);
    uint q = (W[(size_t)row * (K / VPW) + i / VPW] >> ((i % VPW) * BITS)) & MASK;
    uint g = (size_t)row * (K / 64) + i / 64;
    float v = float(q) * bf16_to_f32(S[g]) + bf16_to_f32(B[g]);
    out[i] = v;
    out2[i] = v;
}

#define QX_EMBED_ARGS device const uint* W [[buffer(0)]], device const ushort* S [[buffer(1)]], \
    device const ushort* B [[buffer(2)]], device const int* ids [[buffer(3)]], constant uint& idx [[buffer(4)]], \
    device float* out [[buffer(5)]], device float* out2 [[buffer(6)]], constant uint& K [[buffer(7)]], \
    uint i [[thread_position_in_grid]]
template [[host_name("tk_q4_embed_f32")]] kernel void tk_qx_embed_f32<4>(QX_EMBED_ARGS);
template [[host_name("tk_q8_embed_f32")]] kernel void tk_qx_embed_f32<8>(QX_EMBED_ARGS);

kernel void tk_add2_f32(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], device const float* b [[buffer(2)]],
                        constant uint& N [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < N) out[i] = a[i] + b[i];
}

kernel void tk_copy_f32(device float* out [[buffer(0)]], device const float* a [[buffer(1)]], constant uint& N [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < N) out[i] = a[i];
}

// Token pick on the GPU (Talker c0 and CodePredictor codebooks): suppression of control ids, repetition penalty
// from a per-id count, then greedy, or temperature -> top-k -> top-p sampling with a counter-based hash RNG.
// One threadgroup of 1024 threads; logits are bitonic-sorted (value desc, id asc) in threadgroup memory, N = pow2 >= V.
struct PickP {
    uint V, N;
    int eos;
    uint suppress_from, greedy;
    float temp;
    uint top_k;
    float top_p, rep;
    uint use_counts, seed, counter, out_index;
};

static inline float hash_u01(uint seed, uint ctr) {
    uint x = seed * 0x9E3779B9u ^ (ctr * 0x85EBCA6Bu + 0x7F4A7C15u);
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return float(x >> 8) * (1.0f / 16777216.0f);
}

kernel void tk_pick_token(
    device const float* logits [[buffer(0)]], device int* counts [[buffer(1)]], device int* out [[buffer(2)]],
    constant PickP& p [[buffer(3)]], constant uint& counter_add [[buffer(4)]],
    constant uint2& emb [[buffer(5)]],  // x != 0: also look up the picked row of BF16 table [*, emb.y] (D19)
    device const ushort* table [[buffer(6)]], device float* dst_x [[buffer(7)]], device float* sum_emb [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]
) {
    threadgroup float v[4096];
    threadgroup ushort ix[4096];
    threadgroup int sel_s;
    for (uint i = tid; i < p.N; i += tg) {
        float x = -INFINITY;
        if (i < p.V) {
            x = logits[i];
            if (i >= p.suppress_from && int(i) != p.eos) x = -INFINITY;
            else if (p.use_counts && counts[i] > 0) x = x < 0.0f ? x * p.rep : x / p.rep;
        }
        v[i] = x;
        ix[i] = ushort(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 2; k <= p.N; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < p.N; i += tg) {
                uint l = i ^ j;
                if (l > i) {
                    float va = v[i], vb = v[l];
                    ushort ia = ix[i], ib = ix[l];
                    bool a_first = va > vb || (va == vb && ia < ib);
                    bool desc = (i & k) == 0;
                    if (desc != a_first) { v[i] = vb; v[l] = va; ix[i] = ib; ix[l] = ia; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0) {
    int sel = int(ix[0]);
    if (!p.greedy) {
        uint K = min(p.top_k, p.V);
        float mx = v[0], sum = 0.0f;
        for (uint i = 0; i < K; ++i) sum += exp((v[i] - mx) / p.temp);
        float cum = 0.0f, kept = 0.0f;
        uint n = 0;
        for (uint i = 0; i < K; ++i) {
            if (n > 0 && cum >= p.top_p) break;
            float q = exp((v[i] - mx) / p.temp) / sum;
            cum += q;
            kept += q;
            ++n;
        }
        float r = hash_u01(p.seed, p.counter + counter_add) * kept, c = 0.0f;
        sel = int(ix[n - 1]);
        for (uint i = 0; i < n; ++i) {
            c += exp((v[i] - mx) / p.temp) / sum;
            if (r < c) { sel = int(ix[i]); break; }
        }
    }
    if (p.use_counts) counts[sel] += 1;
    out[p.out_index] = sel;
    sel_s = sel;
    }
    if (emb.x == 0) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    size_t row = (size_t)sel_s * emb.y;
    for (uint i = tid; i < emb.y; i += tg) {
        float e = bf16_to_f32(table[row + i]);
        dst_x[i] = e;
        sum_emb[i] += e;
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

// ---- Fused CodePredictor kernels (Stage 2): fewer dispatches per step, the step is latency-bound ----
static inline float4 bf4(ushort4 u) { return float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w)); }


// x (optionally rmsnormed with BF16 weights) into threadgroup memory, K <= 3072, 128 threads.
static inline void tg_load_x(device const float* x, device const ushort* nw, bool norm, uint K, float eps, uint tid, uint sg,
                             uint lane, threadgroup float* xs, threadgroup float* red) {
    float inv = 1.0f;
    if (norm) {
        float s = 0.0f;
        for (uint i = tid; i < K; i += 128) { float v = x[i]; s += v * v; }
        s = simd_sum(s);
        if (lane == 0) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(K) + eps);
    }
    for (uint i = tid; i < K; i += 128) xs[i] = norm ? x[i] * inv * bf16_to_f32(nw[i]) : x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Eight BF16 rows r0..r0+7 (clamped to M) dotted with xs: each x chunk is read once for eight weight streams,
// which keeps more loads in flight per lane (the CodePredictor step is short and latency-bound).
static inline void bf16_rows8(device const ushort4* W, uint r0, uint M, uint K, threadgroup const float* xs, uint lane,
                              thread float* out) {
    uint K4 = K / 4;
    device const ushort4* w[8];
    for (uint j = 0; j < 8; ++j) w[j] = W + (size_t)min(r0 + j, M - 1) * K4;
    threadgroup const float4* x4 = (threadgroup const float4*)xs;
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = lane; i < K4; i += 32) {
        float4 xv = x4[i];
        for (uint j = 0; j < 8; ++j) a[j] += dot(bf4(w[j][i]), xv);
    }
    for (uint j = 0; j < 8; ++j) out[j] = simd_sum(a[j]);
}

// q|k|v = rmsnorm(x) @ [Wq; Wk; Wv]^T in one dispatch; 32 rows per threadgroup. Grid: (Mq+Mk+Mv)/32 x 128.
kernel void cp_rms_qkv_bf16(
    device const float* x [[buffer(0)]], device const ushort* nw [[buffer(1)]],
    device const ushort4* Wq [[buffer(2)]], device const ushort4* Wk [[buffer(3)]], device const ushort4* Wv [[buffer(4)]],
    device float* q [[buffer(5)]], device float* k [[buffer(6)]], device float* v [[buffer(7)]],
    constant uint4& dims [[buffer(8)]],  // Mq, Mk, Mv, K (each M a multiple of 32)
    constant float& eps [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float xs[3072];
    threadgroup float red[4];
    uint K = dims.w;
    tg_load_x(x, nw, true, K, eps, tid, sg, lane, xs, red);
    uint r = tg * 32 + sg * 8;
    device const ushort4* W;
    device float* y;
    uint M;
    if (r < dims.x) { W = Wq; y = q; M = dims.x; }
    else if (r < dims.x + dims.y) { W = Wk; y = k; r -= dims.x; M = dims.y; }
    else { W = Wv; y = v; r -= dims.x + dims.y; M = dims.z; }
    float a[8];
    bf16_rows8(W, r, M, K, xs, lane, a);
    if (lane < 8 && r + lane < M) y[r + lane] = a[lane];
}

// h = silu(rmsnorm(x) Wg^T) * (rmsnorm(x) Wu^T); 32 rows per threadgroup. Grid: M/32 x 128.
kernel void cp_rms_gate_up_bf16(
    device const float* x [[buffer(0)]], device const ushort* nw [[buffer(1)]],
    device const ushort4* Wg [[buffer(2)]], device const ushort4* Wu [[buffer(3)]], device float* h [[buffer(4)]],
    constant uint& M [[buffer(5)]], constant uint& K [[buffer(6)]], constant float& eps [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float xs[3072];
    threadgroup float red[4];
    tg_load_x(x, nw, true, K, eps, tid, sg, lane, xs, red);
    uint r = tg * 32 + sg * 8;
    float g[8], u[8];
    bf16_rows8(Wg, r, M, K, xs, lane, g);
    bf16_rows8(Wu, r, M, K, xs, lane, u);
    if (lane < 8 && r + lane < M) { float gv = g[lane]; h[r + lane] = (gv / (1.0f + exp(-gv))) * u[lane]; }
}

// y (+)= W x for BF16 W [M, K]: accumulate = 1 adds into y (residual), 0 overwrites; norm != 0 applies
// rmsnorm(x) with weights nw first (final norm + lm_head). 32 rows per threadgroup. Grid: ceil(M/32) x 128.
kernel void cp_matvec_bf16(
    device const float* x [[buffer(0)]], device const ushort4* W [[buffer(1)]], device float* y [[buffer(2)]],
    constant uint& M [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& accumulate [[buffer(5)]],
    device const ushort* nw [[buffer(6)]], constant uint& norm [[buffer(7)]], constant float& eps [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float xs[3072];
    threadgroup float red[4];
    tg_load_x(x, nw, norm != 0, K, eps, tid, sg, lane, xs, red);
    uint r = tg * 32 + sg * 8;
    float a[8];
    bf16_rows8(W, r, M, K, xs, lane, a);
    if (lane < 8 && r + lane < M) y[r + lane] = accumulate ? y[r + lane] + a[lane] : a[lane];
}

// Decode-step q/k RMSNorm + RoPE + KV write + attention in one dispatch (D19). One threadgroup of 128 threads per
// query head; the heads sharing a KV head all compute its rotated k, the first of them writes the cache, and position
// `pos` itself is read from threadgroup memory, so no head waits on another. Used by the Thinker, Talker and CodePredictor.
kernel void tk_rope_attn(
    device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]], device const float* V [[buffer(2)]],
    device const ushort* q_nw [[buffer(3)]], device const ushort* k_nw [[buffer(4)]],
    device float* kCache [[buffer(5)]], device float* vCache [[buffer(6)]], device float* O [[buffer(7)]],
    constant uint& pos [[buffer(8)]], constant float& eps [[buffer(9)]],
    constant uint& nQ [[buffer(10)]], constant uint& nKV [[buffer(11)]],
    uint qh [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float qs[128], ks[128], vs[128], red[8];
    threadgroup float sm[4], sl[4];
    threadgroup float4 sacc[4][32];
    uint grp = nQ / nKV, kvh = qh / grp;
    float qv = Q[qh * 128 + tid], kv = K[kvh * 128 + tid];
    float sq = simd_sum(qv * qv), sk = simd_sum(kv * kv);
    if (lane == 0) { red[sg] = sq; red[4 + sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iq = rsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    float ik = rsqrt((red[4] + red[5] + red[6] + red[7]) / 128.0f + eps);
    qs[tid] = qv * iq * bf16_to_f32(q_nw[tid]);
    ks[tid] = kv * ik * bf16_to_f32(k_nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pair = tid & 63;
    float freq = float(pos) / pow(1000000.0f, float(pair * 2) / 128.0f);
    float c = cos(freq), s = sin(freq);
    float q1 = qs[pair], q2 = qs[pair + 64], k1 = ks[pair], k2 = ks[pair + 64];
    float qr = tid < 64 ? q1 * c - q2 * s : q2 * c + q1 * s;
    float kr = tid < 64 ? k1 * c - k2 * s : k2 * c + k1 * s;
    float vv = V[kvh * 128 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs[tid] = qr;
    ks[tid] = kr;
    vs[tid] = vv;
    if (qh % grp == 0) {
        kCache[((size_t)pos * nKV + kvh) * 128 + tid] = kr;
        vCache[((size_t)pos * nKV + kvh) * 128 + tid] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 q = ((threadgroup const float4*)qs)[lane] * (1.0f / sqrt(128.0f));
    float m = -INFINITY, l = 0.0f;
    float4 acc = 0.0f;
    for (uint j = sg; j <= pos; j += 4) {
        float4 kj, vj;
        if (j == pos) { kj = ((threadgroup const float4*)ks)[lane]; vj = ((threadgroup const float4*)vs)[lane]; }
        else {
            size_t off = ((size_t)j * nKV + kvh) * 128;
            kj = ((device const float4*)(kCache + off))[lane];
            vj = ((device const float4*)(vCache + off))[lane];
        }
        float sc = simd_sum(dot(q, kj));
        float m_new = max(m, sc);
        float alpha = exp(m - m_new), pr = exp(sc - m_new);
        acc = acc * alpha + pr * vj;
        l = l * alpha + pr;
        m = m_new;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float M = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float L = 0.0f;
        float4 A = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            if (sl[i] == 0.0f) continue;
            float f = exp(sm[i] - M);
            L += sl[i] * f;
            A += sacc[i][lane] * f;
        }
        ((device float4*)(O + qh * 128))[lane] = A / L;
    }
}

// ---- Q8 CodePredictor (D19): int8 weights, one half scale per 32 inputs, packed at load from the BF16 slab.
// The step reads ~2.4 GB of BF16 weights per frame; Q8 halves that traffic.
// Q8 rows read straight from device memory (x through the cache, normalised on the fly): no threadgroup staging,
// so many more simdgroups are resident (D19). Each lane takes 16 inputs per step; scale index = 16-chunk / 2.
static inline float cp_inv_rms(device const float* x, uint K, float eps, uint lane) {
    float ss = 0.0f;
    for (uint i = lane; i < K / 4; i += 32) { float4 v = ((device const float4*)x)[i]; ss += dot(v, v); }
    return rsqrt(simd_sum(ss) / float(K) + eps);
}
static inline void cp_x16(device const float* x, device const ushort* nw, bool norm, float inv, uint i, thread float4* xv) {
    for (uint c = 0; c < 4; ++c) {
        float4 v = ((device const float4*)x)[i * 4 + c];
        if (norm) v = v * inv * bf4(((device const ushort4*)nw)[i * 4 + c]);
        xv[c] = v;
    }
}
static inline float q8_dot16(uint4 u, thread const float4* xv) {
    return dot(float4(as_type<char4>(u.x)), xv[0]) + dot(float4(as_type<char4>(u.y)), xv[1])
         + dot(float4(as_type<char4>(u.z)), xv[2]) + dot(float4(as_type<char4>(u.w)), xv[3]);
}

// y (+)= W x for Q8 W [M, K] (norm != 0: rmsnorm(x) with BF16 weights nw first). 2 rows per simdgroup, 8 per threadgroup.
kernel void cp_matvec_q8(
    device const float* x [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* y [[buffer(3)]], constant uint& M [[buffer(4)]], constant uint& K [[buffer(5)]],
    constant uint& accumulate [[buffer(6)]], device const ushort* nw [[buffer(7)]], constant uint& norm [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4 + sg) * 2;
    if (r0 >= M) return;
    float inv = norm ? cp_inv_rms(x, K, eps, lane) : 1.0f;
    uint r1 = min(r0 + 1, M - 1), G = K / 32;
    device const uint4* w0 = (device const uint4*)(W + (size_t)r0 * K);
    device const uint4* w1 = (device const uint4*)(W + (size_t)r1 * K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < K / 16; i += 32) {
        float4 xv[4];
        cp_x16(x, nw, norm != 0, inv, i, xv);
        a0 += q8_dot16(w0[i], xv) * float(S[(size_t)r0 * G + (i >> 1)]);
        a1 += q8_dot16(w1[i], xv) * float(S[(size_t)r1 * G + (i >> 1)]);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        y[r0] = accumulate ? y[r0] + a0 : a0;
        if (r0 + 1 < M) y[r1] = accumulate ? y[r1] + a1 : a1;
    }
}

// h = silu(rmsnorm(x) Wg^T) * (rmsnorm(x) Wu^T), Q8 gate and up. 2 rows per simdgroup, 8 per threadgroup.
kernel void cp_rms_gate_up_q8(
    device const float* x [[buffer(0)]], device const ushort* nw [[buffer(1)]],
    device const uchar* Wg [[buffer(2)]], device const half* Sg [[buffer(3)]],
    device const uchar* Wu [[buffer(4)]], device const half* Su [[buffer(5)]], device float* h [[buffer(6)]],
    constant uint& M [[buffer(7)]], constant uint& K [[buffer(8)]], constant float& eps [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4 + sg) * 2;
    if (r0 >= M) return;
    float inv = cp_inv_rms(x, K, eps, lane);
    uint r1 = min(r0 + 1, M - 1), G = K / 32;
    device const uint4* g0 = (device const uint4*)(Wg + (size_t)r0 * K);
    device const uint4* g1 = (device const uint4*)(Wg + (size_t)r1 * K);
    device const uint4* u0 = (device const uint4*)(Wu + (size_t)r0 * K);
    device const uint4* u1 = (device const uint4*)(Wu + (size_t)r1 * K);
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint i = lane; i < K / 16; i += 32) {
        float4 xv[4];
        cp_x16(x, nw, true, inv, i, xv);
        uint si = i >> 1;
        ag0 += q8_dot16(g0[i], xv) * float(Sg[(size_t)r0 * G + si]);
        ag1 += q8_dot16(g1[i], xv) * float(Sg[(size_t)r1 * G + si]);
        au0 += q8_dot16(u0[i], xv) * float(Su[(size_t)r0 * G + si]);
        au1 += q8_dot16(u1[i], xv) * float(Su[(size_t)r1 * G + si]);
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1); au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0) {
        h[r0] = ag0 / (1.0f + exp(-ag0)) * au0;
        if (r0 + 1 < M) h[r1] = ag1 / (1.0f + exp(-ag1)) * au1;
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
