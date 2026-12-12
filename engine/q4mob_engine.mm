#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#import <mach/mach.h>

#include "q4mob_engine.h"
#include "online_tuner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <malloc/malloc.h>
#include <memory>
#include "memory_governor.h"
#include <unistd.h>
#include <unordered_map>
#include <fstream>

namespace q4mob {

namespace {

inline size_t mincore_resident_bytes(id<MTLBuffer> buf) {
    if (!buf) return 0;
    void* ptr = [buf contents];
    size_t len = [buf length];
    if (!ptr || len == 0) return 0;
    size_t pg = size_t(getpagesize());
    uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(pg - 1);
    uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + len + pg - 1) & ~(pg - 1);
    size_t npages = (end - start) / pg;
    std::vector<char> vec(npages, 0);
    if (mincore(reinterpret_cast<void*>(start), npages * pg, vec.data()) != 0) return 0;
    size_t res = 0;
    for (char c : vec) if (c & 1) res++;
    return res * pg;
}

inline int b64_val_fh(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

inline size_t decode_b64_fh(const char* src, size_t len, uint8_t* dst, size_t cap) {
    size_t out = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < len && out < cap; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == '=') break;
        int v = b64_val_fh(c);
        if (v < 0) continue;
        buf = (buf << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out++] = uint8_t((buf >> bits) & 0xFFu);
        }
    }
    return out;
}

inline uint8_t classify_utf8_scripts(const uint8_t* p, size_t n) {
    uint8_t mask = 0;
    for (size_t i = 0; i < n; ) {
        uint8_t c = p[i];
        if (c < 0x80u) {
            i += 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n && (p[i + 1] & 0xC0u) == 0x80u) {
            // 2-byte UTF-8: Cyrillic U+0400..U+052F starts with 0xD0..0xD4
            if (c >= 0xD0u && c <= 0xD4u) mask |= 1u;
            else mask |= 4u;
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n && (p[i + 1] & 0xC0u) == 0x80u && (p[i + 2] & 0xC0u) == 0x80u) {
            // 3-byte UTF-8: CJK / Kana / Hangul live in lead bytes 0xE3..0xED; ignore common punctuation 0xE2 (em-dash/quotes)
            if (c >= 0xE3u && c <= 0xEDu) mask |= 2u;
            else if (c != 0xE2u) mask |= 4u;
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
            mask |= 4u;
            i += 4;
        } else {
            // Partial UTF-8 BPE byte fragment (e.g. lone lead/continuation byte): do not trigger full other_nonascii bucket
            if (c >= 0xD0u && c <= 0xD4u) mask |= 1u;
            i += 1;
        }
    }
    return mask;
}

constexpr int kMaxT = 4;
constexpr int kMaxSpecT = 8;
constexpr int kMaxSpecDrafts = 7;
constexpr int kMaxPrefillT = 128;
constexpr int kMaxTopK = 16;
constexpr int kMaxExperts = 512;
constexpr int kMaxUniqTN = 64;         // kMaxT * kMaxTopK
constexpr int kMaxPrefillPairs = 2048; // kMaxPrefillT * kMaxTopK

struct ModelConfig {
    std::string arch_name = "gqa_moe";
    std::string model_prefix = "model";
    std::string lm_head_key = "lm_head";

    // Architecture feature switches (auto-detected from manifest + tensor keys)
    bool use_hyper_connections = false;
    bool has_ple = false;
    int  ple_layer_idx = -1;
    bool has_shared_expert = false;
    bool has_shared_gate = false;
    bool attn_has_gate = false;
    bool attn_has_qk_norm = false;
    bool norm_one_plus = false;
    bool router_norm_topk = true;
    bool router_sigmoid = false;
    bool router_top_k_first = false;
    bool gdn_gate_silu = false;   // D32: GDN output gate silu(z) (Qwen3-Next / Qwen3.5) vs sigmoid(z) (Qwen4 HC)

    // Core dimensions
    int num_layers = 40;
    int hidden_size = 2048;
    int hc_streams = 1;
    int hc_width = 2048;
    int hc_lowrank = 256;
    int vocab_size = 248320;
    float rms_eps = 1e-6f;

    // MoE dimensions
    int num_experts = 256;
    int top_k = 8;
    int moe_inter = 512;
    int shared_inter = 0;
    int expert_group_size = 64;
    int mtp_layer_slot = 40;
    int total_layer_slots = 40;

    // Full Attention / GQA dimensions
    int attn_q_heads = 16;
    int attn_kv_heads = 2;
    int attn_head_dim = 256;
    int rotary_dim = 64;
    float rope_theta = 1000000.0f;
    float attn_scale = 0.0625f;

    // Optional Linear Attention (GDN) dimensions
    int gdn_c = 8192;
    int gdn_v = 4096;
    int gdn_hv = 32;
    int gdn_hk = 16;
    int gdn_kd = 128;
    int gdn_vd = 128;

    // Embeddings & stop tokens
    int embed_bits = 8;
    int embed_group_size = 64;
    int32_t eos_id = 2;
    int32_t im_end_id = -1;
};

struct MoePrefillMeta {
    uint32_t T;
    uint32_t num_unique;
    uint32_t expert_stride;
    uint32_t hidden_dim;
    uint32_t moe_inter;
    uint32_t top_k;
    uint32_t group_size;
    uint32_t flags;
    uint32_t gw_off, gs_off, gb_off;
    uint32_t uw_off, us_off, ub_off;
    uint32_t dw_off, ds_off, db_off;
    uint32_t c_gw_off, c_gs_off, c_gb_off;
    uint32_t c_uw_off, c_us_off, c_ub_off;
    uint32_t c_dw_off, c_ds_off, c_db_off;
    uint32_t uniq_slots[kMaxExperts];
    uint32_t uniq_fmt[kMaxExperts];
    uint32_t pair_off[kMaxExperts];
    uint32_t pair_cnt[kMaxExperts];
    uint32_t pair_tok[kMaxPrefillPairs];
    uint32_t pair_uniq[kMaxPrefillPairs];
    float pair_w[kMaxPrefillPairs];
    uint32_t tok_pair_idx[kMaxPrefillPairs];
};

struct QMVParams {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t group_size;
    uint32_t bits;
    uint32_t batch_t;
};

struct MoeExpertParams {
    uint32_t slots[kMaxTopK];
    float weights[kMaxTopK];
    uint32_t fmt[kMaxTopK];
    uint32_t expert_stride;
    uint32_t gw_off, gs_off, gb_off;
    uint32_t uw_off, us_off, ub_off;
    uint32_t dw_off, ds_off, db_off;
    uint32_t c_gw_off, c_gs_off, c_gb_off;
    uint32_t c_uw_off, c_us_off, c_ub_off;
    uint32_t c_dw_off, c_ds_off, c_db_off;
    uint32_t hidden_dim;
    uint32_t moe_inter;
    uint32_t top_k;
    uint32_t group_size;
    uint32_t flags;
    uint32_t k_begin;
    uint32_t k_end;
    uint32_t accum_mode;
};

struct GpuRouteDesc {
    uint32_t layer;
    uint32_t T;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t router_flags;
    uint32_t expert_stride;
    uint32_t hidden_dim;
    uint32_t moe_inter;
    uint32_t group_size;
    uint32_t moe_flags;
    uint32_t gu_tgs;
    uint32_t total_slots_mod;
    uint32_t gw_off, gs_off, gb_off;
    uint32_t uw_off, us_off, ub_off;
    uint32_t dw_off, ds_off, db_off;
    uint32_t c_gw_off, c_gs_off, c_gb_off;
    uint32_t c_uw_off, c_us_off, c_ub_off;
    uint32_t c_dw_off, c_ds_off, c_db_off;
};

struct GpuRouteOut {
    int32_t exp[64];
    float   w[64];
};

struct MoeExpertParamsTN {
    uint32_t T;
    uint32_t num_unique;
    uint32_t uniq_slots[kMaxUniqTN];
    uint32_t uniq_tok_mask[kMaxUniqTN];
    float uniq_tok_w[kMaxUniqTN * kMaxT];
    uint32_t uniq_fmt[kMaxUniqTN];
    uint32_t expert_stride;
    uint32_t gw_off, gs_off, gb_off;
    uint32_t uw_off, us_off, ub_off;
    uint32_t dw_off, ds_off, db_off;
    uint32_t c_gw_off, c_gs_off, c_gb_off;
    uint32_t c_uw_off, c_us_off, c_ub_off;
    uint32_t c_dw_off, c_ds_off, c_db_off;
    uint32_t u_begin;
    uint32_t u_end;
    uint32_t accum_mode;
    uint32_t hidden_dim;
    uint32_t moe_inter;
    uint32_t group_size;
    uint32_t flags;
};

struct ExpertIndexEntry {
    uint64_t offset;
    uint32_t nbytes;
    uint32_t fmt;
};

struct NormParams {
    uint32_t num_groups;
    uint32_t group_size;
    float eps;
    uint32_t one_plus;
    uint32_t w_groups;
};

struct AttnPrepParams {
    uint32_t pos;
    uint32_t max_seq;
    float eps;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    float rope_theta;
    float attn_scale;
    uint32_t flags;
};

struct TensorLoc {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint32_t bits = 0;
    uint32_t group_size = 0;
    std::vector<int> shape;
};

struct DfParams {  // mirrors DfParams in q4mob_kernels.metal
    uint32_t hidden, rows, n_taps, slot, src_stride, heads, head_dim, ring, pos0, flags;
    float eps, theta, scale;
    uint32_t groups, group_size, taps, side, block, q_heads, kv_heads, window, vocab, k, chunk;
};

struct QProj {
    TensorLoc w, s, b;
    TensorLoc bias;
    bool has_bias = false;
    bool is_bf16 = false;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t bits = 0;
    uint32_t group_size = 0;
    id<MTLBuffer> buf = nil;  // weight buffer; nil = the bundle's resident buffer
};

struct HcWeights {
    TensorLoc norm;
    QProj down, up, inject;
    bool has_inject = false;
};

struct GdnWeights {
    QProj qkv, z, b, a, out;
    TensorLoc conv_w, A_log, dt_bias, norm_w;
};

struct AttnWeights {
    QProj q, k, v, o;
    TensorLoc q_norm, k_norm;
    bool has_q_norm = false;
    bool has_k_norm = false;
};

struct MoeWeights {
    TensorLoc gate_bf16;
    QProj gate_q;
    bool gate_is_quant = false;
    TensorLoc gate_bias;
    bool has_gate_bias = false;
    bool has_shared = false;
    bool has_shared_gate = false;
    QProj shared_gate, shared_up, shared_down, shared_expert_gate;
};

struct PleWeights {
    QProj key_proj, value_proj;
    TensorLoc norm_key, norm_query, norm_conv, conv_w;
    float weight_scale = 1.0f;
    int64_t multipliers[3] = {0, 0, 0};
    int64_t head_sizes[16] = {};
    int64_t head_offsets[16] = {};
};

struct LayerWeights {
    bool is_linear = false;
    bool has_ple = false;
    HcWeights attn_hc, mlp_hc;
    TensorLoc input_norm, post_attn_norm; // Standard Pre-Norm GQA-MoE
    GdnWeights gdn;
    AttnWeights attn;
    MoeWeights moe;
    int df_tap = -1;  // D29: this layer's pre-attention input is DFlash2 tap feature #df_tap (layer L+1 for tap L)
};

// D29: DFlash2 block drafter (SGLang DFlash2DraftModel) packed by tools/pack_dflash2.py.
struct DfLayer {
    QProj q, k, v, o, gate, up, down, aconv, mconv;
    uint64_t in_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0, abase = 0, mbase = 0;
};

struct DFlash {
    bool on = false;
    bool tap_residual = false;  // false: taps are layer L+1's pre-attention input (HC mix), true: raw residual
    int L = 0, H = 0, I = 0, nh = 0, nkv = 0, hd = 0, B = 0, ntaps = 0, ksz = 0, gsz = 1, G = 1;
    int rank = 0, topk = 0, mask_id = 0, vocab = 0, ring = 0, chunks = 0, target_hidden = 0;
    float eps = 1e-6f, theta = 10000.0f, out_mult = 1.0f, softcap = 0.0f, v_scale = 0.0f;
    bool causal = true;
    std::vector<int> taps, windows;
    id<MTLBuffer> wbuf = nil;
    std::vector<DfLayer> layers;
    QProj fc, hid_proj;
    uint64_t hidden_norm = 0, final_norm = 0;
    void* map = nullptr;
    size_t map_len = 0;
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<id<MTLBuffer>> kring, vring;
    id<MTLBuffer> taps_buf = nil, ctx = nil, ktmp = nil, vtmp = nil;
    id<MTLBuffer> r = nil, h = nil, h2 = nil, a = nil, a2 = nil, q = nil, k = nil, v = nil, att = nil;
    id<MTLBuffer> coef = nil, coef2 = nil, gate = nil, up = nil, act = nil, y = nil, logits = nil;
    id<MTLBuffer> tk_v1 = nil, tk_i1 = nil, tk_v2 = nil, tk_i2 = nil, g = nil;
    std::vector<float> mask_embed;
    FILE* dump = nullptr;  // UNDERTOW_DFLASH_DUMP: context rows and block outputs for tools/dflash2_ref.py parity
};


struct MtpWeights {
    bool enabled = false;
    TensorLoc pre_fc_norm_embedding;
    TensorLoc pre_fc_norm_hidden;
    QProj fc_embedding;
    QProj fc_hidden;
    LayerWeights layer;
    HcWeights final_mixer;
};

struct ExpertField {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

inline float bf16_to_f32_host(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float f16_to_f32_host(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float fv = std::ldexp(float(m), -24);
            return s ? -fv : fv;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline double now_ms() {
    return CFAbsoluteTimeGetCurrent() * 1000.0;
}

bool pread_all(int fd, void* dst, size_t n, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, off + got);
        if (r <= 0) return false;
        got += size_t(r);
    }
    return true;
}

void router_top_k(const float* rlog, int num_experts, int top_k,
                  bool norm_topk, bool use_sigmoid, bool top_k_first,
                  int* out_idx, float* out_w) {
    int idx[kMaxExperts];
    float probs[kMaxExperts];
    for (int e = 0; e < num_experts; ++e) idx[e] = e;

    if (use_sigmoid) {
        for (int e = 0; e < num_experts; ++e) probs[e] = 1.0f / (1.0f + std::exp(-rlog[e]));
        std::partial_sort(idx, idx + top_k, idx + num_experts,
                          [&](int a, int b) { return probs[a] > probs[b]; });
        float tw_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = idx[k];
            out_w[k] = probs[idx[k]];
            tw_sum += out_w[k];
        }
        if (norm_topk && tw_sum > 0.0f) {
            for (int k = 0; k < top_k; ++k) out_w[k] /= tw_sum;
        }
    } else if (top_k_first) {
        std::partial_sort(idx, idx + top_k, idx + num_experts,
                          [&](int a, int b) { return rlog[a] > rlog[b]; });
        float rmax = rlog[idx[0]];
        float tw_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = idx[k];
            out_w[k] = std::exp(rlog[idx[k]] - rmax);
            tw_sum += out_w[k];
        }
        for (int k = 0; k < top_k; ++k) out_w[k] /= tw_sum;
    } else {
        float rmax = rlog[0];
        for (int e = 1; e < num_experts; ++e) rmax = std::max(rmax, rlog[e]);
        float psum = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(rlog[e] - rmax);
            psum += probs[e];
        }
        for (int e = 0; e < num_experts; ++e) probs[e] /= psum;
        std::partial_sort(idx, idx + top_k, idx + num_experts,
                          [&](int a, int b) { return probs[a] > probs[b]; });
        float tw_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = idx[k];
            out_w[k] = probs[idx[k]];
            tw_sum += out_w[k];
        }
        if (norm_topk && tw_sum > 0.0f) {
            for (int k = 0; k < top_k; ++k) out_w[k] /= tw_sum;
        }
    }
}

void router_top_k_union(const float* rlog, int num_experts, int T, int K, float min_prob,
                        bool use_sigmoid, int* out_idx, int& out_n) {
    float best_p[kMaxExperts];
    for (int e = 0; e < num_experts; ++e) best_p[e] = 0.0f;
    for (int b = 0; b < T; ++b) {
        const float* rl = rlog + b * num_experts;
        if (use_sigmoid) {
            for (int e = 0; e < num_experts; ++e) {
                best_p[e] = std::max(best_p[e], 1.0f / (1.0f + std::exp(-rl[e])));
            }
        } else {
            float rmax = rl[0];
            for (int e = 1; e < num_experts; ++e) rmax = std::max(rmax, rl[e]);
            float probs[kMaxExperts];
            float psum = 0.0f;
            for (int e = 0; e < num_experts; ++e) {
                probs[e] = std::exp(rl[e] - rmax);
                psum += probs[e];
            }
            float inv = 1.0f / std::max(psum, 1e-12f);
            for (int e = 0; e < num_experts; ++e) {
                best_p[e] = std::max(best_p[e], probs[e] * inv);
            }
        }
    }
    int idx[kMaxExperts];
    for (int e = 0; e < num_experts; ++e) idx[e] = e;
    int k_clamped = std::max(0, std::min(K, num_experts));
    std::partial_sort(idx, idx + k_clamped, idx + num_experts,
                      [&](int a, int b) { return best_p[a] > best_p[b]; });
    int n = 0;
    for (int i = 0; i < k_clamped; ++i) {
        if (min_prob > 0.0f && best_p[idx[i]] < min_prob) break;
        out_idx[n++] = idx[i];
    }
    out_n = n;
}

// undertow stage0: routing replay (env UNDERTOW_REPLAY=trace.bin from the T=1 tracer).
struct SwReplay {
    std::vector<uint8_t> ids;   // [n_rec * 8]
    std::vector<float> w;       // [n_rec * 8]
    std::vector<uint8_t> layer; // [n_rec]
    size_t cur = 0;
    float pref_prec = -1.0f;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    static SwReplay* get() {
        static SwReplay* inst = []() -> SwReplay* {
            const char* p = getenv("UNDERTOW_REPLAY");
            if (!p) return nullptr;
            FILE* f = fopen(p, "rb");
            if (!f) return nullptr;
            auto* r = new SwReplay();
            uint8_t hdr[2];
            while (fread(hdr, 1, 2, f) == 2) {
                uint8_t e[8]; float ww[8];
                if (hdr[1] != 1 || fread(e, 1, 8, f) != 8 || fread(ww, 4, 8, f) != 8) break;
                r->layer.push_back(hdr[0]);
                r->ids.insert(r->ids.end(), e, e + 8);
                r->w.insert(r->w.end(), ww, ww + 8);
            }
            fclose(f);
            size_t n = r->layer.size() / 40 * 40;
            r->layer.resize(n); r->ids.resize(n * 8); r->w.resize(n * 8);
            if (const char* pp = getenv("UNDERTOW_PREF_PREC")) r->pref_prec = float(atof(pp));
            fprintf(stderr, "[undertow] replay %zu tokens from %s\n", n / 40, p);
            return n ? r : nullptr;
        }();
        return inst;
    }
    uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return uint32_t(rng); }
    void take(int l, int* out_e, float* out_w) {
        if (cur >= layer.size()) cur = 0;
        while (layer[cur] != l) cur = (cur + 1) % layer.size();
        for (int k = 0; k < 8; ++k) { out_e[k] = ids[cur * 8 + k]; out_w[k] = w[cur * 8 + k]; }
        cur++;
    }
    int predict_next(int K, int num_experts, int* out) {
        size_t c = cur < layer.size() ? cur : 0;
        int n = 0;
        for (int k = 0; k < 8 && n < K; ++k) {
            int e = ids[c * 8 + k];
            if (float(rnd() % 1000000) / 1e6f >= pref_prec) e = int(rnd() % uint32_t(num_experts));
            bool dup = false;
            for (int j = 0; j < n; ++j) dup |= (out[j] == e);
            if (!dup) out[n++] = e;
        }
        return n;
    }
};

int32_t argmax_logits(const float* lg, int vocab_size, std::vector<std::pair<int32_t, float>>* top5 = nullptr) {
    if (!top5) {
        int32_t best = 0;
        float bv = lg[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        }
        return best;
    }
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(6);
    for (int32_t i = 0; i < vocab_size; ++i) {
        float v = lg[i];
        if (top.size() < 5 || v > top.back().first) {
            top.push_back({v, i});
            std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
            if (top.size() > 5) top.pop_back();
        }
    }
    top5->clear();
    for (auto& kv : top) top5->push_back({kv.second, kv.first});
    return top[0].second;
}

}  // namespace

struct Engine::Impl {
    static constexpr int kStagingSlots = 128; // decode uses banks 0..31 & 32..63; wide prefill uses 0..127 (reclaimed via madvise!)
    static constexpr uint32_t kSlotAlign = 4096u;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    id<MTLIOFileHandle> experts_handle = nil;
    id<MTLSharedEvent> io_event = nil;
    uint64_t io_event_val = 0;
    id<MTLSharedEvent> pref_event = nil;
    uint64_t pref_event_val = 0;
    // Stage 2 pipeline: per layer the GPU signals router_event when the router logits are written, and waits on
    // ready_event before the routed experts; the CPU (or the miss IO) signals ready_event after resolving slots.
    // Command buffers are encoded one layer ahead, so the GPU never idles while the CPU encodes.
    id<MTLSharedEvent> router_event = nil;
    id<MTLSharedEvent> hits_event = nil;
    id<MTLSharedEvent> ready_event = nil;
    uint64_t route_seq = 0;
    ModelConfig cfg;
    static constexpr size_t kRouteStride = 2048;  // per-layer MoE params slot (fits MoeExpertParamsTN with 64 unique slots)
    id<MTLBuffer> b_route_params = nil;           // total_layer_slots * 2 x kRouteStride (phase 0 hits + phase 1 misses)
    id<MTLBuffer> b_route_indirect = nil;         // total_layer_slots * 2 x 16 B threadgroup counts for gate/up dispatch
    bool pipelined = true;                        // UNDERTOW_SYNC=1 selects the synchronous per-layer path
    // Diagnostic tap dump (UNDERTOW_TAP_DUMP=file, UNDERTOW_TAP_LAYERS=19,23,...): T=1 synchronous path only.
    // Per token: int32 token, int32 pos, then per tap layer L (in list order): streams before L [hc_width],
    // streams after L [hc_width], pre-attn mix of L [hidden], pre-attn mix of L+1 [hidden], final mix of
    // streams after L [hidden], all float32. Used to identify which target vector a draft model reads.
    FILE* tap_f = nullptr;
    FILE* moe_dump = nullptr;  // D33 UNDERTOW_MOE_DUMP=path: per T=1 layer, routed experts + MoE input (calibration)
    std::vector<int> tap_layers;
    std::vector<float> tap_rec;
    id<MTLBuffer> b_tapmix = nil;
    bool split_moe = true;                        // UNDERTOW_NO_SPLIT_MOE=1 disables Phase 0/1 Hit+Miss overlap
    bool gpu_route_enabled = true;                // UNDERTOW_NO_GPU_ROUTE=1 disables GPU router + 1-CB all-hit fast path
    bool pref_t4 = true;                          // UNDERTOW_PREF_T2_ONLY=1 restricts L->L+1 prefetch to T<=2
    int mma_min_t = 9;                            // UNDERTOW_MMA_MIN_T=4..16 threshold for 32x32 MMA dense GEMM (T<=8 faster via qmv_tn!)
    id<MTLBuffer> b_gpu_key_to_slot = nil;        // [total_layer_slots * num_experts] int16_t (ready RAM slots only!)
    id<MTLBuffer> b_gpu_slot_off_4k = nil;        // [total_cache_slots + kStagingSlots] uint32_t
    id<MTLBuffer> b_gpu_exp_fmt = nil;            // [experts_total_slots] uint8_t
    id<MTLBuffer> b_gpu_route_out = nil;          // [total_layer_slots] GpuRouteOut
    int resident_backbone_count = 0;              // number of backbone keys (< num_layers*num_experts) ready in gpu_k2s
    id<MTLComputePipelineState> p_gpu_router_resolve = nil;
    id<MTLComputePipelineState> p_gpu_rows_route = nil;     // D30 batched GPU routing (all experts resident)
    id<MTLBuffer> b_rows_ind = nil;                         // D30 [layers] x 2 indirect grids (gate-up, down)
    id<MTLBuffer> b_rows_route_exp = nil, b_rows_route_w = nil;
    bool rows_allhit = true;                                // UNDERTOW_ROWS_NO_ALLHIT=1 keeps the per-layer CPU route
    FILE* route_trace = nullptr;                            // UNDERTOW_ROUTE_TRACE=path: batched routing trace
    bool kv_q8 = true;                            // Q8 per-(pos,head) KV cache + 8-SG Split-KV FlashAttention
    bool use_split_sdpa = true;                   // UNDERTOW_OLD_SDPA=1 uses legacy barrier SDPA for A/B
    int prefill_chunk_t = kMaxPrefillT;           // UNDERTOW_PREFILL_T=4|16|32|128
    int tail_skip_rank = kMaxTopK;                // >= top_k = off (exact); < top_k = Turbo skip missed tail experts
    bool allow_draft_zero = true;                 // UNDERTOW_NO_SPEC_GOV=1 locks drafts >= 1
    std::atomic<uint64_t> io_lat_us{0};           // miss-IO latency (issue -> completion), overlaps GPU work
    bool rows_mode = false;                       // D30 batched decode: dense matmuls in fixed 4-row tn chunks
    static constexpr int kRowsPerPass = 8;        // D30 rows kernels: token rows per weight read
    bool lba_sort = true;                         // D30: issue miss reads in ascending file offset (UNDERTOW_NO_LBA_SORT=1)
    int prefetch_mode = 0; // 0=chained waitForEvent (measured fastest: 29.09 tok/s on Studio!)
    float prefetch_tau = 0.0f;

    // Pipelines (T=1 & Stage 4C Speed-of-Light 16B/8B Coalesced T=2/T<=4)
    id<MTLComputePipelineState> p_qmv_q8 = nil;
    id<MTLComputePipelineState> p_qmv_q4 = nil;
    id<MTLComputePipelineState> p_qmv_q6 = nil;
    id<MTLComputePipelineState> p_mv_bf16 = nil;
    id<MTLComputePipelineState> p_residual_add = nil;
    id<MTLComputePipelineState> p_add_bias_bf16 = nil;
    id<MTLComputePipelineState> p_qmv_q8_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q6_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q4_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q8_tn = nil;
    id<MTLComputePipelineState> p_qmv_q6_tn = nil;
    id<MTLComputePipelineState> p_qmv_q4_tn = nil;
    id<MTLComputePipelineState> p_mv_bf16_tn = nil;
    // D30 rows kernels, specialized for 1/2/4/8 rows per weight read: index 0..3 = 1, 2, 4, 8 rows
    id<MTLComputePipelineState> p_qmv_q4_rows[4] = {}, p_qmv_q6_rows[4] = {}, p_qmv_q8_rows[4] = {}, p_mv_bf16_rows[4] = {};
    static int rows_variant(int T) { return T <= 1 ? 0 : (T <= 2 ? 1 : (T <= 4 ? 2 : 3)); }
    id<MTLComputePipelineState> p_moe_gu = nil;
    id<MTLComputePipelineState> p_moe_down = nil;
    id<MTLComputePipelineState> p_moe_gu_t2_fast = nil;
    id<MTLComputePipelineState> p_moe_down_t2_fast = nil;
    id<MTLComputePipelineState> p_moe_gu_tn = nil;
    id<MTLComputePipelineState> p_moe_down_tn = nil;
    id<MTLComputePipelineState> p_had128 = nil;
    id<MTLComputePipelineState> p_had128_h_t1 = nil;
    id<MTLComputePipelineState> p_had128_h_tn = nil;
    id<MTLComputePipelineState> p_rms_grouped = nil;
    id<MTLComputePipelineState> p_silu_scale = nil;
    id<MTLComputePipelineState> p_hc_mix = nil;
    id<MTLComputePipelineState> p_df_tap = nil, p_df_norm = nil, p_df_rope = nil, p_df_conv = nil;
    id<MTLComputePipelineState> p_df_swiglu = nil, p_df_attn = nil, p_df_topk = nil;
    DFlash df;
    id<MTLComputePipelineState> p_hc_write = nil;
    id<MTLComputePipelineState> p_mtp_fuse = nil;
    id<MTLComputePipelineState> p_ple_gate = nil;
    id<MTLComputePipelineState> p_ple_conv = nil;
    id<MTLComputePipelineState> p_ple_conv_tn = nil;
    id<MTLComputePipelineState> p_ple_conv_replay = nil;
    id<MTLComputePipelineState> p_gdn_conv = nil;
    id<MTLComputePipelineState> p_gdn_conv_tn = nil;
    id<MTLComputePipelineState> p_gdn_conv_replay = nil;
    id<MTLComputePipelineState> p_gdn_step = nil;
    id<MTLComputePipelineState> p_gdn_step_tn = nil;
    id<MTLComputePipelineState> p_gdn_step_replay = nil;
    id<MTLComputePipelineState> p_gdn_norm = nil;
    id<MTLComputePipelineState> p_attn_q = nil;
    id<MTLComputePipelineState> p_attn_kv = nil;
    id<MTLComputePipelineState> p_attn_kv_q8 = nil;
    id<MTLComputePipelineState> p_attn_sdpa = nil;
    id<MTLComputePipelineState> p_attn_sdpa_split = nil;
    id<MTLComputePipelineState> p_attn_sdpa_split_q8 = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_argmax_conf = nil;
    id<MTLComputePipelineState> p_qmv_q4_idx = nil;
    id<MTLComputePipelineState> p_qmv_q6_idx = nil;
    id<MTLComputePipelineState> p_qmv_q8_idx = nil;
    id<MTLComputePipelineState> p_argmax_idx = nil;
    // Sprint 2A: Wide Batched Prefill (T <= 32) pipelines
    id<MTLComputePipelineState> p_qmm_q4_pf = nil;
    id<MTLComputePipelineState> p_qmm_q6_pf = nil;
    id<MTLComputePipelineState> p_qmm_q8_pf = nil;
    id<MTLComputePipelineState> p_mm_bf16_pf = nil;
    id<MTLComputePipelineState> p_ple_conv_pf = nil;
    id<MTLComputePipelineState> p_gdn_conv_pf = nil;
    id<MTLComputePipelineState> p_gdn_step_pf = nil;
    id<MTLComputePipelineState> p_moe_gu_pf = nil;
    id<MTLComputePipelineState> p_had128_h_pf = nil;
    id<MTLComputePipelineState> p_moe_down_pf = nil;
    id<MTLComputePipelineState> p_moe_reduce_pf = nil;

    // Resident buffer
    id<MTLBuffer> resident_buf = nil;
    uint64_t resident_bytes = 0;

    // Streaming files (F_NOCACHE)
    int embed_fd = -1;
    int ple_fd = -1;
    uint64_t embed_row_bytes = 0, embed_w_bytes = 0, embed_s_bytes = 0, embed_num_rows = 1;
    uint64_t ple_row_bytes = 0, ple_w_bytes = 0, ple_s_bytes = 0, ple_num_rows = 1;
    uint64_t expert_bytes = 0, cold_expert_bytes = 0, experts_total_slots = 1;
    uint64_t hot_slot_bytes = 0, cold_slot_bytes = 0;
    int expert_num = 256;
    ExpertField ef[9];
    ExpertField cf[9]; // Cold Hadamard-128 Q2/Q3 layout offsets (fmt==1)
    bool has_expert_index = false;
    std::vector<ExpertIndexEntry> expert_index;
    std::vector<uint8_t> embed_row_scratch;

    // Dual-Size Hot/Cold Expert Arena: packs Hot Q4 (1.69 MiB) and Cold H128 Q2/Q3 (1.06 MiB)
    // in the same RAM budget using 4096-byte slot stride (0 shader changes, +20% more slots!).
    bool dual_arena = false;
    int hot_slots = 0;
    int cold_slots = 0;
    int total_cache_slots = 0;
    int active_hot_slots = 0;
    int active_cold_slots = 0;
    std::vector<uint64_t> slot_byte_off;
    std::vector<uint32_t> slot_off_4k;

    uint32_t expert_fmt(uint64_t file_slot) const {
        if (has_expert_index && file_slot < expert_index.size()) return expert_index[file_slot].fmt;
        return 0u;
    }

    // D33: every expert byte that leaves the SSD goes through load_expert_io (misses, prefetch, warm start).
    mutable std::atomic<uint64_t> ssd_bytes{0}, ssd_reads{0}, ssd_cold_reads{0};
    void load_expert_io(id<MTLIOCommandBuffer> iocb, uint32_t dst_slot, uint64_t file_slot) const {
        uint64_t src_off = file_slot * expert_bytes;
        uint64_t len = expert_bytes;
        if (has_expert_index && file_slot < expert_index.size()) {
            src_off = expert_index[file_slot].offset;
            len = expert_index[file_slot].nbytes;
            if (expert_index[file_slot].fmt != 0u) ssd_cold_reads.fetch_add(1, std::memory_order_relaxed);
        }
        ssd_bytes.fetch_add(len, std::memory_order_relaxed);
        ssd_reads.fetch_add(1, std::memory_order_relaxed);
        [iocb loadBuffer:b_exp_pool
                  offset:size_t(slot_byte_off[dst_slot])
                    size:len
            sourceHandle:experts_handle
      sourceHandleOffset:src_off];
    }

    // Scan-Resistant Frequency-Admitted Zero-Copy Expert Cache
    // Slots [0 .. total_cache_slots-1]: persistent cache (hot [0..hot_slots), cold [hot_slots..total_cache_slots))
    // Slots [total_cache_slots .. total_cache_slots+63]: 64 transient staging slots (double-buffered 2x32 for T<=4 L->L+1 prefetch!)
    int cache_slots = 0;
    // L->L+1 prefetch depth K (candidates from the predicted router; up to K uncached ones are loaded).
    // prefetch_k < 0 (default): K is a knob of the online tuner (online_tuner.h), measured by ms per token;
    // 0 = off; > 0 = fixed K. MTP draft depth is the tuner's other knob when the caller asks for auto (<= 0).
    int prefetch_k = -1;
    static constexpr int kPrefMax = 16;  // max prefetched candidates per layer (fits easily in 32-slot staging bank)
    undertow::OnlineTuner tuner;
    int knob_prefk = -1, knob_drafts = -1;
    int cur_prefk() const { return prefetch_k >= 0 ? std::min(prefetch_k, int(kPrefMax)) : tuner.value(knob_prefk); }
    void ensure_knobs(bool auto_drafts) {
        if (prefetch_k < 0 && knob_prefk < 0) knob_prefk = tuner.add(1, kPrefMax, std::min(cfg.top_k, int(kPrefMax)));
        if (auto_drafts && mtp.enabled && knob_drafts < 0) knob_drafts = tuner.add(allow_draft_zero ? 0 : 1, 3, 1);
    }
    id<MTLBuffer> b_exp_pool = nil;
    std::vector<int32_t> slot_key;
    std::vector<int16_t> key_to_slot;
    std::vector<uint16_t> key_freq;
    std::vector<uint32_t> session_freq;
    std::vector<uint32_t> key_last_tok;
    uint32_t total_steps_seen = 0;
    std::string profile_path;
    int warm_loaded_slots = 0;
    double warm_load_ms = 0.0;
    bool lru_mode = false;
    bool lru_hot = false;
    bool lru_cold = false;
    double ws_ema = 328.0;  // distinct experts per decode step, smoothed (initialized on load from cfg)
    double ws_hot_ema = 197.0;
    double ws_cold_ema = 131.0;
    int step_ws = 0;                          // distinct experts resolved since the last step started
    int step_ws_hot = 0;
    int step_ws_cold = 0;
    int active_slots = 0;                 // slots [0, active_slots) are usable; the rest are returned to the OS
    std::unique_ptr<undertow::MemoryGovernor> governor;
    uint8_t* pool_mem = nullptr;          // anonymous VM behind b_exp_pool, so slot pages can be given back

    void choose_policy() {
        const char* pol = getenv("UNDERTOW_CACHE_POLICY");
        if (pol) {
            bool is_lru = strcmp(pol, "lru") == 0;
            lru_mode = lru_hot = lru_cold = is_lru;
            return;
        }
        if (dual_arena) {
            // Partitioned arenas see higher relative variance on T=3..4 spikes; keep a wider LFU safety margin
            // so neither sub-arena thrashes cyclically (Belady) near its working set.
            lru_hot  = lru_hot  ? (active_hot_slots  >= ws_hot_ema  * 1.15) : (active_hot_slots  >= ws_hot_ema  * 1.25);
            lru_cold = lru_cold ? (active_cold_slots >= ws_cold_ema * 1.15) : (active_cold_slots >= ws_cold_ema * 1.25);
            lru_mode = lru_hot && lru_cold;
        } else {
            lru_mode = lru_mode ? active_slots >= ws_ema * 0.95 : active_slots >= ws_ema * 1.05;  // hysteresis
            lru_hot = lru_cold = lru_mode;
        }
    }

    void set_gpu_k2s(int key, int16_t slot) {
        if (!b_gpu_key_to_slot || key < 0) return;
        int16_t* g = static_cast<int16_t*>([b_gpu_key_to_slot contents]);
        const int backbone_keys = cfg.num_layers * cfg.num_experts;
        int16_t old_v = g[key];
        if (old_v == slot) return;
        if (key < backbone_keys) {
            if (old_v < 0 && slot >= 0) resident_backbone_count++;
            else if (old_v >= 0 && slot < 0) resident_backbone_count--;
        }
        g[key] = slot;
    }

    int16_t get_gpu_k2s(int key) const {
        if (!b_gpu_key_to_slot || key < 0) return -1;
        const int16_t* g = static_cast<const int16_t*>([b_gpu_key_to_slot contents]);
        return g[key];
    }

    void encode_gpu_router_resolve(id<MTLComputeCommandEncoder> enc, int l, int T) {
        GpuRouteDesc d{};
        d.layer = uint32_t(l);
        d.T = uint32_t(T);
        d.num_experts = uint32_t(cfg.num_experts);
        d.top_k = uint32_t(cfg.top_k);
        d.router_flags = (cfg.router_norm_topk ? 1u : 0u)
                       | (cfg.router_sigmoid ? 2u : 0u)
                       | (cfg.router_top_k_first ? 4u : 0u);
        d.expert_stride = kSlotAlign;
        d.hidden_dim = uint32_t(cfg.hidden_size);
        d.moe_inter = uint32_t(cfg.moe_inter);
        d.group_size = uint32_t(cfg.expert_group_size);
        d.moe_flags = moe_flags();
        d.gu_tgs = uint32_t((cfg.moe_inter + 3) / 4);
        d.total_slots_mod = uint32_t(experts_total_slots);
        d.gw_off = uint32_t(ef[0].offset); d.gs_off = uint32_t(ef[1].offset); d.gb_off = uint32_t(ef[2].offset);
        d.uw_off = uint32_t(ef[3].offset); d.us_off = uint32_t(ef[4].offset); d.ub_off = uint32_t(ef[5].offset);
        d.dw_off = uint32_t(ef[6].offset); d.ds_off = uint32_t(ef[7].offset); d.db_off = uint32_t(ef[8].offset);
        d.c_gw_off = uint32_t(cf[0].offset); d.c_gs_off = uint32_t(cf[1].offset); d.c_gb_off = uint32_t(cf[2].offset);
        d.c_uw_off = uint32_t(cf[3].offset); d.c_us_off = uint32_t(cf[4].offset); d.c_ub_off = uint32_t(cf[5].offset);
        d.c_dw_off = uint32_t(cf[6].offset); d.c_ds_off = uint32_t(cf[7].offset); d.c_db_off = uint32_t(cf[8].offset);

        const size_t slot0 = size_t(2 * l);
        [enc setComputePipelineState:p_gpu_router_resolve];
        [enc setBuffer:b_router offset:0 atIndex:0];
        [enc setBuffer:b_gpu_key_to_slot offset:0 atIndex:1];
        [enc setBuffer:b_gpu_slot_off_4k offset:0 atIndex:2];
        [enc setBuffer:b_gpu_exp_fmt offset:0 atIndex:3];
        [enc setBuffer:b_route_params offset:slot0 * kRouteStride atIndex:4];
        [enc setBuffer:b_route_indirect offset:slot0 * 16 atIndex:5];
        [enc setBuffer:b_gpu_route_out offset:size_t(l) * sizeof(GpuRouteOut) atIndex:6];
        [enc setBytes:&d length:sizeof(d) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Apply the governor's target between tokens: nothing reads or DMAs into the pool at this point.
    void apply_budget() {
        if (!governor) return;
        int t = std::min(governor->target(), cache_slots);
        if (dual_arena) {
            double ratio = (cache_slots > 0) ? (double(t) / double(cache_slots)) : 1.0;
            int nh = std::max(1, std::min(hot_slots, int(std::round(hot_slots * ratio))));
            int nc = std::max(1, std::min(cold_slots, int(std::round(cold_slots * ratio))));
            if (nh == active_hot_slots && nc == active_cold_slots) return;
            if (nh < active_hot_slots) {
                for (int s = nh; s < active_hot_slots; ++s) {
                    if (slot_key[s] >= 0) { set_gpu_k2s(slot_key[s], -1); key_to_slot[slot_key[s]] = -1; slot_key[s] = -1; }
                }
                madvise(pool_mem + slot_byte_off[nh], size_t(active_hot_slots - nh) * hot_slot_bytes, MADV_FREE_REUSABLE);
            } else if (nh > active_hot_slots) {
                madvise(pool_mem + slot_byte_off[active_hot_slots], size_t(nh - active_hot_slots) * hot_slot_bytes, MADV_FREE_REUSE);
            }
            if (nc < active_cold_slots) {
                for (int s = hot_slots + nc; s < hot_slots + active_cold_slots; ++s) {
                    if (slot_key[s] >= 0) { set_gpu_k2s(slot_key[s], -1); key_to_slot[slot_key[s]] = -1; slot_key[s] = -1; }
                }
                madvise(pool_mem + slot_byte_off[hot_slots + nc], size_t(active_cold_slots - nc) * cold_slot_bytes, MADV_FREE_REUSABLE);
            } else if (nc > active_cold_slots) {
                madvise(pool_mem + slot_byte_off[hot_slots + active_cold_slots], size_t(nc - active_cold_slots) * cold_slot_bytes, MADV_FREE_REUSE);
            }
            active_hot_slots = nh;
            active_cold_slots = nc;
            active_slots = nh + nc;
            choose_policy();
            return;
        }
        if (t == active_slots) return;
        if (t < active_slots) {
            for (int s = t; s < active_slots; ++s) {
                if (slot_key[s] >= 0) { set_gpu_k2s(slot_key[s], -1); key_to_slot[slot_key[s]] = -1; slot_key[s] = -1; }
            }
            madvise(pool_mem + slot_byte_off[t], size_t(active_slots - t) * hot_slot_bytes, MADV_FREE_REUSABLE);
        } else {
            madvise(pool_mem + slot_byte_off[active_slots], size_t(t - active_slots) * hot_slot_bytes, MADV_FREE_REUSE);
        }
        active_hot_slots = t;
        active_slots = t;
        choose_policy();
    }
    std::vector<uint64_t> slot_stamp;   // LRU recency per cache slot
    uint64_t access_clock = 0;

    // Cache slot for `key` (layer*kExperts+expert), evicting per policy, or -1 if the policy refuses admission.
    // In dual_arena mode, hot (fmt==0) experts live in [0..active_hot_slots) and cold (fmt==1) experts live in
    // [hot_slots..hot_slots+active_cold_slots), so cold misses can NEVER evict hot Q4 experts.
    int admit_to_cache(int key, const uint32_t* busy, int n_busy) {
        int s_begin = 0, s_end = active_slots;
        bool use_lru = lru_mode;
        if (dual_arena) {
            uint32_t fmt = expert_fmt(uint64_t(key) % experts_total_slots);
            if (fmt == 0u) {
                s_begin = 0;
                s_end = active_hot_slots;
                use_lru = lru_hot;
            } else {
                s_begin = hot_slots;
                s_end = hot_slots + active_cold_slots;
                use_lru = lru_cold;
            }
        }
        if (s_end <= s_begin) return -1;
        int victim = -1;
        if (use_lru) {
            uint64_t best = UINT64_MAX;
            for (int s = s_begin; s < s_end; ++s) {
                bool is_busy = false;
                for (int j = 0; j < n_busy; ++j) if (busy[j] == uint32_t(s)) { is_busy = true; break; }
                if (is_busy) continue;
                if (slot_key[s] < 0) { victim = s; break; }
                if (slot_stamp[s] < best) { best = slot_stamp[s]; victim = s; }
            }
        } else {
            uint16_t best_freq = 65535;
            uint32_t best_last = 0xFFFFFFFFu;
            for (int s = s_begin; s < s_end; ++s) {
                bool is_busy = false;
                for (int j = 0; j < n_busy; ++j) if (busy[j] == uint32_t(s)) { is_busy = true; break; }
                if (is_busy) continue;
                int32_t ck = slot_key[s];
                if (ck < 0) { victim = s; best_freq = 0; break; }
                if (key_freq[ck] < best_freq || (key_freq[ck] == best_freq && key_last_tok[ck] < best_last)) {
                    best_freq = key_freq[ck]; best_last = key_last_tok[ck]; victim = s;
                }
            }
            if (victim >= 0 && slot_key[victim] >= 0 && !(key_freq[key] > best_freq)) victim = -1;
        }
        if (victim < 0) return -1;
        if (slot_key[victim] >= 0) {
            set_gpu_k2s(slot_key[victim], -1);
            key_to_slot[slot_key[victim]] = -1;
        }
        slot_key[victim] = key;
        key_to_slot[key] = int16_t(victim);
        slot_stamp[victim] = ++access_clock;
        return victim;
    }

    // O(1) busy-flag variant of admit_to_cache for wide prefill (up to 256 unique experts per layer).
    // Pass force_lfu=true when the wide chunk's working set exceeds active_slots, preventing cyclic Belady thrashing!
    int admit_to_cache_fast(int key, const uint8_t* busy_flag, bool force_lfu = false) {
        int s_begin = 0, s_end = active_slots;
        bool use_lru = force_lfu ? false : lru_mode;
        if (dual_arena) {
            uint32_t fmt = expert_fmt(uint64_t(key) % experts_total_slots);
            if (fmt == 0u) {
                s_begin = 0; s_end = active_hot_slots; use_lru = force_lfu ? false : lru_hot;
            } else {
                s_begin = hot_slots; s_end = hot_slots + active_cold_slots; use_lru = force_lfu ? false : lru_cold;
            }
        }
        if (s_end <= s_begin) return -1;
        int victim = -1;
        if (use_lru) {
            uint64_t best = UINT64_MAX;
            for (int s = s_begin; s < s_end; ++s) {
                if (busy_flag[s]) continue;
                if (slot_key[s] < 0) { victim = s; break; }
                if (slot_stamp[s] < best) { best = slot_stamp[s]; victim = s; }
            }
        } else {
            uint16_t best_freq = 65535;
            uint32_t best_last = 0xFFFFFFFFu;
            for (int s = s_begin; s < s_end; ++s) {
                if (busy_flag[s]) continue;
                int32_t ck = slot_key[s];
                if (ck < 0) { victim = s; best_freq = 0; break; }
                if (key_freq[ck] < best_freq || (key_freq[ck] == best_freq && key_last_tok[ck] < best_last)) {
                    best_freq = key_freq[ck]; best_last = key_last_tok[ck]; victim = s;
                }
            }
            if (victim >= 0 && slot_key[victim] >= 0 && !(key_freq[key] > best_freq)) victim = -1;
        }
        if (victim < 0) return -1;
        if (slot_key[victim] >= 0) {
            set_gpu_k2s(slot_key[victim], -1);
            key_to_slot[slot_key[victim]] = -1;
        }
        slot_key[victim] = key;
        key_to_slot[key] = int16_t(victim);
        slot_stamp[victim] = ++access_clock;
        return victim;
    }

    // Model weights directory
    std::unordered_map<std::string, TensorLoc> locs;
    std::vector<LayerWeights> layers;
    PleWeights ple;
    HcWeights final_mixer;
    TensorLoc final_norm; // Standard Pre-Norm GQA-MoE final RMSNorm
    QProj lm_head;
    MtpWeights mtp;
    int32_t eos_id = 248044;

    // Persistent inference state (Ping-Pong [2] banks + FP16 replay trace for ZERO-EXTRA-RAM T<=4 rollback!)
    int max_seq = 1024;
    int pos = 0;
    int mtp_pos = 0;
    int cur_bank = 0;
    std::vector<int64_t> ple_hist;
    std::vector<int32_t> tok_history; // for 0.001 ms Suffix / N-gram speculative lookup
    id<MTLBuffer> ple_conv_state[2] = {nil, nil};
    std::vector<id<MTLBuffer>> gdn_conv_states[2];
    std::vector<id<MTLBuffer>> gdn_states[2];
    id<MTLBuffer> b_ple_trace = nil;
    id<MTLBuffer> b_gdn_qkv_trace = nil;
    id<MTLBuffer> b_gdn_conv_trace = nil;
    id<MTLBuffer> b_gdn_ab_trace = nil;
    std::vector<id<MTLBuffer>> k_caches;
    std::vector<id<MTLBuffer>> v_caches;
    std::vector<id<MTLBuffer>> k_scales;
    std::vector<id<MTLBuffer>> v_scales;
    id<MTLBuffer> mtp_k_cache = nil;
    id<MTLBuffer> mtp_v_cache = nil;
    id<MTLBuffer> mtp_k_scale = nil;
    id<MTLBuffer> mtp_v_scale = nil;
    std::vector<int> gdn_idx;
    std::vector<int> attn_idx;

    // Sprint 1C: Zero-Extra-RAM FlashHead dynamic script-aware draft vocab for MTP
    bool flash_head_ready = false;
    uint8_t active_script_mask = 0;
    std::vector<uint8_t> tok_script;               // [kVocab] bit0=Cyrillic, bit1=CJK, bit2=other non-ASCII, bit3=ASCII-ext (>=32K)
    std::vector<uint32_t> script_buckets[4];       // token IDs >= 32768 per script bucket
    std::vector<uint32_t> draft_vocab_ids;
    std::vector<uint8_t> draft_vocab_bits;         // bitset [kVocab]
    int draft_vocab_count = 0;
    id<MTLBuffer> b_draft_vocab_ids = nil;         // [kVocab] uint32

    // Large snapshot arrays live in their own anonymous mappings, so dropping a snapshot unmaps its pages at once
    // (freed malloc blocks of this size would stay in the process footprint until memory pressure).
    template <class T> struct VmAlloc {
        using value_type = T;
        VmAlloc() = default;
        template <class U> VmAlloc(const VmAlloc<U>&) {}
        static constexpr size_t kMin = size_t(64) << 10;
        T* allocate(size_t n) {
            const size_t b = n * sizeof(T);
            if (b < kMin) return static_cast<T*>(::operator new(b));
            void* p = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            return static_cast<T*>(p);
        }
        void deallocate(T* p, size_t n) {
            const size_t b = n * sizeof(T);
            if (b < kMin) ::operator delete(p); else munmap(p, b);
        }
        template <class U> bool operator==(const VmAlloc<U>&) const { return true; }
        template <class U> bool operator!=(const VmAlloc<U>&) const { return false; }
    };
    using VmBytes = std::vector<uint8_t, VmAlloc<uint8_t>>;
    using VmFloats = std::vector<float, VmAlloc<float>>;

    // Sprint 1C: Prefix State Cache (KV + GDN + PLE Conv + MTP KV exact reuse)
    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        int pos = 0;
        int mtp_pos = 0;
        int64_t ple_hist[2] = {};
        VmBytes ple_conv;
        std::vector<VmBytes> gdn_conv;
        std::vector<VmBytes> gdn_state;
        std::vector<float> last_hidden;
        std::vector<VmBytes> k_data;
        std::vector<VmBytes> v_data;
        std::vector<VmFloats> k_sc;
        std::vector<VmFloats> v_sc;
        VmBytes mtp_k_data, mtp_v_data;
        VmFloats mtp_k_sc, mtp_v_sc;
    };
    bool prefix_cache_enabled = false;
    size_t spec_pf_start = 0;                      // D31: prefill_and_spec continues a restored slot anchor from here
    std::function<void(size_t)> spec_pf_hook;      // D31: called with the end of every prefill chunk
    PrefixSnapshot prefix_snap;
    int prefix_cache_hits_count = 0;

    // Fixed scratch buffers (sized for kMaxT=4!)
    id<MTLBuffer> b_hyper = nil;      // [4, 8192]
    id<MTLBuffer> b_normed = nil;     // [4, 8192]
    id<MTLBuffer> b_mix_low = nil;    // [4, 256]
    id<MTLBuffer> b_mix_up = nil;     // [4, 8192]
    id<MTLBuffer> b_inj = nil;        // [4, 4]
    id<MTLBuffer> b_mixed = nil;      // [4, 2048]
    id<MTLBuffer> b_mixed_had = nil;  // [4, 2048] H128-rotated b_mixed for cold experts
    id<MTLBuffer> b_branch = nil;     // [4, 2048]
    id<MTLBuffer> b_ple_emb = nil;    // [4, 2048]
    id<MTLBuffer> b_ple_k = nil;      // [4, 8192]
    id<MTLBuffer> b_ple_q = nil;      // [4, 8192]
    id<MTLBuffer> b_ple_v = nil;      // [4, 2048]
    id<MTLBuffer> b_ple_gv = nil;     // [4, 8192]
    id<MTLBuffer> b_ple_gn = nil;     // [4, 8192]
    id<MTLBuffer> b_qkv = nil;        // [4, 8192]
    id<MTLBuffer> b_conv_out = nil;   // [4, 8192]
    id<MTLBuffer> b_z = nil;          // [4, 4096]
    id<MTLBuffer> b_a = nil;          // [4, 32]
    id<MTLBuffer> b_b = nil;          // [4, 32]
    id<MTLBuffer> b_gdn_y = nil;      // [4, 4096]
    id<MTLBuffer> b_q_proj = nil;     // [4, 8192]
    id<MTLBuffer> b_q = nil;          // [4, 4096]
    id<MTLBuffer> b_gate = nil;       // [4, 4096]
    id<MTLBuffer> b_k = nil;          // [4, 512]
    id<MTLBuffer> b_v = nil;          // [4, 512]
    id<MTLBuffer> b_attn_out = nil;   // [4, 4096]
    id<MTLBuffer> b_router = nil;     // [4, 256]
    id<MTLBuffer> b_pred_mixed = nil; // [4, 2048] cross-layer speculative prefetch hc mixed
    id<MTLBuffer> b_pred_router = nil;// [4, 256] cross-layer speculative prefetch router logits
    id<MTLBuffer> b_sh_g = nil;       // [4, 512]
    id<MTLBuffer> b_sh_u = nil;       // [4, 512]
    id<MTLBuffer> b_sh_h = nil;       // [4, 512]
    id<MTLBuffer> b_sh_y = nil;       // [4, 2048]
    id<MTLBuffer> b_sh_gate = nil;    // [4, 1]
    id<MTLBuffer> b_ex_h_all = nil;   // [32 * 4, 512] (256 KiB)
    id<MTLBuffer> b_logits = nil;     // [4, 248320]
    id<MTLBuffer> b_argmax_ids = nil; // [4] int32
    id<MTLBuffer> b_argmax_probs = nil;// [4] float
    // MTP fusion scratch
    id<MTLBuffer> b_mtp_emb = nil;    // [4, 2048]
    id<MTLBuffer> b_mtp_enorm = nil;  // [4, 2048]
    id<MTLBuffer> b_mtp_eproj = nil;  // [4, 2048]
    id<MTLBuffer> b_mtp_hnorm = nil;  // [4, 8192]
    id<MTLBuffer> b_mtp_hproj = nil;  // [4, 8192]
    id<MTLBuffer> b_mtp_hyper = nil;  // [4, 8192]
    id<MTLBuffer> b_mtp_chain_h = nil;// [1, 8192] saved last MTP output hidden for chaining
    // Saved copy of main model's b_hyper (needed to feed MTP after main pass)
    id<MTLBuffer> b_saved_hyper = nil;// [32, 8192]
    // Sprint 2A: Wide Prefill Expert-Grouped MoE scratch (2.5 MiB total)
    id<MTLBuffer> b_pf_meta = nil;    // sizeof(MoePrefillMeta) (~7 KiB)
    id<MTLBuffer> b_pf_h = nil;       // [32 * 8, 512] FP32 (512 KiB)
    id<MTLBuffer> b_pf_y = nil;       // [32 * 8, 2048] FP32 (2.0 MiB)

    ~Impl() {
        if (route_trace) fclose(route_trace);
        save_expert_profile();
        if (embed_fd >= 0) close(embed_fd);
        if (ple_fd >= 0) close(ple_fd);
    }

    struct ProfileHeader {
        uint32_t magic;
        uint32_t num_keys;
        uint32_t sessions;
        uint32_t reserved;
    };
    static constexpr uint32_t kProfileMagic = 0x55545031u; // "UTP1"

    void save_expert_profile() {
        if (profile_path.empty() || total_steps_seen < 8 || getenv("UNDERTOW_NO_PROFILE_SAVE")) return;
        const uint32_t kNumKeys = uint32_t(cfg.total_layer_slots * cfg.num_experts);
        if (kNumKeys == 0 || session_freq.size() < kNumKeys) return;
        std::vector<float> scores(kNumKeys, 0.0f);
        uint32_t sessions = 0;
        if (FILE* fp = fopen(profile_path.c_str(), "rb")) {
            ProfileHeader hdr{};
            if (fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == kProfileMagic && hdr.num_keys > 0 && hdr.num_keys <= kNumKeys * 2) {
                uint32_t nread = std::min(hdr.num_keys, kNumKeys);
                if (fread(scores.data(), sizeof(float), nread, fp) == nread) {
                    sessions = hdr.sessions;
                }
            }
            fclose(fp);
        }
        bool any = false;
        for (uint32_t k = 0; k < kNumKeys; ++k) {
            if (session_freq[k] > 0) any = true;
            scores[k] = scores[k] * 0.75f + float(session_freq[k]);
        }
        if (!any) return;
        std::string tmp = profile_path + ".tmp";
        if (FILE* fp = fopen(tmp.c_str(), "wb")) {
            ProfileHeader hdr{kProfileMagic, kNumKeys, sessions + 1, 0};
            bool ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
                      (fwrite(scores.data(), sizeof(float), kNumKeys, fp) == kNumKeys);
            fclose(fp);
            if (ok) rename(tmp.c_str(), profile_path.c_str());
            else remove(tmp.c_str());
        }
        std::fill(session_freq.begin(), session_freq.end(), 0u);
    }

    void load_flash_head_index(const std::string& bundle_dir) {
        flash_head_ready = false;
        draft_vocab_count = 0;
        active_script_mask = 0;
        if (getenv("UNDERTOW_NO_FLASHHEAD") || !mtp.enabled) return;
        std::string tpath = bundle_dir + "/tiktoken.model";
        std::ifstream f(tpath);
        if (!f.is_open()) return;
        tok_script.assign(size_t(cfg.vocab_size), 0);
        for (int s = 0; s < 4; ++s) script_buckets[s].clear();
        std::string line;
        uint8_t raw[1024];
        int parsed = 0;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0) continue;
            long rank = strtol(line.c_str() + sp + 1, nullptr, 10);
            if (rank < 0 || rank >= cfg.vocab_size) continue;
            size_t n = decode_b64_fh(line.data(), sp, raw, sizeof(raw));
            uint8_t sm = classify_utf8_scripts(raw, n);
            if (sm == 0u && rank >= 32768 && rank < 98304) sm = 8u;
            tok_script[rank] = sm;
            if (rank >= 32768) {
                for (int s = 0; s < 4; ++s) {
                    if (sm & (1u << s)) script_buckets[s].push_back(uint32_t(rank));
                }
            }
            parsed++;
        }
        if (parsed > 32768) {
            flash_head_ready = true;
            draft_vocab_bits.assign(size_t((cfg.vocab_size + 7) / 8), 0);
        }
    }

    void reset_draft_vocab() {
        active_script_mask = 0;
        draft_vocab_ids.clear();
        draft_vocab_count = 0;
        if (!draft_vocab_bits.empty()) std::fill(draft_vocab_bits.begin(), draft_vocab_bits.end(), 0);
    }

    void update_draft_vocab_from_tokens(const int32_t* toks, size_t n_toks) {
        if (!flash_head_ready || !b_draft_vocab_ids) return;
        uint8_t new_scripts = 0;
        bool need_extra = false;
        for (size_t i = 0; i < n_toks; ++i) {
            int32_t t = toks[i];
            if (t < 0 || t >= cfg.vocab_size) continue;
            new_scripts |= tok_script[t];
            if (draft_vocab_count > 0 && !(draft_vocab_bits[t >> 3] & (1u << (t & 7)))) need_extra = true;
        }
        bool need_init = (draft_vocab_count == 0);
        uint8_t added_scripts = new_scripts & ~active_script_mask;
        if (!need_init && added_scripts == 0 && !need_extra) return;

        auto mark_add = [&](uint32_t id) {
            if (id >= uint32_t(cfg.vocab_size)) return;
            uint8_t bit = uint8_t(1u << (id & 7u));
            if (!(draft_vocab_bits[id >> 3] & bit)) {
                draft_vocab_bits[id >> 3] |= bit;
                draft_vocab_ids.push_back(id);
            }
        };

        if (need_init) {
            draft_vocab_ids.clear();
            draft_vocab_ids.reserve(98304);
            std::fill(draft_vocab_bits.begin(), draft_vocab_bits.end(), 0);
            const uint32_t base_n = std::min<uint32_t>(32768u, uint32_t(cfg.vocab_size));
            for (uint32_t id = 0; id < base_n; ++id) mark_add(id);
            uint32_t sp_start = uint32_t(std::max<int32_t>(0, std::min<int32_t>(eos_id, cfg.vocab_size - 256)));
            for (uint32_t id = sp_start; id < uint32_t(cfg.vocab_size); ++id) mark_add(id);
            if ((new_scripts & 7u) == 0u) new_scripts |= 8u;
            added_scripts = new_scripts;
        }
        for (int s = 0; s < 4; ++s) {
            if (added_scripts & (1u << s)) {
                for (uint32_t id : script_buckets[s]) mark_add(id);
            }
        }
        active_script_mask |= added_scripts;
        for (size_t i = 0; i < n_toks; ++i) {
            if (toks[i] >= 0 && toks[i] < cfg.vocab_size) mark_add(uint32_t(toks[i]));
        }
        std::sort(draft_vocab_ids.begin(), draft_vocab_ids.end());
        draft_vocab_count = int(draft_vocab_ids.size());
        std::memcpy([b_draft_vocab_ids contents], draft_vocab_ids.data(), size_t(draft_vocab_count) * sizeof(uint32_t));
    }

    // Copy of the bound sequence state: position, PLE history + conv, GDN conv + recurrent states, KV rows [0, pos)
    // and (with_mtp) the MTP head's KV rows [0, mtp_pos). Used by the single-sequence prefix cache, the D31 prefix
    // store and slot forks. Heap vectors, so dropping a snapshot gives its pages back.
    void capture_bound(PrefixSnapshot& s, bool with_mtp) {
        s.pos = pos;
        s.mtp_pos = with_mtp ? mtp_pos : 0;
        s.ple_hist[0] = ple_hist[0];
        s.ple_hist[1] = ple_hist[1];
        s.ple_conv.clear();
        if (cfg.has_ple && ple_conv_state[cur_bank]) {
            size_t n = [ple_conv_state[cur_bank] length];
            s.ple_conv.resize(n);
            std::memcpy(s.ple_conv.data(), [ple_conv_state[cur_bank] contents], n);
        }
        const size_t ng = gdn_conv_states[cur_bank].size();
        s.gdn_conv.resize(ng);
        s.gdn_state.resize(ng);
        for (size_t i = 0; i < ng; ++i) {
            size_t nc = [gdn_conv_states[cur_bank][i] length];
            s.gdn_conv[i].resize(nc);
            std::memcpy(s.gdn_conv[i].data(), [gdn_conv_states[cur_bank][i] contents], nc);
            size_t ns = [gdn_states[cur_bank][i] length];
            s.gdn_state[i].resize(ns);
            std::memcpy(s.gdn_state[i].data(), [gdn_states[cur_bank][i] contents], ns);
        }
        const size_t elem_sz = kv_q8 ? sizeof(int8_t) : sizeof(uint16_t);
        const size_t row_bytes = size_t(cfg.attn_head_dim) * elem_sz;
        auto grab = [&](id<MTLBuffer> c, id<MTLBuffer> sc, int n, VmBytes& d, VmFloats& dsc) {
            d.resize(size_t(cfg.attn_kv_heads) * n * row_bytes);
            const uint8_t* src = static_cast<const uint8_t*>([c contents]);
            for (int h = 0; h < cfg.attn_kv_heads; ++h)
                std::memcpy(d.data() + size_t(h) * n * row_bytes, src + size_t(h) * max_seq * row_bytes, size_t(n) * row_bytes);
            dsc.clear();
            if (kv_q8 && sc) {
                dsc.resize(size_t(cfg.attn_kv_heads) * n);
                const float* ss = static_cast<const float*>([sc contents]);
                for (int h = 0; h < cfg.attn_kv_heads; ++h)
                    std::memcpy(dsc.data() + size_t(h) * n, ss + size_t(h) * max_seq, size_t(n) * sizeof(float));
            }
        };
        const size_t na = k_caches.size();
        s.k_data.resize(na); s.v_data.resize(na); s.k_sc.resize(na); s.v_sc.resize(na);
        for (size_t i = 0; i < na; ++i) {
            grab(k_caches[i], kv_q8 ? k_scales[i] : nil, pos, s.k_data[i], s.k_sc[i]);
            grab(v_caches[i], kv_q8 ? v_scales[i] : nil, pos, s.v_data[i], s.v_sc[i]);
        }
        s.mtp_k_data.clear(); s.mtp_v_data.clear(); s.mtp_k_sc.clear(); s.mtp_v_sc.clear();
        if (with_mtp && mtp.enabled && mtp_k_cache && mtp_pos > 0) {
            grab(mtp_k_cache, mtp_k_scale, mtp_pos, s.mtp_k_data, s.mtp_k_sc);
            grab(mtp_v_cache, mtp_v_scale, mtp_pos, s.mtp_v_data, s.mtp_v_sc);
        }
    }

    void restore_bound(const PrefixSnapshot& s) {
        pos = s.pos;
        mtp_pos = s.mtp_pos;
        ple_hist[0] = s.ple_hist[0];
        ple_hist[1] = s.ple_hist[1];
        tok_history = s.tokens;
        tok_history.resize(size_t(s.pos));
        if (cfg.has_ple && ple_conv_state[cur_bank] && !s.ple_conv.empty())
            std::memcpy([ple_conv_state[cur_bank] contents], s.ple_conv.data(), s.ple_conv.size());
        for (size_t i = 0; i < s.gdn_conv.size(); ++i) {
            std::memcpy([gdn_conv_states[cur_bank][i] contents], s.gdn_conv[i].data(), s.gdn_conv[i].size());
            std::memcpy([gdn_states[cur_bank][i] contents], s.gdn_state[i].data(), s.gdn_state[i].size());
        }
        const size_t elem_sz = kv_q8 ? sizeof(int8_t) : sizeof(uint16_t);
        const size_t row_bytes = size_t(cfg.attn_head_dim) * elem_sz;
        auto put = [&](id<MTLBuffer> c, id<MTLBuffer> sc, int n, const VmBytes& d, const VmFloats& dsc) {
            uint8_t* dst = static_cast<uint8_t*>([c contents]);
            for (int h = 0; h < cfg.attn_kv_heads; ++h)
                std::memcpy(dst + size_t(h) * max_seq * row_bytes, d.data() + size_t(h) * n * row_bytes, size_t(n) * row_bytes);
            if (kv_q8 && sc && !dsc.empty()) {
                float* ss = static_cast<float*>([sc contents]);
                for (int h = 0; h < cfg.attn_kv_heads; ++h)
                    std::memcpy(ss + size_t(h) * max_seq, dsc.data() + size_t(h) * n, size_t(n) * sizeof(float));
            }
        };
        for (size_t i = 0; i < s.k_data.size(); ++i) {
            put(k_caches[i], kv_q8 ? k_scales[i] : nil, s.pos, s.k_data[i], s.k_sc[i]);
            put(v_caches[i], kv_q8 ? v_scales[i] : nil, s.pos, s.v_data[i], s.v_sc[i]);
        }
        if (s.mtp_pos > 0 && mtp_k_cache && !s.mtp_k_data.empty()) {
            put(mtp_k_cache, mtp_k_scale, s.mtp_pos, s.mtp_k_data, s.mtp_k_sc);
            put(mtp_v_cache, mtp_v_scale, s.mtp_pos, s.mtp_v_data, s.mtp_v_sc);
        }
    }

    static size_t snapshot_bytes(const PrefixSnapshot& s) {
        size_t b = s.ple_conv.size() + s.tokens.size() * 4 + s.mtp_k_data.size() + s.mtp_v_data.size()
                 + (s.mtp_k_sc.size() + s.mtp_v_sc.size()) * 4 + s.last_hidden.size() * 4;
        for (auto& v : s.gdn_conv) b += v.size();
        for (auto& v : s.gdn_state) b += v.size();
        for (auto& v : s.k_data) b += v.size();
        for (auto& v : s.v_data) b += v.size();
        for (auto& v : s.k_sc) b += v.size() * 4;
        for (auto& v : s.v_sc) b += v.size() * 4;
        return b;
    }

    void save_prefix_snapshot(const std::vector<int32_t>& prefix_toks, const float* last_h) {
        if (!prefix_cache_enabled || prefix_toks.empty()) return;
        PrefixSnapshot s;
        s.tokens = prefix_toks;
        capture_bound(s, /*with_mtp=*/true);
        s.last_hidden.assign(last_h, last_h + cfg.hc_width);
        prefix_snap = std::move(s);
    }

    bool try_restore_prefix_snapshot(const std::vector<int32_t>& prompt_ids) {
        if (!prefix_cache_enabled || pos != 0 || prefix_snap.pos <= 0) return false;
        const size_t L = prefix_snap.tokens.size();
        if (L == 0 || L >= prompt_ids.size() || int(L) >= max_seq) return false;
        if (!std::equal(prefix_snap.tokens.begin(), prefix_snap.tokens.end(), prompt_ids.begin())) return false;
        restore_bound(prefix_snap);
        prefix_cache_hits_count++;
        return true;
    }

    void warm_start_from_profile() {
        warm_loaded_slots = 0;
        warm_load_ms = 0.0;
        if (active_slots <= 0 || !experts_handle || !io_queue || getenv("UNDERTOW_NO_WARMSTART")) return;
        const uint32_t kNumKeys = uint32_t(cfg.total_layer_slots * cfg.num_experts);
        const uint64_t limit = std::min<uint64_t>(kNumKeys, experts_total_slots);
        const bool fit_all = (uint64_t(active_slots) >= uint64_t(cfg.num_layers * cfg.num_experts));
        std::vector<float> scores(kNumKeys, 0.0f);
        bool ok = false;
        if (!profile_path.empty()) {
            if (FILE* fp = fopen(profile_path.c_str(), "rb")) {
                ProfileHeader hdr{};
                if (fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == kProfileMagic && hdr.num_keys > 0 && hdr.num_keys <= kNumKeys * 2) {
                    uint32_t nread = std::min(hdr.num_keys, kNumKeys);
                    ok = (fread(scores.data(), sizeof(float), nread, fp) == nread);
                }
                fclose(fp);
            }
        }
        if (!ok && !fit_all) return;

        // Build (dst_slot, key, score) load list respecting dual_arena hot/cold separation
        struct WarmItem { int slot; int32_t key; float score; };
        std::vector<WarmItem> items;
        if (dual_arena) {
            std::vector<std::pair<float, int32_t>> hot_r, cold_r;
            hot_r.reserve(limit / 2);
            cold_r.reserve(limit / 2);
            for (uint64_t k = 0; k < limit; ++k) {
                if (!fit_all && scores[k] <= 0.0f) continue;
                if (expert_fmt(k) == 0u) hot_r.emplace_back(scores[k], int32_t(k));
                else cold_r.emplace_back(scores[k], int32_t(k));
            }
            int nh = std::min<int>(active_hot_slots, int(hot_r.size()));
            int nc = std::min<int>(active_cold_slots, int(cold_r.size()));
            if (nh > 0) std::partial_sort(hot_r.begin(), hot_r.begin() + nh, hot_r.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
            if (nc > 0) std::partial_sort(cold_r.begin(), cold_r.begin() + nc, cold_r.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
            items.reserve(size_t(nh + nc));
            for (int i = 0; i < nh; ++i) items.push_back({i, hot_r[i].second, hot_r[i].first});
            for (int i = 0; i < nc; ++i) items.push_back({hot_slots + i, cold_r[i].second, cold_r[i].first});
        } else {
            std::vector<std::pair<float, int32_t>> ranked;
            ranked.reserve(kNumKeys);
            for (uint64_t k = 0; k < limit; ++k) {
                if (fit_all || scores[k] > 0.0f) ranked.emplace_back(scores[k], int32_t(k));
            }
            int n = std::min<int>(active_slots, int(ranked.size()));
            if (n > 0) std::partial_sort(ranked.begin(), ranked.begin() + n, ranked.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
            items.reserve(size_t(n));
            for (int i = 0; i < n; ++i) items.push_back({i, ranked[i].second, ranked[i].first});
        }
        if (items.empty()) return;

        double t0 = now_ms();
        constexpr int kChunk = 64;
        const int n = int(items.size());
        std::vector<id<MTLIOCommandBuffer>> pending;
        pending.reserve((n + kChunk - 1) / kChunk);
        for (int start = 0; start < n; start += kChunk) {
            int end = std::min(n, start + kChunk);
            id<MTLIOCommandBuffer> iocb = [io_queue commandBuffer];
            for (int i = start; i < end; ++i) {
                load_expert_io(iocb, uint32_t(items[i].slot), uint64_t(items[i].key));
            }
            [iocb commit];
            pending.push_back(iocb);
        }
        for (id<MTLIOCommandBuffer> iocb : pending) {
            [iocb waitUntilCompleted];
        }

        float max_s = 0.0f;
        for (const auto& it : items) max_s = std::max(max_s, it.score);
        // Sort ascending by score so hottest experts get the newest LRU stamp
        std::sort(items.begin(), items.end(), [](const WarmItem& a, const WarmItem& b) { return a.score < b.score; });
        for (const auto& it : items) {
            slot_key[it.slot] = it.key;
            key_to_slot[it.key] = int16_t(it.slot);
            set_gpu_k2s(it.key, int16_t(it.slot));
            slot_stamp[it.slot] = ++access_clock;
            float norm = (max_s > 0.0f) ? (it.score / max_s) : 0.0f;
            key_freq[it.key] = uint16_t(1 + int(norm * 7.0f));
        }
        warm_loaded_slots = n;
        warm_load_ms = now_ms() - t0;
    }

    TensorLoc must_loc(const std::string& name) {
        auto it = locs.find(name);
        if (it == locs.end()) throw std::runtime_error("Missing tensor in manifest: " + name);
        return it->second;
    }

    QProj load_qproj(const std::string& prefix, uint32_t out_dim, uint32_t in_dim) {
        QProj p;
        p.w = must_loc(prefix + ".weight");
        p.out_dim = out_dim;
        p.in_dim = in_dim;
        auto it_s = locs.find(prefix + ".scales");
        auto it_b = locs.find(prefix + ".biases");
        if (it_s != locs.end() && it_b != locs.end() && p.w.bits > 0) {
            p.s = it_s->second;
            p.b = it_b->second;
            p.bits = p.w.bits;
            p.group_size = p.w.group_size;
            p.is_bf16 = false;
        } else {
            p.is_bf16 = true;
            p.bits = 16;
            p.group_size = 0;
        }
        auto it_bias = locs.find(prefix + ".bias");
        if (it_bias != locs.end()) {
            p.bias = it_bias->second;
            p.has_bias = true;
        }
        return p;
    }

    HcWeights load_hc(const std::string& prefix, bool has_inject) {
        HcWeights h;
        h.norm = must_loc(prefix + ".hc_norm.weight");
        h.down = load_qproj(prefix + ".input_mix_weight_down", uint32_t(cfg.hc_lowrank), uint32_t(cfg.hc_width));
        h.up = load_qproj(prefix + ".input_mix_weight_up", uint32_t(cfg.hc_width), uint32_t(cfg.hc_lowrank));
        h.has_inject = has_inject;
        if (has_inject) h.inject = load_qproj(prefix + ".block_inject_weight", uint32_t(cfg.hc_streams), uint32_t(cfg.hc_width));
        return h;
    }

    id<MTLBuffer> make_shared(size_t bytes) {
        return [device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    }
    // Shared buffer over anonymous VM: madvise(MADV_FREE_REUSABLE) on it really returns the pages (D31 slots).
    id<MTLBuffer> make_vm(size_t bytes) {
        const size_t pg = size_t(getpagesize());
        const size_t len = (std::max<size_t>(bytes, 16) + pg - 1) / pg * pg;
        void* mem = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (mem == MAP_FAILED) return make_shared(bytes);
        return [device newBufferWithBytesNoCopy:mem length:len options:MTLResourceStorageModeShared
                                    deallocator:^(void* p, NSUInteger n) { munmap(p, n); }];
    }

    AttnPrepParams make_attn_params(int cur_pos, const AttnWeights& aw) const {
        uint32_t flags = (cfg.attn_has_gate ? 1u : 0u)
                       | ((aw.has_q_norm || aw.has_k_norm) ? 2u : 0u)
                       | (cfg.norm_one_plus ? 4u : 0u);
        return AttnPrepParams{
            uint32_t(cur_pos), uint32_t(max_seq), cfg.rms_eps,
            uint32_t(cfg.attn_q_heads), uint32_t(cfg.attn_kv_heads),
            uint32_t(cfg.attn_head_dim), uint32_t(cfg.rotary_dim),
            cfg.rope_theta, cfg.attn_scale, flags
        };
    }

    uint32_t moe_flags() const {
        return (cfg.has_shared_expert ? 1u : 0u) | (cfg.has_shared_gate ? 2u : 0u);
    }

    void encode_add_bias_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y, uint64_t y_off,
                              const TensorLoc& bias, uint32_t out_dim, int T) {
        uint32_t bt = uint32_t(T);
        [enc setComputePipelineState:p_add_bias_bf16];
        [enc setBuffer:y offset:y_off atIndex:0];
        [enc setBuffer:resident_buf offset:bias.offset atIndex:1];
        [enc setBytes:&out_dim length:4 atIndex:2];
        [enc setBytes:&bt length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(out_dim, bt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_residual_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t x_off,
                             id<MTLBuffer> branch, uint64_t branch_off, int T) {
        uint32_t n = uint32_t(T * cfg.hidden_size);
        [enc setComputePipelineState:p_residual_add];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:branch offset:branch_off atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // D30: batched decode uses only the rows kernels (one weight read per 8 rows, specialized for 1/2/4/8 rows).
    // Each row runs the same scalar code at any position, so its result does not depend on how many or which
    // other rows share the batch. The 4-row tn kernels pack rows into float4 lanes and lanes .z/.w round
    // differently from .x/.y on M3 Ultra (measured), so they are not used here.
    void encode_qmv_rows(id<MTLComputeCommandEncoder> enc, const QProj& p,
                             id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off, int T) {
        id<MTLBuffer> wb = p.buf ? p.buf : resident_buf;
        uint32_t od = p.out_dim, idim = p.in_dim, bt = uint32_t(T);
        if (p.is_bf16) {
            [enc setComputePipelineState:p_mv_bf16_rows[rows_variant(T)]];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:wb offset:p.w.offset atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&od length:4 atIndex:3];
            [enc setBytes:&idim length:4 atIndex:4];
            [enc setBytes:&bt length:4 atIndex:5];
        } else {
            id<MTLComputePipelineState> pipe =
                ((p.bits == 4) ? p_qmv_q4_rows : ((p.bits == 6) ? p_qmv_q6_rows : p_qmv_q8_rows))[rows_variant(T)];
            QMVParams qp{p.out_dim, p.in_dim, p.group_size, p.bits, bt};
            [enc setComputePipelineState:pipe];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:wb offset:p.w.offset atIndex:1];
            [enc setBuffer:wb offset:p.s.offset atIndex:2];
            [enc setBuffer:wb offset:p.b.offset atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake((od + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (p.has_bias) encode_add_bias_bf16(enc, y, y_off, p.bias, p.out_dim, T);
    }

    void encode_qmv_off(id<MTLComputeCommandEncoder> enc, const QProj& p,
                        id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off, int T) {
        if (rows_mode) {
            for (int o = 0; o < T; o += kRowsPerPass) {
                encode_qmv_rows(enc, p, x, x_off + uint64_t(o) * uint64_t(p.in_dim) * sizeof(float),
                                y, y_off + uint64_t(o) * uint64_t(p.out_dim) * sizeof(float), std::min(kRowsPerPass, T - o));
            }
            return;
        }
        id<MTLBuffer> wb = p.buf ? p.buf : resident_buf;
        if (T > 4 && T < mma_min_t) {
            for (int off_t = 0; off_t < T; off_t += 4) {
                int sub_t = std::min(4, T - off_t);
                encode_qmv_off(enc, p,
                               x, x_off + uint64_t(off_t) * uint64_t(p.in_dim) * sizeof(float),
                               y, y_off + uint64_t(off_t) * uint64_t(p.out_dim) * sizeof(float),
                               sub_t);
            }
            return;
        }
        if (p.is_bf16) {
            uint32_t od = p.out_dim, idim = p.in_dim, bt = uint32_t(T);
            if (T >= mma_min_t && (p.in_dim % 32u) == 0u) {
                [enc setComputePipelineState:p_mm_bf16_pf];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:wb offset:p.w.offset atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&od length:4 atIndex:3];
                [enc setBytes:&idim length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((bt + 31u) / 32u, (od + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (T >= 2) {
                [enc setComputePipelineState:p_mv_bf16_tn];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:wb offset:p.w.offset atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&od length:4 atIndex:3];
                [enc setBytes:&idim length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((od + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_mv_bf16];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:wb offset:p.w.offset atIndex:1];
                [enc setBuffer:y offset:y_off atIndex:2];
                [enc setBytes:&od length:4 atIndex:3];
                [enc setBytes:&idim length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((od + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (p.has_bias) encode_add_bias_bf16(enc, y, y_off, p.bias, p.out_dim, T);
            return;
        }
        if (T >= mma_min_t && (p.in_dim % 32u) == 0u) {
            id<MTLComputePipelineState> pipe = (p.bits == 4) ? p_qmm_q4_pf
                                             : ((p.bits == 6) ? p_qmm_q6_pf : p_qmm_q8_pf);
            QMVParams qp{p.out_dim, p.in_dim, p.group_size, p.bits, uint32_t(T)};
            [enc setComputePipelineState:pipe];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:wb offset:p.w.offset atIndex:1];
            [enc setBuffer:wb offset:p.s.offset atIndex:2];
            [enc setBuffer:wb offset:p.b.offset atIndex:3];
            [enc setBuffer:y offset:y_off atIndex:4];
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t(T) + 31u) / 32u, (p.out_dim + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (p.has_bias) encode_add_bias_bf16(enc, y, y_off, p.bias, p.out_dim, T);
            return;
        }
        id<MTLComputePipelineState> pipe = nil;
        uint32_t rows_per_tg = 4u;
        if (T == 2) {
            pipe = (p.bits == 4) ? p_qmv_q4_t2_fast : ((p.bits == 6) ? p_qmv_q6_t2_fast : p_qmv_q8_t2_fast);
            rows_per_tg = 8u;
        } else if (T >= 3) {
            pipe = (p.bits == 4) ? p_qmv_q4_tn : ((p.bits == 6) ? p_qmv_q6_tn : p_qmv_q8_tn);
            rows_per_tg = 8u;
        } else {
            pipe = (p.bits == 8) ? p_qmv_q8 : (p.bits == 6 ? p_qmv_q6 : p_qmv_q4);
            rows_per_tg = 8u;
        }
        QMVParams qp{p.out_dim, p.in_dim, p.group_size, p.bits, uint32_t(T)};
        [enc setComputePipelineState:pipe];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:wb offset:p.w.offset atIndex:1];
        [enc setBuffer:wb offset:p.s.offset atIndex:2];
        [enc setBuffer:wb offset:p.b.offset atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        uint32_t tgs = (p.out_dim + rows_per_tg - 1) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (p.has_bias) encode_add_bias_bf16(enc, y, y_off, p.bias, p.out_dim, T);
    }

    void encode_qmv(id<MTLComputeCommandEncoder> enc, const QProj& p, id<MTLBuffer> x, id<MTLBuffer> y, int T = 1) {
        encode_qmv_off(enc, p, x, 0, y, 0, T);
    }

    void encode_router(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                       id<MTLBuffer> x, id<MTLBuffer> y, int T) {
        if (lw.moe.gate_is_quant) {
            encode_qmv(enc, lw.moe.gate_q, x, y, T);
        } else if (rows_mode) {
            uint32_t ne = uint32_t(cfg.num_experts), hid = uint32_t(cfg.hidden_size);
            for (int o = 0; o < T; o += kRowsPerPass) {
                uint32_t bt = uint32_t(std::min(kRowsPerPass, T - o));
                [enc setComputePipelineState:p_mv_bf16_rows[rows_variant(int(bt))]];
                [enc setBuffer:x offset:uint64_t(o) * hid * sizeof(float) atIndex:0];
                [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:y offset:uint64_t(o) * ne * sizeof(float) atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (lw.moe.has_gate_bias) encode_add_bias_bf16(enc, y, 0, lw.moe.gate_bias, uint32_t(cfg.num_experts), T);
        } else {
            uint32_t ne = uint32_t(cfg.num_experts), hid = uint32_t(cfg.hidden_size), bt = uint32_t(T);
            if (T > 4) {
                [enc setComputePipelineState:p_mm_bf16_pf];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((bt + 31u) / 32u, (ne + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (T >= 2) {
                [enc setComputePipelineState:p_mv_bf16_tn];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_mv_bf16];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:y offset:0 atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (lw.moe.has_gate_bias) {
                encode_add_bias_bf16(enc, y, 0, lw.moe.gate_bias, uint32_t(cfg.num_experts), T);
            }
        }
    }

    void encode_norm_grouped_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t x_off, const TensorLoc& w,
                                 id<MTLBuffer> y, uint64_t y_off, uint32_t total_groups, uint32_t gs, uint32_t one_plus, uint32_t w_groups) {
        NormParams np{total_groups, gs, cfg.rms_eps, one_plus, w_groups};
        [enc setComputePipelineState:p_rms_grouped];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:resident_buf offset:w.offset atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(total_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_norm_grouped(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const TensorLoc& w,
                             id<MTLBuffer> y, uint32_t total_groups, uint32_t gs, uint32_t one_plus, uint32_t w_groups) {
        encode_norm_grouped_off(enc, x, 0, w, y, 0, total_groups, gs, one_plus, w_groups);
    }

    void encode_hc_off(id<MTLComputeCommandEncoder> enc, const HcWeights& hc,
                       id<MTLBuffer> hyper, uint64_t hyper_off, id<MTLBuffer> mixed_out, uint64_t mixed_off,
                       id<MTLBuffer> inj_out, int T = 1) {
        encode_norm_grouped_off(enc, hyper, hyper_off, hc.norm, b_normed, 0,
                                uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
        encode_qmv(enc, hc.down, b_normed, b_mix_low, T);

        uint32_t n = uint32_t(T * cfg.hc_lowrank);
        float scale = 1.0f / float(cfg.hc_streams);
        [enc setComputePipelineState:p_silu_scale];
        [enc setBuffer:b_mix_low offset:0 atIndex:0];
        [enc setBytes:&n length:4 atIndex:1];
        [enc setBytes:&scale length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_qmv(enc, hc.up, b_mix_low, b_mix_up, T);

        uint32_t hid = uint32_t(cfg.hidden_size);
        [enc setComputePipelineState:p_hc_mix];
        [enc setBuffer:b_normed offset:0 atIndex:0];
        [enc setBuffer:b_mix_up offset:0 atIndex:1];
        [enc setBuffer:mixed_out offset:mixed_off atIndex:2];
        [enc setBytes:&hid length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(hid, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (hc.has_inject && inj_out != nil) {
            encode_qmv(enc, hc.inject, b_normed, inj_out, T);
        }
    }

    void encode_hc(id<MTLComputeCommandEncoder> enc, const HcWeights& hc,
                   id<MTLBuffer> hyper, id<MTLBuffer> mixed_out, id<MTLBuffer> inj_out, int T = 1) {
        encode_hc_off(enc, hc, hyper, 0, mixed_out, 0, inj_out, T);
    }

    void encode_hc_write_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hyper, uint64_t hyper_off,
                             id<MTLBuffer> branch, uint64_t branch_off, id<MTLBuffer> inj, uint64_t inj_off, int T = 1) {
        if (!cfg.use_hyper_connections) {
            encode_residual_add(enc, hyper, hyper_off, branch, branch_off, T);
            return;
        }
        uint32_t hid = uint32_t(cfg.hidden_size);
        [enc setComputePipelineState:p_hc_write];
        [enc setBuffer:hyper offset:hyper_off atIndex:0];
        [enc setBuffer:branch offset:branch_off atIndex:1];
        [enc setBuffer:inj offset:inj_off atIndex:2];
        [enc setBytes:&hid length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(hid, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_hc_write(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hyper,
                         id<MTLBuffer> branch, id<MTLBuffer> inj, int T = 1) {
        encode_hc_write_off(enc, hyper, 0, branch, 0, inj, 0, T);
    }

    void encode_pre_attn(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                         id<MTLBuffer> hyper_buf, id<MTLBuffer> mixed_out, id<MTLBuffer> inj_out, int T) {
        if (cfg.use_hyper_connections) {
            encode_hc(enc, lw.attn_hc, hyper_buf, mixed_out, inj_out, T);
        } else {
            encode_norm_grouped(enc, hyper_buf, lw.input_norm, mixed_out,
                                uint32_t(T), uint32_t(cfg.hidden_size), cfg.norm_one_plus ? 1u : 0u, 1u);
        }
    }

    void encode_pre_mlp(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                        id<MTLBuffer> hyper_buf, id<MTLBuffer> mixed_out, id<MTLBuffer> inj_out, int T) {
        if (cfg.use_hyper_connections) {
            encode_hc(enc, lw.mlp_hc, hyper_buf, mixed_out, inj_out, T);
        } else {
            encode_norm_grouped(enc, hyper_buf, lw.post_attn_norm, mixed_out,
                                uint32_t(T), uint32_t(cfg.hidden_size), cfg.norm_one_plus ? 1u : 0u, 1u);
        }
    }

    void encode_final_norm_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hyper_buf, uint64_t hyper_off,
                               id<MTLBuffer> mixed_out, uint64_t mixed_off, int T) {
        if (cfg.use_hyper_connections) {
            encode_hc_off(enc, final_mixer, hyper_buf, hyper_off, mixed_out, mixed_off, nil, T);
        } else {
            encode_norm_grouped_off(enc, hyper_buf, hyper_off, final_norm, mixed_out, mixed_off,
                                    uint32_t(T), uint32_t(cfg.hidden_size), cfg.norm_one_plus ? 1u : 0u, 1u);
        }
    }

    void encode_full_attn(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                          id<MTLBuffer> kc, id<MTLBuffer> vc, id<MTLBuffer> ks, id<MTLBuffer> vs,
                          int cur_pos, int T) {
        encode_qmv(enc, lw.attn.q, b_mixed, b_q_proj, T);
        encode_qmv(enc, lw.attn.k, b_mixed, b_k, T);
        encode_qmv(enc, lw.attn.v, b_mixed, b_v, T);

        AttnPrepParams ap = make_attn_params(cur_pos, lw.attn);
        const uint32_t hd = uint32_t(cfg.attn_head_dim);
        const uint32_t qh = uint32_t(cfg.attn_q_heads);
        const uint32_t kvh = uint32_t(cfg.attn_kv_heads);
        id<MTLBuffer> gate_buf = cfg.attn_has_gate ? b_gate : b_q;

        [enc setComputePipelineState:p_attn_q];
        [enc setBuffer:b_q_proj offset:0 atIndex:0];
        [enc setBuffer:resident_buf offset:(lw.attn.has_q_norm ? lw.attn.q_norm.offset : 0) atIndex:1];
        [enc setBuffer:b_q offset:0 atIndex:2];
        [enc setBuffer:gate_buf offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(qh, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

        if (kv_q8) {
            [enc setComputePipelineState:p_attn_kv_q8];
            [enc setBuffer:b_k offset:0 atIndex:0];
            [enc setBuffer:b_v offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:(lw.attn.has_k_norm ? lw.attn.k_norm.offset : 0) atIndex:2];
            [enc setBuffer:kc offset:0 atIndex:3];
            [enc setBuffer:vc offset:0 atIndex:4];
            [enc setBuffer:ks offset:0 atIndex:5];
            [enc setBuffer:vs offset:0 atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kvh, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

            [enc setComputePipelineState:p_attn_sdpa_split_q8];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:gate_buf offset:0 atIndex:1];
            [enc setBuffer:kc offset:0 atIndex:2];
            [enc setBuffer:vc offset:0 atIndex:3];
            [enc setBuffer:ks offset:0 atIndex:4];
            [enc setBuffer:vs offset:0 atIndex:5];
            [enc setBuffer:b_attn_out offset:0 atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(qh, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:p_attn_kv];
            [enc setBuffer:b_k offset:0 atIndex:0];
            [enc setBuffer:b_v offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:(lw.attn.has_k_norm ? lw.attn.k_norm.offset : 0) atIndex:2];
            [enc setBuffer:kc offset:0 atIndex:3];
            [enc setBuffer:vc offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kvh, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];

            [enc setComputePipelineState:(use_split_sdpa ? p_attn_sdpa_split : p_attn_sdpa)];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:gate_buf offset:0 atIndex:1];
            [enc setBuffer:kc offset:0 atIndex:2];
            [enc setBuffer:vc offset:0 atIndex:3];
            [enc setBuffer:b_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(qh, uint32_t(T), 1)
                threadsPerThreadgroup:MTLSizeMake(use_split_sdpa ? 256u : hd, 1, 1)];
        }

        encode_qmv(enc, lw.attn.o, b_attn_out, b_branch, T);
    }

    // Works for both main layers and MTP layer, for both Qwen4 HC+GDN+PLE and standard GQA-MoE!
    void encode_layer_partA(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                            int gdn_i, id<MTLBuffer> kc, id<MTLBuffer> vc,
                            id<MTLBuffer> ks, id<MTLBuffer> vs,
                            id<MTLBuffer> hyper_buf, int cur_pos, int T,
                            const LayerWeights* pred_next_lw = nullptr) {
        int alt_bank = 1 - cur_bank;
        if (lw.df_tap >= 0 && df.on && df.tap_residual) encode_df_tap(enc, hyper_buf, uint32_t(cfg.hc_width), lw.df_tap, T);
        if (lw.has_ple) {
            encode_qmv(enc, ple.key_proj, b_ple_emb, b_ple_k, T);
            encode_qmv(enc, ple.value_proj, b_ple_emb, b_ple_v, T);
            encode_norm_grouped(enc, b_ple_k, ple.norm_key, b_ple_k, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            encode_norm_grouped(enc, hyper_buf, ple.norm_query, b_ple_q, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t hid = uint32_t(cfg.hidden_size);
            [enc setComputePipelineState:p_ple_gate];
            [enc setBuffer:b_ple_k offset:0 atIndex:0];
            [enc setBuffer:b_ple_q offset:0 atIndex:1];
            [enc setBuffer:b_ple_v offset:0 atIndex:2];
            [enc setBuffer:b_ple_gv offset:0 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.hc_streams), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_norm_grouped(enc, b_ple_gv, ple.norm_conv, b_ple_gn, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t wid = uint32_t(cfg.hc_width);
            uint32_t bt = uint32_t(T);
            if (T == 1) {
                [enc setComputePipelineState:p_ple_conv];
                [enc setBuffer:hyper_buf offset:0 atIndex:0];
                [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                [enc setBuffer:b_ple_gn offset:0 atIndex:2];
                [enc setBuffer:ple_conv_state[cur_bank] offset:0 atIndex:3];
                [enc setBuffer:resident_buf offset:ple.conv_w.offset atIndex:4];
                [enc setBytes:&wid length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:p_ple_conv_tn];
                [enc setBuffer:hyper_buf offset:0 atIndex:0];
                [enc setBuffer:b_ple_gv offset:0 atIndex:1];
                [enc setBuffer:b_ple_gn offset:0 atIndex:2];
                [enc setBuffer:ple_conv_state[cur_bank] offset:0 atIndex:3];
                [enc setBuffer:ple_conv_state[alt_bank] offset:0 atIndex:4];
                [enc setBuffer:resident_buf offset:ple.conv_w.offset atIndex:5];
                [enc setBuffer:b_ple_trace offset:0 atIndex:6];
                [enc setBytes:&wid length:4 atIndex:7];
                [enc setBytes:&bt length:4 atIndex:8];
                [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        encode_pre_attn(enc, lw, hyper_buf, b_mixed, b_inj, T);
        if (lw.df_tap >= 0 && df.on && !df.tap_residual) encode_df_tap(enc, b_mixed, uint32_t(cfg.hidden_size), lw.df_tap, T);

        if (lw.is_linear) {
            encode_qmv(enc, lw.gdn.qkv, b_mixed, b_qkv, T);
            encode_qmv(enc, lw.gdn.z,   b_mixed, b_z, T);
            encode_qmv(enc, lw.gdn.b,   b_mixed, b_b, T);
            encode_qmv(enc, lw.gdn.a,   b_mixed, b_a, T);

            uint32_t C = uint32_t(cfg.gdn_c);
            uint32_t bt = uint32_t(T);
            if (T == 1) {
                [enc setComputePipelineState:p_gdn_conv];
                [enc setBuffer:b_qkv offset:0 atIndex:0];
                [enc setBuffer:gdn_conv_states[cur_bank][gdn_i] offset:0 atIndex:1];
                [enc setBuffer:resident_buf offset:lw.gdn.conv_w.offset atIndex:2];
                [enc setBuffer:b_conv_out offset:0 atIndex:3];
                [enc setBytes:&C length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_step];
                [enc setBuffer:b_conv_out offset:0 atIndex:0];
                [enc setBuffer:b_a offset:0 atIndex:1];
                [enc setBuffer:b_b offset:0 atIndex:2];
                [enc setBuffer:resident_buf offset:lw.gdn.A_log.offset atIndex:3];
                [enc setBuffer:resident_buf offset:lw.gdn.dt_bias.offset atIndex:4];
                [enc setBuffer:gdn_states[cur_bank][gdn_i] offset:0 atIndex:5];
                [enc setBuffer:b_gdn_y offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(cfg.gdn_vd), uint32_t(cfg.gdn_hv)) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                size_t qkv_off = size_t(gdn_i) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_c) * sizeof(uint16_t);
                size_t ab_off  = size_t(gdn_i) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_hv * 2) * sizeof(float);

                [enc setComputePipelineState:p_gdn_conv_tn];
                [enc setBuffer:b_qkv offset:0 atIndex:0];
                [enc setBuffer:gdn_conv_states[cur_bank][gdn_i] offset:0 atIndex:1];
                [enc setBuffer:gdn_conv_states[alt_bank][gdn_i] offset:0 atIndex:2];
                [enc setBuffer:resident_buf offset:lw.gdn.conv_w.offset atIndex:3];
                [enc setBuffer:b_conv_out offset:0 atIndex:4];
                [enc setBuffer:b_gdn_qkv_trace offset:qkv_off atIndex:5];
                [enc setBuffer:b_gdn_conv_trace offset:qkv_off atIndex:6];
                [enc setBytes:&C length:4 atIndex:7];
                [enc setBytes:&bt length:4 atIndex:8];
                [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_step_tn];
                [enc setBuffer:b_conv_out offset:0 atIndex:0];
                [enc setBuffer:b_a offset:0 atIndex:1];
                [enc setBuffer:b_b offset:0 atIndex:2];
                [enc setBuffer:resident_buf offset:lw.gdn.A_log.offset atIndex:3];
                [enc setBuffer:resident_buf offset:lw.gdn.dt_bias.offset atIndex:4];
                [enc setBuffer:gdn_states[cur_bank][gdn_i] offset:0 atIndex:5];
                [enc setBuffer:gdn_states[alt_bank][gdn_i] offset:0 atIndex:6];
                [enc setBuffer:b_gdn_y offset:0 atIndex:7];
                [enc setBuffer:b_gdn_ab_trace offset:ab_off atIndex:8];
                [enc setBytes:&bt length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(cfg.gdn_vd / 4), uint32_t(cfg.gdn_hv)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            float eps = cfg.rms_eps;
            [enc setComputePipelineState:p_gdn_norm];
            [enc setBuffer:b_gdn_y offset:0 atIndex:0];
            [enc setBuffer:b_z offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.gdn.norm_w.offset atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.gdn_hv), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_qmv(enc, lw.gdn.out, b_gdn_y, b_branch, T);
        } else {
            encode_full_attn(enc, lw, kc, vc, ks, vs, cur_pos, T);
        }

        encode_hc_write(enc, hyper_buf, b_branch, b_inj, T);
        encode_pre_mlp(enc, lw, hyper_buf, b_mixed, b_inj, T);
        encode_router(enc, lw, b_mixed, b_router, T);

        if (pred_next_lw != nullptr) {
            encode_pre_mlp(enc, *pred_next_lw, hyper_buf, b_pred_mixed, nil, T);
            encode_router(enc, *pred_next_lw, b_pred_mixed, b_pred_router, T);
        }
    }

    struct PrefetchState {
        int layer = -1;
        int count = 0;
        int stage_used = 0;
        int bank_base = 0;
        int exp_ids[16] = {};
        uint32_t slots[16] = {};
        uint64_t event_val = 0;
        id<MTLIOCommandBuffer> iocb = nil;
    };

    // Unified Scan-Resistant LFU zero-copy cache resolver for T in {1..4} + optional Cross-Layer Prefetch hits!
    // When double_buf_bank >= 0 (0 or 1), transient staging is strictly confined to 16 slots
    // [cache_slots + bank*16 .. cache_slots + bank*16 + 15] so L and L+1 never collide!
    void resolve_expert_slots_tn(int layer_slot, const int* req_exp, const float* req_w, int T,
                                 uint32_t* out_slots, MoeExpertParamsTN* out_mp,
                                 int* miss_exp_ids, uint32_t* miss_slots, int& miss_count,
                                 int& hit_count, int& unique_count,
                                 int double_buf_bank = -1,
                                 PrefetchState* pref = nullptr,
                                 int* out_pref_hits = nullptr,
                                 bool* out_need_wait_pref = nullptr,
                                 int* out_ready_count = nullptr,
                                 float* mut_req_w = nullptr,
                                 bool allow_tail_skip = false,
                                 bool gpu_phase0_mode = false,
                                 MoeExpertParams* out_mp_t1_p1 = nullptr) {
        if (out_pref_hits) *out_pref_hits = 0;
        // undertow stage0: routing trace hook (env UNDERTOW_TRACE=path). Record: u8 layer, u8 T, T*8 u8 ids, T*8 f32 weights.
        static FILE* sw_trace = []() -> FILE* { const char* p = getenv("UNDERTOW_TRACE"); return p ? fopen(p, "wb") : nullptr; }();
        if (sw_trace) {
            uint8_t hdr[2] = {uint8_t(layer_slot), uint8_t(T)};
            fwrite(hdr, 1, 2, sw_trace);
            for (int i = 0; i < T * cfg.top_k; ++i) { uint8_t e = uint8_t(req_exp[i]); fwrite(&e, 1, 1, sw_trace); }
            fwrite(req_w, sizeof(float), size_t(T * cfg.top_k), sw_trace);
        }
        if (out_need_wait_pref) *out_need_wait_pref = false;
        const int n_req = T * cfg.top_k;
        int uniq_exp[kMaxUniqTN];
        int req_to_uniq[kMaxUniqTN];
        int uniq_min_rank[kMaxUniqTN];
        uint32_t uniq_mask[kMaxUniqTN] = {};
        float uniq_w[kMaxUniqTN * kMaxT] = {};
        unique_count = 0;

        for (int b = 0; b < T; ++b) {
            for (int k = 0; k < cfg.top_k; ++k) {
                int i = b * cfg.top_k + k;
                int e = req_exp[i];
                int found = -1;
                for (int u = 0; u < unique_count; ++u) {
                    if (uniq_exp[u] == e) { found = u; break; }
                }
                if (found < 0) {
                    found = unique_count;
                    uniq_exp[unique_count] = e;
                    uniq_min_rank[unique_count] = k;
                    unique_count++;
                    step_ws++;
                    if (dual_arena) {
                        uint64_t fs = (uint64_t(layer_slot) * expert_num + uint64_t(e)) % experts_total_slots;
                        if (expert_fmt(fs) == 0u) step_ws_hot++; else step_ws_cold++;
                    }
                } else if (k < uniq_min_rank[found]) {
                    uniq_min_rank[found] = k;
                }
                req_to_uniq[i] = found;
                uniq_mask[found] |= (1u << b);
                uniq_w[found * 4 + b] = req_w[i];
            }
        }

        int keys[kMaxUniqTN];
        for (int u = 0; u < unique_count; ++u) {
            int key = layer_slot * cfg.num_experts + uniq_exp[u];
            keys[u] = key;
            if (key_freq[key] < 65000) key_freq[key] += 1;
            session_freq[key] += 1;
            key_last_tok[key] = total_steps_seen;
        }

        uint32_t uniq_slots[kMaxUniqTN] = {};
        bool pinned_u[kMaxUniqTN] = {};
        bool ready_now[kMaxUniqTN] = {};
        bool skipped_u[kMaxUniqTN] = {};
        bool pref_used[16] = {};
        hit_count = 0;
        int pref_hits = 0;
        bool has_pref = (pref != nullptr && pref->layer == layer_slot && pref->count > 0);
        bool pref_done = (!has_pref || pref->event_val == 0 || pref_event.signaledValue >= pref->event_val);

        for (int u = 0; u < unique_count; ++u) {
            int16_t s = key_to_slot[keys[u]];
            if (s >= 0) {
                uniq_slots[u] = uint32_t(s);
                pinned_u[u] = true;
                slot_stamp[s] = ++access_clock;
                bool pending = false;
                if (has_pref) {
                    for (int j = 0; j < pref->count; ++j) {
                        if (pref->slots[j] == uint32_t(s)) { pending = true; pref_used[j] = true; break; }
                    }
                }
                if (pending) {  // prefetched straight into the cache; check if DMA already finished!
                    pref_hits++;
                    if (pref_done && !gpu_phase0_mode) {
                        ready_now[u] = true;
                    } else if (!pref_done && out_need_wait_pref) {
                        *out_need_wait_pref = true;
                    }
                } else {
                    hit_count++;
                    // In gpu_phase0_mode, GPU Phase 0 only computed keys present in b_gpu_key_to_slot!
                    ready_now[u] = gpu_phase0_mode ? (get_gpu_k2s(keys[u]) >= 0) : true;
                }
            } else if (has_pref) {
                for (int j = 0; j < pref->count; ++j) {
                    if (pref->exp_ids[j] == uniq_exp[u]) {
                        uniq_slots[u] = pref->slots[j];
                        pinned_u[u] = true;
                        pref_used[j] = true;
                        pref_hits++;
                        if (pref_done && !gpu_phase0_mode) {
                            ready_now[u] = true;
                        } else if (!pref_done && out_need_wait_pref) {
                            *out_need_wait_pref = true;
                        }
                        break;
                    }
                }
            }
        }
        if (out_pref_hits) *out_pref_hits = pref_hits;

        // Opt-in Turbo Mode (route-tail-skip-missed-experts, renorm=0):
        // Decode-only (never corrupt KV/GDN during prefill!), never skip MTP, never skip hits/prefetches, never skip ranks 0..3.
        if (allow_tail_skip && layer_slot < cfg.num_layers && tail_skip_rank < cfg.top_k) {
            int min_keep = std::max(4, tail_skip_rank);
            for (int u = 0; u < unique_count; ++u) {
                if (!pinned_u[u] && uniq_min_rank[u] >= min_keep) {
                    skipped_u[u] = true;
                }
            }
        }

        // Build safe staging slot list for transient misses (32 slots per bank for T<=4; up to 64 without prefetch)
        int bank_base = (double_buf_bank >= 0) ? (total_cache_slots + double_buf_bank * 32) : total_cache_slots;
        int bank_cap  = (double_buf_bank >= 0) ? 32 : 64;
        int stage_pool[128];
        int stage_n = 0;
        int pref_tail_start = has_pref ? pref->stage_used : 0;
        for (int i = pref_tail_start; i < bank_cap; ++i) {
            stage_pool[stage_n++] = bank_base + i;
        }

        // Count how many unpinned non-skipped experts remain (worst-case staging need)
        int unpinned = 0;
        for (int u = 0; u < unique_count; ++u) if (!pinned_u[u] && !skipped_u[u]) unpinned++;
        if (has_pref && unpinned > stage_n) {
            // Rare case: wait for pref->iocb so we can safely recycle wasted prefetch slots in this bank!
            if (pref->iocb != nil) {
                [pref->iocb waitUntilCompleted];
                pref->iocb = nil;
                if (out_need_wait_pref) *out_need_wait_pref = false;
                if (!gpu_phase0_mode) {
                    for (int u = 0; u < unique_count; ++u) if (pinned_u[u]) ready_now[u] = true;
                }
            }
            for (int j = 0; j < pref->count; ++j) {
                if (!pref_used[j] && pref->slots[j] >= uint32_t(total_cache_slots)) stage_pool[stage_n++] = int(pref->slots[j]);
            }
        }

        miss_count = 0;
        int stage_cursor = 0;
        for (int u = 0; u < unique_count; ++u) {
            if (pinned_u[u] || skipped_u[u]) continue;
            int key = keys[u];
            int chosen = -1;

            if (total_cache_slots > 0) {
                uint32_t busy[kMaxUniqTN + 16];
                int n_busy = 0;
                for (int j = 0; j < unique_count; ++j)
                    if (!skipped_u[j] && (pinned_u[j] || j < u)) busy[n_busy++] = uniq_slots[j];
                if (has_pref) for (int j = 0; j < pref->count; ++j) busy[n_busy++] = pref->slots[j];
                chosen = admit_to_cache(key, busy, n_busy);
            }
            if (chosen < 0) {
                chosen = stage_pool[stage_cursor++];
            }
            uniq_slots[u] = uint32_t(chosen);
            miss_exp_ids[miss_count] = uniq_exp[u];
            miss_slots[miss_count] = uint32_t(chosen);
            miss_count++;
        }

        if (out_slots) {
            uint32_t fallback_slot = uniq_slots[0];
            for (int i = 0; i < n_req; ++i) {
                int u = req_to_uniq[i];
                if (skipped_u[u]) {
                    out_slots[i] = fallback_slot;
                    if (mut_req_w) mut_req_w[i] = 0.0f;
                } else {
                    out_slots[i] = uniq_slots[u];
                }
            }
        }
        int n_ready = 0;
        int kept = 0;
        if (out_mp_t1_p1 && T == 1) {
            std::memset(out_mp_t1_p1, 0, sizeof(MoeExpertParams));
            int n_p1 = 0;
            for (int u = 0; u < unique_count; ++u) {
                if (skipped_u[u]) continue;
                if (ready_now[u]) { n_ready++; continue; }
                out_mp_t1_p1->slots[n_p1] = slot_off_4k[uniq_slots[u]];
                out_mp_t1_p1->weights[n_p1] = uniq_w[u * 4];
                uint64_t fs = (uint64_t(layer_slot) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                out_mp_t1_p1->fmt[n_p1] = expert_fmt(fs);
                n_p1++;
            }
            out_mp_t1_p1->expert_stride = kSlotAlign;
            out_mp_t1_p1->hidden_dim = uint32_t(cfg.hidden_size);
            out_mp_t1_p1->moe_inter = uint32_t(cfg.moe_inter);
            out_mp_t1_p1->top_k = uint32_t(cfg.top_k);
            out_mp_t1_p1->group_size = uint32_t(cfg.expert_group_size);
            out_mp_t1_p1->flags = moe_flags();
            out_mp_t1_p1->k_begin = 0;
            out_mp_t1_p1->k_end = uint32_t(n_p1);
            out_mp_t1_p1->accum_mode = 1;
            out_mp_t1_p1->gw_off = uint32_t(ef[0].offset); out_mp_t1_p1->gs_off = uint32_t(ef[1].offset); out_mp_t1_p1->gb_off = uint32_t(ef[2].offset);
            out_mp_t1_p1->uw_off = uint32_t(ef[3].offset); out_mp_t1_p1->us_off = uint32_t(ef[4].offset); out_mp_t1_p1->ub_off = uint32_t(ef[5].offset);
            out_mp_t1_p1->dw_off = uint32_t(ef[6].offset); out_mp_t1_p1->ds_off = uint32_t(ef[7].offset); out_mp_t1_p1->db_off = uint32_t(ef[8].offset);
            out_mp_t1_p1->c_gw_off = uint32_t(cf[0].offset); out_mp_t1_p1->c_gs_off = uint32_t(cf[1].offset); out_mp_t1_p1->c_gb_off = uint32_t(cf[2].offset);
            out_mp_t1_p1->c_uw_off = uint32_t(cf[3].offset); out_mp_t1_p1->c_us_off = uint32_t(cf[4].offset); out_mp_t1_p1->c_ub_off = uint32_t(cf[5].offset);
            out_mp_t1_p1->c_dw_off = uint32_t(cf[6].offset); out_mp_t1_p1->c_ds_off = uint32_t(cf[7].offset); out_mp_t1_p1->c_db_off = uint32_t(cf[8].offset);
        }
        if (out_mp) {
            std::memset(out_mp, 0, sizeof(MoeExpertParamsTN));
            out_mp->T = uint32_t(T);
            // Partition: immediately ready RAM hits FIRST [0..n_ready), in-flight misses/prefetches AFTER [n_ready..kept)
            for (int pass = 0; pass < 2; ++pass) {
                for (int u = 0; u < unique_count; ++u) {
                    if (skipped_u[u]) continue;
                    bool is_r = ready_now[u];
                    if ((pass == 0 && !is_r) || (pass == 1 && is_r)) continue;
                    out_mp->uniq_slots[kept] = slot_off_4k[uniq_slots[u]];
                    out_mp->uniq_tok_mask[kept] = uniq_mask[u];
                    out_mp->uniq_fmt[kept] = expert_fmt(uint64_t(keys[u]) % experts_total_slots);
                    for (int b = 0; b < 4; ++b) out_mp->uniq_tok_w[kept * 4 + b] = uniq_w[u * 4 + b];
                    kept++;
                    if (pass == 0) n_ready++;
                }
            }
            out_mp->num_unique = uint32_t(kept);
            out_mp->u_begin = 0;
            out_mp->u_end = uint32_t(kept);
            out_mp->accum_mode = 0;
            out_mp->expert_stride = kSlotAlign;
            out_mp->hidden_dim = uint32_t(cfg.hidden_size);
            out_mp->moe_inter = uint32_t(cfg.moe_inter);
            out_mp->group_size = uint32_t(cfg.expert_group_size);
            out_mp->flags = moe_flags();
            out_mp->gw_off = uint32_t(ef[0].offset); out_mp->gs_off = uint32_t(ef[1].offset); out_mp->gb_off = uint32_t(ef[2].offset);
            out_mp->uw_off = uint32_t(ef[3].offset); out_mp->us_off = uint32_t(ef[4].offset); out_mp->ub_off = uint32_t(ef[5].offset);
            out_mp->dw_off = uint32_t(ef[6].offset); out_mp->ds_off = uint32_t(ef[7].offset); out_mp->db_off = uint32_t(ef[8].offset);
            out_mp->c_gw_off = uint32_t(cf[0].offset); out_mp->c_gs_off = uint32_t(cf[1].offset); out_mp->c_gb_off = uint32_t(cf[2].offset);
            out_mp->c_uw_off = uint32_t(cf[3].offset); out_mp->c_us_off = uint32_t(cf[4].offset); out_mp->c_ub_off = uint32_t(cf[5].offset);
            out_mp->c_dw_off = uint32_t(cf[6].offset); out_mp->c_ds_off = uint32_t(cf[7].offset); out_mp->c_db_off = uint32_t(cf[8].offset);
        }
        if (out_ready_count) *out_ready_count = n_ready;
    }

    // Zero-Extra-RAM Partial-Accept Replay: advances cur_bank (S_before_t0) by `steps` (1..3) in <0.4 ms!
    void replay_state(int steps) {
        if (steps <= 0 || (!cfg.has_ple && gdn_states[0].empty())) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t st = uint32_t(steps);
            if (cfg.has_ple && ple_conv_state[cur_bank]) {
                uint32_t wid = uint32_t(cfg.hc_width);
                [enc setComputePipelineState:p_ple_conv_replay];
                [enc setBuffer:ple_conv_state[cur_bank] offset:0 atIndex:0];
                [enc setBuffer:b_ple_trace offset:0 atIndex:1];
                [enc setBytes:&wid length:4 atIndex:2];
                [enc setBytes:&st length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            uint32_t C = uint32_t(cfg.gdn_c);
            for (int l = 0; l < cfg.num_layers; ++l) {
                int gi = gdn_idx[l];
                if (gi < 0) continue;
                const auto& lw = layers[l];
                size_t qkv_off = size_t(gi) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_c) * sizeof(uint16_t);
                size_t ab_off  = size_t(gi) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_hv * 2) * sizeof(float);

                [enc setComputePipelineState:p_gdn_conv_replay];
                [enc setBuffer:gdn_conv_states[cur_bank][gi] offset:0 atIndex:0];
                [enc setBuffer:b_gdn_qkv_trace offset:qkv_off atIndex:1];
                [enc setBytes:&C length:4 atIndex:2];
                [enc setBytes:&st length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_step_replay];
                [enc setBuffer:b_gdn_conv_trace offset:qkv_off atIndex:0];
                [enc setBuffer:b_gdn_ab_trace offset:ab_off atIndex:1];
                [enc setBuffer:resident_buf offset:lw.gdn.A_log.offset atIndex:2];
                [enc setBuffer:resident_buf offset:lw.gdn.dt_bias.offset atIndex:3];
                [enc setBuffer:gdn_states[cur_bank][gi] offset:0 atIndex:4];
                [enc setBytes:&st length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(cfg.gdn_vd), uint32_t(cfg.gdn_hv)) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // Commit T>=2 forward pass for `accepted` tokens (1..T): 0-ns bank flip if accepted==T, else <0.4ms replay!
    void commit_state_tn(int T, int accepted, const int32_t* toks) {
        if (T == 1) {
            // T==1 mutated cur_bank in place
        } else if (accepted == T) {
            cur_bank ^= 1;
        } else {
            replay_state(accepted);
        }
        pos += accepted;
        for (int b = 0; b < accepted; ++b) {
            ple_hist[0] = ple_hist[1];
            ple_hist[1] = int64_t(toks[b]);
            tok_history.push_back(toks[b]);
        }
    }

    void load_embed_vec(int32_t token_id, float* out_vec, uint8_t* scratch = nullptr) {  // scratch: thread-safe use
        if (!scratch && embed_row_scratch.size() < embed_row_bytes) embed_row_scratch.resize(size_t(embed_row_bytes));
        uint8_t* row = scratch ? scratch : embed_row_scratch.data();
        uint64_t r = uint64_t(token_id < 0 ? 0 : token_id) % embed_num_rows;
        pread_all(embed_fd, row, size_t(embed_row_bytes), off_t(r * embed_row_bytes));
        const int hid = cfg.hidden_size;
        if (cfg.embed_bits == 16) {
            const uint16_t* bw = reinterpret_cast<const uint16_t*>(row);
            for (int j = 0; j < hid; ++j) out_vec[j] = bf16_to_f32_host(bw[j]);
            return;
        }
        const uint8_t* w = row;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + embed_w_bytes);
        const uint16_t* bi = reinterpret_cast<const uint16_t*>(row + embed_w_bytes + embed_s_bytes);
        const int gs = cfg.embed_group_size > 0 ? cfg.embed_group_size : 64;
        const int ng = hid / gs;
        if (cfg.embed_bits == 4) {
            for (int g = 0; g < ng; ++g) {
                float s = bf16_to_f32_host(sc[g]);
                float b = bf16_to_f32_host(bi[g]);
                int base = g * gs;
                for (int j = 0; j < gs; j += 2) {
                    uint8_t byte = w[(base + j) >> 1];
                    out_vec[base + j]     = float(byte & 0x0Fu) * s + b;
                    out_vec[base + j + 1] = float(byte >> 4)    * s + b;
                }
            }
        } else {
            for (int g = 0; g < ng; ++g) {
                float s = bf16_to_f32_host(sc[g]);
                float b = bf16_to_f32_host(bi[g]);
                int base = g * gs;
                for (int j = 0; j < gs; ++j) {
                    out_vec[base + j] = float(w[base + j]) * s + b;
                }
            }
        }
    }

    void load_embed_into_hyper(int32_t token_id, int batch_idx) {
        float* h = static_cast<float*>([b_hyper contents]) + size_t(batch_idx) * size_t(cfg.hc_width);
        load_embed_vec(token_id, h);
        for (int c = 1; c < cfg.hc_streams; ++c) {
            std::memcpy(h + size_t(c) * size_t(cfg.hidden_size), h, size_t(cfg.hidden_size) * sizeof(float));
        }
    }

    void load_ple_one(int64_t h0, int64_t h1, int32_t token_id, float* out_2048) {
        int64_t w[3] = {h0, h1, int64_t(token_id)};
        int start = 0;
        for (int i = 0; i < 3; ++i) {
            if (i < 2 && w[i] == eos_id) start = i + 1;
        }
        auto shifted = [&](int shift) -> int64_t {
            return (2 - start >= shift) ? w[2 - shift] : int64_t(eos_id);
        };
        auto mul = [](int64_t a, int64_t b) -> int64_t { return int64_t(uint64_t(a) * uint64_t(b)); };
        auto rem = [](int64_t a, int64_t b) -> int64_t {
            int64_t r = a % b;
            return (r != 0 && (r < 0) != (b < 0)) ? r + b : r;
        };
        int64_t ids[16];
        for (int n = 2; n <= 3; ++n) {
            int64_t mixed = mul(shifted(0), ple.multipliers[0]);
            for (int q = 1; q < n; ++q) mixed ^= mul(shifted(q), ple.multipliers[q]);
            for (int h = (n - 2) * 8; h < (n - 1) * 8; ++h) {
                int64_t hs = ple.head_sizes[h] > 0 ? ple.head_sizes[h] : 1;
                ids[h] = rem(mixed, hs) + ple.head_offsets[h];
            }
        }
        uint8_t row[80];
        for (int h = 0; h < 16; ++h) {
            uint64_t r = uint64_t(ids[h] < 0 ? 0 : ids[h]) % ple_num_rows;
            pread_all(ple_fd, row, ple_row_bytes, off_t(r * ple_row_bytes));
            const uint8_t* pw = row;
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + ple_w_bytes);
            const uint16_t* bi = reinterpret_cast<const uint16_t*>(row + ple_w_bytes + ple_s_bytes);
            float* dst = out_2048 + h * 128;
            for (int g = 0; g < 4; ++g) {
                float s = bf16_to_f32_host(sc[g]);
                float b = bf16_to_f32_host(bi[g]);
                for (int j = 0; j < 16; ++j) {
                    uint8_t byte = pw[g * 16 + j];
                    dst[g * 32 + 2 * j]     = (float(byte & 0x0Fu) * s + b) * ple.weight_scale;
                    dst[g * 32 + 2 * j + 1] = (float(byte >> 4)    * s + b) * ple.weight_scale;
                }
            }
        }
    }

    // Run 1-layer Qwen4 Lightning MTP on T in {1..4} pairs of (hidden_4x2048, next_token_id).
    // Uses cur_pos = mtp_pos + pos_offset; increments mtp_pos += T only when advance_pos is true.
    // When compute_draft is true, computes argmax + softmax confidence on GPU and saves last MTP hidden to b_mtp_chain_h!
    int32_t run_mtp(const float* hidden_src, const int32_t* next_toks, int T,
                    bool advance_pos, int pos_offset, bool compute_draft,
                    float& out_conf, double& out_mtp_ms) {
        out_conf = 0.0f;
        if (!mtp.enabled) return -1;
        @autoreleasepool {
            double tm0 = now_ms();
            int cur_mtp_pos = mtp_pos + pos_offset;
            float* ep = static_cast<float*>([b_mtp_emb contents]);
            for (int b = 0; b < T; ++b) {
                load_embed_vec(next_toks[b], ep + size_t(b) * size_t(cfg.hidden_size));
            }
            std::memcpy([b_mtp_hyper contents], hidden_src, size_t(T) * size_t(cfg.hc_width) * sizeof(float));

            id<MTLCommandBuffer> cb1 = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

            encode_norm_grouped(enc1, b_mtp_emb, mtp.pre_fc_norm_embedding, b_mtp_enorm, uint32_t(T), uint32_t(cfg.hidden_size), 1u, 1u);
            encode_qmv(enc1, mtp.fc_embedding, b_mtp_enorm, b_mtp_eproj, T);

            encode_norm_grouped(enc1, b_mtp_hyper, mtp.pre_fc_norm_hidden, b_mtp_hnorm, uint32_t(T), uint32_t(cfg.hc_width), 1u, 1u);
            for (int tok = 0; tok < T; ++tok) {
                uint64_t off = uint64_t(tok) * uint64_t(cfg.hc_width) * sizeof(float);
                encode_qmv_off(enc1, mtp.fc_hidden, b_mtp_hnorm, off, b_mtp_hproj, off, cfg.hc_streams);
            }

            uint32_t hid = uint32_t(cfg.hidden_size);
            [enc1 setComputePipelineState:p_mtp_fuse];
            [enc1 setBuffer:b_mtp_eproj offset:0 atIndex:0];
            [enc1 setBuffer:b_mtp_hproj offset:0 atIndex:1];
            [enc1 setBuffer:b_mtp_hyper offset:0 atIndex:2];
            [enc1 setBytes:&hid length:4 atIndex:3];
            [enc1 dispatchThreads:MTLSizeMake(hid, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_layer_partA(enc1, mtp.layer, -1, mtp_k_cache, mtp_v_cache, mtp_k_scale, mtp_v_scale, b_mtp_hyper, cur_mtp_pos, T);
            [enc1 endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];

            if (!compute_draft) {
                if (advance_pos) mtp_pos += T;
                out_mtp_ms += (now_ms() - tm0);
                return -1;
            }

            const int last_b = T - 1;
            const uint64_t last_mixed_off = uint64_t(last_b) * uint64_t(cfg.hidden_size) * sizeof(float);
            const uint64_t last_inj_off   = uint64_t(last_b) * uint64_t(cfg.hc_streams) * sizeof(float);
            const uint64_t last_hyper_off = uint64_t(last_b) * uint64_t(cfg.hc_width) * sizeof(float);

            int req_exp[kMaxTopK];
            float req_w[kMaxTopK];
            const float* rlog = static_cast<const float*>([b_router contents]) + size_t(last_b) * size_t(cfg.num_experts);
            router_top_k(rlog, cfg.num_experts, cfg.top_k, cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first, req_exp, req_w);

            uint32_t slots[kMaxTopK] = {};
            int miss_exp[kMaxTopK] = {};
            uint32_t miss_slots[kMaxTopK] = {};
            int miss_count = 0, hit_count = 0, uniq_count = 0;
            resolve_expert_slots_tn(cfg.mtp_layer_slot, req_exp, req_w, 1, slots, nullptr,
                                    miss_exp, miss_slots, miss_count, hit_count, uniq_count);

            uint64_t wait_ev = 0;
            id<MTLIOCommandBuffer> iocb = nil;
            if (miss_count > 0) {
                iocb = [io_queue commandBuffer];
                for (int m = 0; m < miss_count; ++m) {
                    uint64_t file_slot = (uint64_t(cfg.mtp_layer_slot) * expert_num + uint64_t(miss_exp[m])) % experts_total_slots;
                    load_expert_io(iocb, miss_slots[m], file_slot);
                }
                wait_ev = ++io_event_val;
                [iocb signalEvent:io_event value:wait_ev];
                [iocb commit];
            }

            id<MTLCommandBuffer> cb2 = [queue commandBuffer];
            if (mtp.layer.moe.has_shared) {
                id<MTLComputeCommandEncoder> enc_sh = [cb2 computeCommandEncoder];
                encode_qmv_off(enc_sh, mtp.layer.moe.shared_gate, b_mixed, last_mixed_off, b_sh_g, 0, 1);
                encode_qmv_off(enc_sh, mtp.layer.moe.shared_up,   b_mixed, last_mixed_off, b_sh_u, 0, 1);
                uint32_t sh_n = uint32_t(cfg.shared_inter);
                [enc_sh setComputePipelineState:p_swiglu];
                [enc_sh setBuffer:b_sh_g offset:0 atIndex:0];
                [enc_sh setBuffer:b_sh_u offset:0 atIndex:1];
                [enc_sh setBuffer:b_sh_h offset:0 atIndex:2];
                [enc_sh setBytes:&sh_n length:4 atIndex:3];
                [enc_sh dispatchThreads:MTLSizeMake(sh_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                encode_qmv(enc_sh, mtp.layer.moe.shared_down, b_sh_h, b_sh_y, 1);
                if (mtp.layer.moe.has_shared_gate) {
                    encode_qmv_off(enc_sh, mtp.layer.moe.shared_expert_gate, b_mixed, last_mixed_off, b_sh_gate, 0, 1);
                }
                [enc_sh endEncoding];
            }

            if (wait_ev > 0) [cb2 encodeWaitForEvent:io_event value:wait_ev];

            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            {
                MoeExpertParams mp{};
                bool any_cold = false;
                for (int k = 0; k < cfg.top_k; ++k) {
                    mp.slots[k] = slot_off_4k[slots[k]];
                    mp.weights[k] = req_w[k];
                    uint64_t fs = (uint64_t(cfg.mtp_layer_slot) * expert_num + uint64_t(req_exp[k])) % experts_total_slots;
                    mp.fmt[k] = expert_fmt(fs);
                    if (mp.fmt[k] != 0u) any_cold = true;
                }
                mp.expert_stride = kSlotAlign;
                mp.hidden_dim = uint32_t(cfg.hidden_size);
                mp.moe_inter = uint32_t(cfg.moe_inter);
                mp.top_k = uint32_t(cfg.top_k);
                mp.group_size = uint32_t(cfg.expert_group_size);
                mp.flags = moe_flags();
                mp.k_begin = 0;
                mp.k_end = uint32_t(cfg.top_k);
                mp.accum_mode = 0;
                mp.gw_off = uint32_t(ef[0].offset); mp.gs_off = uint32_t(ef[1].offset); mp.gb_off = uint32_t(ef[2].offset);
                mp.uw_off = uint32_t(ef[3].offset); mp.us_off = uint32_t(ef[4].offset); mp.ub_off = uint32_t(ef[5].offset);
                mp.dw_off = uint32_t(ef[6].offset); mp.ds_off = uint32_t(ef[7].offset); mp.db_off = uint32_t(ef[8].offset);
                mp.c_gw_off = uint32_t(cf[0].offset); mp.c_gs_off = uint32_t(cf[1].offset); mp.c_gb_off = uint32_t(cf[2].offset);
                mp.c_uw_off = uint32_t(cf[3].offset); mp.c_us_off = uint32_t(cf[4].offset); mp.c_ub_off = uint32_t(cf[5].offset);
                mp.c_dw_off = uint32_t(cf[6].offset); mp.c_ds_off = uint32_t(cf[7].offset); mp.c_db_off = uint32_t(cf[8].offset);

                if (any_cold) {
                    [enc2 setComputePipelineState:p_had128];
                    [enc2 setBuffer:b_mixed offset:last_mixed_off atIndex:0];
                    [enc2 setBuffer:b_mixed_had offset:0 atIndex:1];
                    [enc2 dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.hidden_size / 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc2 setComputePipelineState:p_moe_gu];
                [enc2 setBuffer:b_mixed offset:last_mixed_off atIndex:0];
                [enc2 setBuffer:b_exp_pool offset:0 atIndex:1];
                [enc2 setBuffer:b_ex_h_all offset:0 atIndex:2];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc2 setBuffer:(any_cold ? b_mixed_had : b_mixed) offset:(any_cold ? 0 : last_mixed_off) atIndex:4];
                [enc2 dispatchThreadgroups:MTLSizeMake(uint32_t((cfg.moe_inter + 3) / 4), uint32_t(cfg.top_k), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (any_cold) {
                    [enc2 setComputePipelineState:p_had128_h_t1];
                    [enc2 setBuffer:b_ex_h_all offset:0 atIndex:0];
                    [enc2 setBytes:&mp length:sizeof(mp) atIndex:1];
                    [enc2 dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.moe_inter / 128), uint32_t(cfg.top_k), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc2 setComputePipelineState:p_moe_down];
                [enc2 setBuffer:b_ex_h_all offset:0 atIndex:0];
                [enc2 setBuffer:b_exp_pool offset:0 atIndex:1];
                [enc2 setBuffer:(b_sh_y ? b_sh_y : b_branch) offset:0 atIndex:2];
                [enc2 setBuffer:(b_sh_gate ? b_sh_gate : b_argmax_probs) offset:0 atIndex:3];
                [enc2 setBuffer:b_branch offset:0 atIndex:4];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake(uint32_t((cfg.hidden_size + 7) / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_hc_write_off(enc2, b_mtp_hyper, last_hyper_off, b_branch, 0, b_inj, last_inj_off, 1);

            encode_hc_off(enc2, mtp.final_mixer, b_mtp_hyper, last_hyper_off, b_mixed, 0, nil, 1);
            if (flash_head_ready && draft_vocab_count > 0 && draft_vocab_count < cfg.vocab_size &&
                !lm_head.is_bf16 && (lm_head.bits == 4 || lm_head.bits == 6 || lm_head.bits == 8)) {
                id<MTLComputePipelineState> fpipe = (lm_head.bits == 4) ? p_qmv_q4_idx
                                                  : ((lm_head.bits == 6) ? p_qmv_q6_idx : p_qmv_q8_idx);
                uint32_t n_rows = uint32_t(draft_vocab_count);
                QMVParams qp{n_rows, lm_head.in_dim, lm_head.group_size, lm_head.bits, 1u};
                [enc2 setComputePipelineState:fpipe];
                [enc2 setBuffer:b_mixed offset:0 atIndex:0];
                [enc2 setBuffer:resident_buf offset:lm_head.w.offset atIndex:1];
                [enc2 setBuffer:resident_buf offset:lm_head.s.offset atIndex:2];
                [enc2 setBuffer:resident_buf offset:lm_head.b.offset atIndex:3];
                [enc2 setBuffer:b_logits offset:0 atIndex:4];
                [enc2 setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc2 setBuffer:b_draft_vocab_ids offset:0 atIndex:6];
                [enc2 dispatchThreadgroups:MTLSizeMake((n_rows + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc2 setComputePipelineState:p_argmax_idx];
                [enc2 setBuffer:b_logits offset:0 atIndex:0];
                [enc2 setBuffer:b_draft_vocab_ids offset:0 atIndex:1];
                [enc2 setBuffer:b_argmax_ids offset:0 atIndex:2];
                [enc2 setBuffer:b_argmax_probs offset:0 atIndex:3];
                [enc2 setBytes:&n_rows length:4 atIndex:4];
                [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_qmv(enc2, lm_head, b_mixed, b_logits, 1);
                uint32_t vocab = uint32_t(cfg.vocab_size);
                [enc2 setComputePipelineState:p_argmax_conf];
                [enc2 setBuffer:b_logits offset:0 atIndex:0];
                [enc2 setBuffer:b_argmax_ids offset:0 atIndex:1];
                [enc2 setBuffer:b_argmax_probs offset:0 atIndex:2];
                [enc2 setBytes:&vocab length:4 atIndex:3];
                [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            for (int m = 0; m < miss_count; ++m) {
                if (miss_slots[m] < uint32_t(total_cache_slots)) {
                    int mk = cfg.mtp_layer_slot * cfg.num_experts + miss_exp[m];
                    if (key_to_slot[mk] == int16_t(miss_slots[m])) set_gpu_k2s(mk, int16_t(miss_slots[m]));
                }
            }

            if (advance_pos) mtp_pos += T;
            out_mtp_ms += (now_ms() - tm0);

            const float* mh = static_cast<const float*>([b_mtp_hyper contents]) + size_t(last_b) * size_t(cfg.hc_width);
            std::memcpy([b_mtp_chain_h contents], mh, size_t(cfg.hc_width) * sizeof(float));

            out_conf = static_cast<const float*>([b_argmax_probs contents])[0];
            return static_cast<const int32_t*>([b_argmax_ids contents])[0];
        }
    }

    // Zero-RAM Generalized Prompt/History N-Gram Draft Matcher (works on EVERY q4mob model, with or without MTP!)
    // Matches the most recent 5-gram -> 4-gram -> min_gram occurrence of `tail[0..tail_len-1]` in `tok_history`
    // and extracts up to `max_drafts` (<= kMaxSpecDrafts) continuation tokens in ~2 microseconds.
    // 4-grams cap at <=3 drafts (staying inside T<=4 1-CB / pipelined fast path); 5-grams unlock 4..7 wide drafts.
    void match_ngram_drafts(const int32_t* tail, int tail_len, int max_drafts,
                            int32_t* out_drafts, int& out_n, int min_gram = 4) const {
        out_n = 0;
        if (!tail || tail_len < min_gram || max_drafts <= 0) return;
        const int hlen = int(tok_history.size());
        auto is_stop = [&](int32_t t) { return t < 0 || t == eos_id || (cfg.im_end_id >= 0 && t == cfg.im_end_id); };
        const int max_g = std::min(5, tail_len);
        const int cap = std::min(max_drafts, kMaxSpecDrafts);
        for (int g = max_g; g >= min_gram; --g) {
            if (hlen <= g) continue;
            const int32_t* pat = tail + (tail_len - g);
            // Search backwards from hlen - g - 1 (don't match the exact end of history if tail is already committed)
            for (int idx = hlen - g - 1; idx >= 0; --idx) {
                bool ok = true;
                for (int j = 0; j < g; ++j) {
                    if (tok_history[size_t(idx + j)] != pat[j]) { ok = false; break; }
                }
                if (!ok) continue;
                int gram_cap = (g >= 5) ? cap : std::min(cap, 3);
                int avail = std::min(gram_cap, hlen - (idx + g));
                for (int k = 0; k < avail; ++k) {
                    int32_t cand = tok_history[size_t(idx + g + k)];
                    if (is_stop(cand)) break;
                    out_drafts[out_n++] = cand;
                }
                if (out_n > 0) return;
            }
        }
    }

    void extend_drafts(int32_t base_tok, int32_t d0, float conf0, int max_drafts,
                       int32_t out_drafts[kMaxSpecDrafts], int& out_num_drafts, double& mtp_ms) {
        for (int i = 0; i < kMaxSpecDrafts; ++i) out_drafts[i] = -1;
        out_num_drafts = 0;
        if (d0 < 0 || max_drafts <= 0) return;
        const int cap = std::min(max_drafts, kMaxSpecDrafts);
        out_drafts[0] = d0;
        out_num_drafts = 1;

        auto is_stop = [&](int32_t t) { return t < 0 || t == eos_id || (cfg.im_end_id >= 0 && t == cfg.im_end_id); };
        if (cap <= 1 || is_stop(d0) || pos + 3 >= max_seq || mtp_pos + 3 >= max_seq) return;

        // Fast Path 0: 0.002 ms N-gram suffix extension on (..., base_tok, d0) -> fills up to cap (<=7) drafts for FREE!
        {
            int32_t tail[5] = {};
            int tl = 0;
            const int hlen = int(tok_history.size());
            if (hlen >= 3) tail[tl++] = tok_history[size_t(hlen - 3)];
            if (hlen >= 2) tail[tl++] = tok_history[size_t(hlen - 2)];
            if (hlen >= 1) tail[tl++] = tok_history[size_t(hlen - 1)];
            tail[tl++] = base_tok;
            tail[tl++] = d0;
            int32_t ng[kMaxSpecDrafts] = {};
            int ng_n = 0;
            match_ngram_drafts(tail, tl, cap - 1, ng, ng_n, /*min_gram=*/4);
            if (ng_n > 0) {
                for (int k = 0; k < ng_n && pos + 2 + out_num_drafts < max_seq; ++k) {
                    out_drafts[out_num_drafts++] = ng[k];
                }
                return;
            }
        }

        // Fast Path 1: Confidence-gated self-MTP chaining (high threshold on cold NVMe so rejected drafts
        // never waste SSD reads; stays inside T<=4 pipelined/1-CB fast path unless exact 4-gram matched!)
        const int mtp_chain_lim = std::min(cap, 3);
        const bool all_in_ram = (resident_backbone_count == cfg.num_layers * cfg.num_experts);
        const float c0_th = all_in_ram ? 0.78f : 0.85f;
        const float c1_th = all_in_ram ? 0.78f : 0.85f;
        if (conf0 >= c0_th && mtp_chain_lim >= 2) {
            const float* ch = static_cast<const float*>([b_mtp_chain_h contents]);
            int32_t prev_d = d0;
            float prev_c = conf0;
            for (int step_i = 1; step_i < mtp_chain_lim; ++step_i) {
                float thresh = (step_i == 1) ? c0_th : c1_th;
                if (prev_c < thresh || is_stop(prev_d)) break;
                if (pos + 2 + out_num_drafts >= max_seq || mtp_pos + 2 + out_num_drafts >= max_seq) break;
                float next_c = 0.0f;
                int32_t next_d = run_mtp(ch, &prev_d, 1, /*advance_pos=*/false, /*pos_offset=*/step_i - 1,
                                         /*compute_draft=*/true, next_c, mtp_ms);
                if (next_d < 0) break;
                out_drafts[out_num_drafts++] = next_d;
                prev_d = next_d;
                prev_c = next_c;

                // After each chained MTP token, check if (..., prev_d) now hits a 4/5-gram in history -> fill rest for FREE!
                if (out_num_drafts < cap && !is_stop(next_d)) {
                    int32_t tail[5] = {};
                    int tl = 0;
                    const int hlen = int(tok_history.size());
                    int need_hist = std::max(0, 5 - (1 + out_num_drafts));
                    for (int h = std::max(0, hlen - need_hist); h < hlen && tl < 5; ++h) tail[tl++] = tok_history[size_t(h)];
                    if (tl < 5) tail[tl++] = base_tok;
                    for (int j = 0; j < out_num_drafts && tl < 5; ++j) tail[tl++] = out_drafts[j];
                    int32_t ng[kMaxSpecDrafts] = {};
                    int ng_n = 0;
                    int ng_cap = all_in_ram ? (cap - out_num_drafts) : std::min(3 - out_num_drafts, cap - out_num_drafts);
                    if (ng_cap > 0) {
                        match_ngram_drafts(tail, tl, ng_cap, ng, ng_n, /*min_gram=*/4);
                        if (ng_n > 0) {
                            for (int k = 0; k < ng_n && pos + 2 + out_num_drafts < max_seq; ++k) {
                                out_drafts[out_num_drafts++] = ng[k];
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    void begin_forward(int T) {
        apply_budget();
        if (step_ws > 0) {  // one decode step (forward + MTP head) since the previous forward started
            ws_ema = 0.8 * ws_ema + 0.2 * step_ws;
            if (dual_arena) {
                ws_hot_ema  = 0.8 * ws_hot_ema  + 0.2 * step_ws_hot;
                ws_cold_ema = 0.8 * ws_cold_ema + 0.2 * step_ws_cold;
            }
            step_ws = 0;
            step_ws_hot = 0;
            step_ws_cold = 0;
            choose_policy();
        }
        total_steps_seen += uint32_t(T);
        if ((total_steps_seen & 63u) < uint32_t(T)) {
            for (auto& f : key_freq) f >>= 1;
        }
    }

    // Routed-expert parameters live in a buffer (not setBytes) so a command buffer can be encoded before routing.
    // Slot (2*l) = Phase 0 (all ready RAM hits, accum_mode=0); Slot (2*l+1) = Phase 1 (misses/prefetches, accum_mode=1).
    void write_route(int l, int T, const int* req_exp, const uint32_t* slots, const float* req_w, const MoeExpertParamsTN& mp_tn, int uniq, int n_ready, bool use_split) {
        uint8_t* dst0 = static_cast<uint8_t*>([b_route_params contents]) + size_t(2 * l) * kRouteStride;
        uint32_t* ind0 = static_cast<uint32_t*>([b_route_indirect contents]) + size_t(2 * l) * 4;
        const uint32_t gu_tgs = uint32_t((cfg.moe_inter + 3) / 4);
        if (T == 1) {
            MoeExpertParams mp{};
            for (int k = 0; k < cfg.top_k; ++k) {
                mp.slots[k] = slot_off_4k[slots[k]];
                mp.weights[k] = req_w[k];
                uint64_t fs = (uint64_t(l) * expert_num + uint64_t(req_exp[k])) % experts_total_slots;
                mp.fmt[k] = (req_w[k] == 0.0f) ? 0u : expert_fmt(fs);
            }
            mp.expert_stride = kSlotAlign;
            mp.hidden_dim = uint32_t(cfg.hidden_size);
            mp.moe_inter = uint32_t(cfg.moe_inter);
            mp.top_k = uint32_t(cfg.top_k);
            mp.group_size = uint32_t(cfg.expert_group_size);
            mp.flags = moe_flags();
            mp.k_begin = 0;
            mp.k_end = uint32_t(cfg.top_k);
            mp.accum_mode = 0;
            mp.gw_off = uint32_t(ef[0].offset); mp.gs_off = uint32_t(ef[1].offset); mp.gb_off = uint32_t(ef[2].offset);
            mp.uw_off = uint32_t(ef[3].offset); mp.us_off = uint32_t(ef[4].offset); mp.ub_off = uint32_t(ef[5].offset);
            mp.dw_off = uint32_t(ef[6].offset); mp.ds_off = uint32_t(ef[7].offset); mp.db_off = uint32_t(ef[8].offset);
            mp.c_gw_off = uint32_t(cf[0].offset); mp.c_gs_off = uint32_t(cf[1].offset); mp.c_gb_off = uint32_t(cf[2].offset);
            mp.c_uw_off = uint32_t(cf[3].offset); mp.c_us_off = uint32_t(cf[4].offset); mp.c_ub_off = uint32_t(cf[5].offset);
            mp.c_dw_off = uint32_t(cf[6].offset); mp.c_ds_off = uint32_t(cf[7].offset); mp.c_db_off = uint32_t(cf[8].offset);
            std::memcpy(dst0, &mp, sizeof(mp));
            ind0[0] = gu_tgs; ind0[1] = uint32_t(cfg.top_k); ind0[2] = 1;
        } else if (!use_split) {
            std::memcpy(dst0, &mp_tn, sizeof(mp_tn));
            ind0[0] = gu_tgs; ind0[1] = mp_tn.num_unique; ind0[2] = 1;
        } else {
            int kept = int(mp_tn.num_unique);
            MoeExpertParamsTN p0 = mp_tn;
            p0.u_begin = 0; p0.u_end = uint32_t(n_ready); p0.accum_mode = 0;
            std::memcpy(dst0, &p0, sizeof(p0));
            ind0[0] = gu_tgs; ind0[1] = uint32_t(n_ready); ind0[2] = 1;

            uint8_t* dst1 = dst0 + kRouteStride;
            uint32_t* ind1 = ind0 + 4;
            MoeExpertParamsTN p1 = mp_tn;
            p1.u_begin = uint32_t(n_ready); p1.u_end = uint32_t(kept); p1.accum_mode = 1;
            std::memcpy(dst1, &p1, sizeof(p1));
            ind1[0] = gu_tgs; ind1[1] = uint32_t(kept - n_ready); ind1[2] = 1;
        }
    }

    // Write ONLY Phase 1 (slot 2*l+1) when GPU already wrote Phase 0 (slot 2*l) via gpu_router_resolve!
    void write_route_phase1(int l, int T, const MoeExpertParams& mp_t1_p1, const MoeExpertParamsTN& mp_tn, int n_ready) {
        uint8_t* dst1 = static_cast<uint8_t*>([b_route_params contents]) + size_t(2 * l + 1) * kRouteStride;
        uint32_t* ind1 = static_cast<uint32_t*>([b_route_indirect contents]) + size_t(2 * l + 1) * 4;
        const uint32_t gu_tgs = uint32_t((cfg.moe_inter + 3) / 4);
        if (T == 1) {
            std::memcpy(dst1, &mp_t1_p1, sizeof(mp_t1_p1));
            ind1[0] = gu_tgs; ind1[1] = mp_t1_p1.k_end - mp_t1_p1.k_begin; ind1[2] = 1;
        } else {
            int kept = int(mp_tn.num_unique);
            MoeExpertParamsTN p1 = mp_tn;
            p1.u_begin = uint32_t(n_ready); p1.u_end = uint32_t(kept); p1.accum_mode = 1;
            std::memcpy(dst1, &p1, sizeof(p1));
            ind1[0] = gu_tgs; ind1[1] = uint32_t(kept - n_ready); ind1[2] = 1;
        }
    }

    void encode_shared_expert(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, int T) {
        if (!lw.moe.has_shared) return;
        encode_qmv(enc, lw.moe.shared_gate, b_mixed, b_sh_g, T);
        encode_qmv(enc, lw.moe.shared_up,   b_mixed, b_sh_u, T);
        uint32_t sh_n = uint32_t(T * cfg.shared_inter);
        [enc setComputePipelineState:p_swiglu];
        [enc setBuffer:b_sh_g offset:0 atIndex:0];
        [enc setBuffer:b_sh_u offset:0 atIndex:1];
        [enc setBuffer:b_sh_h offset:0 atIndex:2];
        [enc setBytes:&sh_n length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(sh_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_qmv(enc, lw.moe.shared_down, b_sh_h, b_sh_y, T);
        if (lw.moe.has_shared_gate) {
            encode_qmv(enc, lw.moe.shared_expert_gate, b_mixed, b_sh_gate, T);
        }
    }

    void encode_routed_experts_phase(id<MTLComputeCommandEncoder> enc, int l, int T, int phase) {
        const size_t slot = size_t(2 * l + phase);
        const size_t off = slot * kRouteStride;
        if (has_expert_index && phase == 0) {
            [enc setComputePipelineState:p_had128];
            [enc setBuffer:b_mixed offset:0 atIndex:0];
            [enc setBuffer:b_mixed_had offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(T * (cfg.hidden_size / 128)), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        id<MTLComputePipelineState> gu = T == 1 ? p_moe_gu : (T == 2 ? p_moe_gu_t2_fast : p_moe_gu_tn);
        id<MTLComputePipelineState> dn = T == 1 ? p_moe_down : (T == 2 ? p_moe_down_t2_fast : p_moe_down_tn);
        [enc setComputePipelineState:gu];
        [enc setBuffer:b_mixed offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_ex_h_all offset:0 atIndex:2];
        [enc setBuffer:b_route_params offset:off atIndex:3];
        [enc setBuffer:(has_expert_index ? b_mixed_had : b_mixed) offset:0 atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_route_indirect indirectBufferOffset:slot * 16
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (has_expert_index) {
            if (T == 1) {
                [enc setComputePipelineState:p_had128_h_t1];
                [enc setBuffer:b_ex_h_all offset:0 atIndex:0];
                [enc setBuffer:b_route_params offset:off atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.moe_inter / 128), uint32_t(cfg.top_k), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_had128_h_tn];
                [enc setBuffer:b_ex_h_all offset:0 atIndex:0];
                [enc setBuffer:b_route_params offset:off atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.moe_inter / 128), uint32_t(kMaxUniqTN), uint32_t(T))
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc setComputePipelineState:dn];
        [enc setBuffer:b_ex_h_all offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:(b_sh_y ? b_sh_y : b_branch) offset:0 atIndex:2];
        [enc setBuffer:(b_sh_gate ? b_sh_gate : b_argmax_probs) offset:0 atIndex:3];
        [enc setBuffer:b_branch offset:0 atIndex:4];
        [enc setBuffer:b_route_params offset:off atIndex:5];
        uint32_t dn_tgs = (T <= 2) ? uint32_t((cfg.hidden_size + 7) / 8) : uint32_t((cfg.hidden_size + 3) / 4);
        [enc dispatchThreadgroups:MTLSizeMake(dn_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_lm_argmax(id<MTLComputeCommandEncoder> enc, int T) {
        encode_final_norm_off(enc, b_hyper, 0, b_mixed, 0, T);
        encode_qmv(enc, lm_head, b_mixed, b_logits, T);
        uint32_t vocab = uint32_t(cfg.vocab_size);
        [enc setComputePipelineState:p_argmax_conf];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_argmax_ids offset:0 atIndex:1];
        [enc setBuffer:b_argmax_probs offset:0 atIndex:2];
        [enc setBytes:&vocab length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ======================= D29: DFlash2 block drafter =======================
    void df_set(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipe) { [enc setComputePipelineState:pipe]; }

    // Drafter matmuls: rows T = block or block-1. mode 0: the engine's default (4-row passes below
    // mma_min_t), 1: 32x32 MMA for every T >= 2 (weights read once), 2 (default): MMA only for the target
    // lm_head (measured: MMA halves the 286 MB head pass but under-occupies the GPU on the 2-6K-row layer matrices).
    int df_mm_mode() const { static const int m = getenv("UNDERTOW_DFLASH_MMA") ? atoi(getenv("UNDERTOW_DFLASH_MMA")) : 2; return m; }
    void df_mm(id<MTLComputeCommandEncoder> enc, const QProj& p, id<MTLBuffer> x, uint64_t x_off,
               id<MTLBuffer> y, uint64_t y_off, int T, bool is_head = false) {
        const int saved = mma_min_t;
        const int m = df_mm_mode();
        if (m == 1 || (m == 2 && is_head)) mma_min_t = 2;
        encode_qmv_off(enc, p, x, x_off, y, y_off, T);
        mma_min_t = saved;
    }

    void encode_df_tap(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, uint32_t src_stride, int slot, int T) {
        DfParams p{};
        p.hidden = uint32_t(df.target_hidden); p.rows = uint32_t(T); p.n_taps = uint32_t(df.ntaps);
        p.slot = uint32_t(slot); p.src_stride = src_stride;
        df_set(enc, p_df_tap);
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:df.taps_buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(p.hidden, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void df_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> r, id<MTLBuffer> add, uint64_t w_off,
                 id<MTLBuffer> y, int rows) {
        DfParams p{};
        p.hidden = uint32_t(df.H); p.eps = df.eps; p.flags = add ? 4u : 0u;
        df_set(enc, p_df_norm);
        [enc setBuffer:r offset:0 atIndex:0];
        [enc setBuffer:(add ? add : r) offset:0 atIndex:1];
        [enc setBuffer:df.wbuf offset:w_off atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // flags: 1 per-head rms-norm (w_off), 2 RoPE, 8 scale. ring > 0 writes into ring slot (pos0 + row) % ring.
    void df_head(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t w_off, id<MTLBuffer> out,
                 int heads, int rows, int pos0, uint32_t ring, uint32_t flags, float scale) {
        DfParams p{};
        p.heads = uint32_t(heads); p.head_dim = uint32_t(df.hd); p.rows = uint32_t(rows); p.pos0 = uint32_t(pos0);
        p.ring = ring; p.flags = flags; p.eps = df.eps; p.theta = df.theta; p.scale = scale;
        df_set(enc, p_df_rope);
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:df.wbuf offset:w_off atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(uint32_t(heads), uint32_t(rows), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void df_conv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> coef, uint64_t base_off,
                 id<MTLBuffer> out, int side, int rows) {
        DfParams p{};
        p.hidden = uint32_t(df.H); p.rows = uint32_t(rows); p.groups = uint32_t(df.G); p.group_size = uint32_t(df.gsz);
        p.taps = uint32_t(df.ksz); p.side = uint32_t(side); p.block = uint32_t(df.B);
        df_set(enc, p_df_conv);
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:coef offset:0 atIndex:1];
        [enc setBuffer:df.wbuf offset:base_off atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(p.hidden, p.rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Context: rows [0, n) of the tap buffer (target features of committed tokens at positions pos0..) ->
    // fc -> hidden_norm -> per layer K (k_norm, RoPE) and V into the ring caches.
    void encode_df_ctx(id<MTLComputeCommandEncoder> enc, int n, int pos0) {
        if (n <= 0) return;
        df_mm(enc, df.fc, df.taps_buf, 0, df.ctx, 0, n);
        df_norm(enc, df.ctx, nil, df.hidden_norm, df.ctx, n);
        const float vs = df.v_scale != 0.0f ? df.v_scale : 1.0f;
        for (int l = 0; l < df.L; ++l) {
            const DfLayer& dl = df.layers[size_t(l)];
            df_mm(enc, dl.k, df.ctx, 0, df.ktmp, 0, n);
            df_mm(enc, dl.v, df.ctx, 0, df.vtmp, 0, n);
            df_head(enc, df.ktmp, dl.k_norm, df.kring[size_t(l)], df.nkv, n, pos0, uint32_t(df.ring), 1u | 2u, 1.0f);
            df_head(enc, df.vtmp, 0, df.vring[size_t(l)], df.nkv, n, pos0, uint32_t(df.ring), 8u, vs);
        }
    }

    // Block [anchor, mask x (rows-1)] at positions P..P+rows-1 (embeddings already in df.r) -> draft hidden
    // df.y, top-k candidates of rows 1..rows-1 through the target head, selector projection df.g. The block is
    // causal (attention and conv), so running only the first `rows` <= block_size rows gives exactly the
    // first rows-1 proposals of the full block: fewer drafts cost proportionally less.
    void encode_df_block(id<MTLComputeCommandEncoder> enc, int P, int rows) {
        const int B = rows;
        const uint64_t rowH = uint64_t(df.H) * sizeof(float);
        const float vs = df.v_scale != 0.0f ? df.v_scale : 1.0f;
        for (int l = 0; l < df.L; ++l) {
            const DfLayer& dl = df.layers[size_t(l)];
            df_norm(enc, df.r, l == 0 ? nil : df.a2, dl.in_norm, df.h, B);
            id<MTLBuffer> hin = df.h;
            if (df.ksz > 0) {
                df_mm(enc, dl.aconv, df.h, 0, df.coef, 0, B);
                df_conv(enc, df.h, df.coef, dl.abase, df.h2, 0, B);
                hin = df.h2;
            }
            df_mm(enc, dl.q, hin, 0, df.q, 0, B);
            df_mm(enc, dl.k, hin, 0, df.k, 0, B);
            df_mm(enc, dl.v, hin, 0, df.v, 0, B);
            df_head(enc, df.q, dl.q_norm, df.q, df.nh, B, P, 0u, 1u | 2u, 1.0f);
            df_head(enc, df.k, dl.k_norm, df.kring[size_t(l)], df.nkv, B, P, uint32_t(df.ring), 1u | 2u, 1.0f);
            df_head(enc, df.v, 0, df.vring[size_t(l)], df.nkv, B, P, uint32_t(df.ring), 8u, vs);
            DfParams ap{};
            ap.head_dim = uint32_t(df.hd); ap.q_heads = uint32_t(df.nh); ap.kv_heads = uint32_t(df.nkv);
            ap.pos0 = uint32_t(P); ap.ring = uint32_t(df.ring); ap.window = uint32_t(df.windows[size_t(l)]);
            ap.scale = 1.0f / std::sqrt(float(df.hd));
            df_set(enc, p_df_attn);
            [enc setBuffer:df.q offset:0 atIndex:0];
            [enc setBuffer:df.kring[size_t(l)] offset:0 atIndex:1];
            [enc setBuffer:df.vring[size_t(l)] offset:0 atIndex:2];
            [enc setBuffer:df.att offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(df.nh), uint32_t(B), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            df_mm(enc, dl.o, df.att, 0, df.a, 0, B);
            id<MTLBuffer> aout = df.a;
            if (df.ksz > 0) { df_conv(enc, df.a, df.coef, dl.abase, df.a2, 1, B); aout = df.a2; }
            df_norm(enc, df.r, aout, dl.post_norm, df.h, B);
            hin = df.h;
            if (df.ksz > 0) {
                df_mm(enc, dl.mconv, df.h, 0, df.coef2, 0, B);
                df_conv(enc, df.h, df.coef2, dl.mbase, df.h2, 0, B);
                hin = df.h2;
            }
            df_mm(enc, dl.gate, hin, 0, df.gate, 0, B);
            df_mm(enc, dl.up, hin, 0, df.up, 0, B);
            uint32_t n = uint32_t(B * df.I);
            df_set(enc, p_df_swiglu);
            [enc setBuffer:df.gate offset:0 atIndex:0];
            [enc setBuffer:df.up offset:0 atIndex:1];
            [enc setBuffer:df.act offset:0 atIndex:2];
            [enc setBytes:&n length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (df.ksz > 0) {
                df_mm(enc, dl.down, df.act, 0, df.a, 0, B);
                df_conv(enc, df.a, df.coef2, dl.mbase, df.a2, 1, B);
            } else {
                df_mm(enc, dl.down, df.act, 0, df.a2, 0, B);
            }
        }
        df_norm(enc, df.r, df.a2, df.final_norm, df.y, B);
        const int R = B - 1;
        df_mm(enc, lm_head, df.y, rowH, df.logits, 0, R, true);
        DfParams tp{};
        tp.vocab = uint32_t(df.vocab); tp.k = uint32_t(df.topk); tp.chunk = 4096u;
        uint32_t no_ids = 0, with_ids = 1;
        df_set(enc, p_df_topk);
        [enc setBuffer:df.logits offset:0 atIndex:0];
        [enc setBuffer:df.tk_i1 offset:0 atIndex:1];
        [enc setBuffer:df.tk_v1 offset:0 atIndex:2];
        [enc setBuffer:df.tk_i1 offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        [enc setBytes:&no_ids length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t(df.chunks), uint32_t(R), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        DfParams tp2 = tp;
        tp2.vocab = uint32_t(df.chunks * df.topk);
        [enc setBuffer:df.tk_v1 offset:0 atIndex:0];
        [enc setBuffer:df.tk_i1 offset:0 atIndex:1];
        [enc setBuffer:df.tk_v2 offset:0 atIndex:2];
        [enc setBuffer:df.tk_i2 offset:0 atIndex:3];
        [enc setBytes:&tp2 length:sizeof(tp2) atIndex:4];
        [enc setBytes:&with_ids length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(R), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (df.rank > 0) df_mm(enc, df.hid_proj, df.y, rowH, df.g, 0, R);
    }

    // Greedy selector walk on the CPU over memory-mapped codebooks (only the path rows are touched).
    int df_walk(int32_t anchor, int max_drafts, int32_t* out) {
        const int R = df.B - 1, K = df.topk, rank = df.rank;
        const float* vals = static_cast<const float*>([df.tk_v2 contents]);
        const int32_t* ids = static_cast<const int32_t*>([df.tk_i2 contents]);
        const float* g = static_cast<const float*>([df.g contents]);
        int n = std::min(max_drafts, R);
        int32_t pred = anchor;
        std::vector<float> ag(size_t(std::max(rank, 1)));
        for (int e = 0; e < n; ++e) {
            const float* ve = vals + size_t(e) * size_t(K);
            const int32_t* ie = ids + size_t(e) * size_t(K);
            if (rank > 0 && df.pred_cb) {
                const uint16_t* A = df.pred_cb + size_t(pred) * size_t(rank);
                const float* ge = g + size_t(e) * size_t(rank);
                for (int r = 0; r < rank; ++r) ag[size_t(r)] = bf16_to_f32_host(A[r]) * ge[r];
            }
            int best = 0;
            float best_s = -INFINITY;
            for (int c = 0; c < K; ++c) {
                if (ie[c] < 0) continue;
                float u = ve[c] * df.out_mult;
                if (df.softcap > 0.0f) u = std::tanh(u / df.softcap) * df.softcap;
                float sc = u;
                if (rank > 0 && df.succ_cb) {
                    const uint16_t* Bc = df.succ_cb + size_t(ie[c]) * size_t(rank);
                    float d = 0.0f;
                    for (int r = 0; r < rank; ++r) d += ag[size_t(r)] * bf16_to_f32_host(Bc[r]);
                    sc += d;
                }
                if (sc > best_s) { best_s = sc; best = c; }
            }
            out[e] = ie[best];
            pred = ie[best];
        }
        return n;
    }

    // One drafter call: append `n_ctx` committed rows of the tap buffer at positions ctx_pos0.., then (if
    // want_draft) draft from `anchor` at position P. One command buffer, one wait.
    int df_step(int n_ctx, int ctx_pos0, int32_t anchor, int P, bool want_draft, int max_drafts, int32_t* out,
                StepTiming* timing) {
        const double t0 = now_ms();
        const int n_rows = 1 + std::max(0, std::min(max_drafts, df.B - 1));
        if (want_draft) {
            float* rr = static_cast<float*>([df.r contents]);
            load_embed_vec(anchor, rr);
            for (int b = 1; b < n_rows; ++b)
                std::memcpy(rr + size_t(b) * size_t(df.H), df.mask_embed.data(), size_t(df.H) * sizeof(float));
        }
        if (df.dump && n_ctx > 0) {
            int32_t hdr[3] = {1, n_ctx, ctx_pos0};
            fwrite(hdr, 4, 3, df.dump);
            fwrite([df.taps_buf contents], 4, size_t(n_ctx) * size_t(df.ntaps) * size_t(df.target_hidden), df.dump);
        }
        static const bool prof = getenv("UNDERTOW_DFLASH_PROF") != nullptr;
        if (prof && want_draft) {  // UNDERTOW_DFLASH_PROF: GPU time of context append and block, measured apart
            static double acc[4] = {0, 0, 0, 0};
            static int calls = 0;
            auto run = [&](int idx, auto&& fn) {
                id<MTLCommandBuffer> c1 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
                fn(e1);
                [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
                acc[idx] += (c1.GPUEndTime - c1.GPUStartTime) * 1e3;
            };
            run(0, [&](id<MTLComputeCommandEncoder> e) { encode_df_ctx(e, n_ctx, ctx_pos0); });
            run(1, [&](id<MTLComputeCommandEncoder> e) { encode_df_block(e, P, n_rows); });
            if (++calls % 16 == 0)
                fprintf(stderr, "dflash prof (ms/call): ctx=%.2f block+head=%.2f\n", acc[0] / calls, acc[1] / calls);
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_df_ctx(enc, n_ctx, ctx_pos0);
        if (want_draft) encode_df_block(enc, P, n_rows);
        [enc endEncoding];
        [cb commit];
        int n = 0;
        if (want_draft) {
            [cb waitUntilCompleted];
            n = df_walk(anchor, max_drafts, out);
            if (df.dump) {
                int32_t hdr[5] = {2, anchor, P, n_rows, df.topk};
                fwrite(hdr, 4, 5, df.dump);
                fwrite([df.y contents], 4, size_t(n_rows) * size_t(df.H), df.dump);
                fwrite([df.tk_i2 contents], 4, size_t(n_rows - 1) * size_t(df.topk), df.dump);
                int32_t d[64] = {};
                for (int i = 0; i < n; ++i) d[i] = out[i];
                int32_t nn = n;
                fwrite(&nn, 4, 1, df.dump);
                fwrite(d, 4, size_t(n), df.dump);
                fflush(df.dump);
            }
            if (timing) { timing->draft_ms += now_ms() - t0; timing->gpu_busy_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; }
        }
        return n;
    }

    // Diagnostic: after layer l finished (b_hyper = streams after l), record the candidate tap vectors.
    void tap_mix_into(float* dst, const LayerWeights* next_lw) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (next_lw) encode_pre_attn(enc, *next_lw, b_hyper, b_tapmix, nil, 1);
        else encode_final_norm_off(enc, b_hyper, 0, b_tapmix, 0, 1);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(dst, [b_tapmix contents], size_t(cfg.hidden_size) * sizeof(float));
    }

    void tap_after_layer(int l) {
        const size_t hcw = size_t(cfg.hc_width), hid = size_t(cfg.hidden_size);
        const size_t per = 2 * hcw + 3 * hid;
        tap_rec.resize(per * tap_layers.size());
        const float* hp = static_cast<const float*>([b_hyper contents]);
        for (size_t i = 0; i < tap_layers.size(); ++i) {
            const int L = tap_layers[i];
            float* r = tap_rec.data() + i * per;
            const LayerWeights* nxt = (l + 1 < cfg.num_layers) ? &layers[l + 1] : nullptr;
            if (l == L - 1) {
                std::memcpy(r, hp, hcw * sizeof(float));
                if (nxt) tap_mix_into(r + 2 * hcw, nxt);
            }
            if (l == L) {
                std::memcpy(r + hcw, hp, hcw * sizeof(float));
                if (nxt) tap_mix_into(r + 2 * hcw + hid, nxt);
                else std::fill(r + 2 * hcw + hid, r + 2 * hcw + 2 * hid, 0.0f);
                tap_mix_into(r + 2 * hcw + 2 * hid, nullptr);
            }
        }
    }

    // Sprint 3B-1: Single-Command-Buffer Zero-Sync All-Hit Fast Path!
    // Active automatically whenever all backbone experts are resident in RAM: encodes all layers + lm_head + argmax
    // into ONE MTLCommandBuffer and ONE MTLComputeCommandEncoder with ZERO CPU<->GPU roundtrips!
    void forward_40_allhit(const int32_t* toks, int T, bool compute_logits, StepTiming* timing, int32_t* out_argmax) {
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0;
            begin_forward(T);

            double t0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - t0;

            if (cfg.has_ple) {
                double tp0 = now_ms();
                float* ple_out = static_cast<float*>([b_ple_emb contents]);
                int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                for (int b = 0; b < T; ++b) {
                    load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * size_t(cfg.hidden_size));
                    h0 = h1; h1 = int64_t(toks[b]);
                }
                t_ple = now_ms() - tp0;
            }

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int l = 0; l < cfg.num_layers; ++l) {
                int ai = attn_idx[l];
                encode_layer_partA(enc, layers[l], gdn_idx[l],
                                   ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                   (ai >= 0 && kv_q8) ? k_scales[ai] : nil, (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                   b_hyper, pos, T, nullptr);
                encode_gpu_router_resolve(enc, l, T);
                encode_shared_expert(enc, layers[l], T);
                encode_routed_experts_phase(enc, l, T, 0);
                encode_hc_write(enc, b_hyper, b_branch, b_inj, T);
            }
            if (compute_logits) encode_lm_argmax(enc, T);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            double gpu_busy = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            if (compute_logits) {
                const int32_t* ids_gpu = static_cast<const int32_t*>([b_argmax_ids contents]);
                for (int b = 0; b < T; ++b) out_argmax[b] = ids_gpu[b];
            }
            if (timing) {
                double wall = now_ms() - t_start;
                int lookups = cfg.num_layers * cfg.top_k;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->gpu_busy_ms += gpu_busy;
                timing->syncs += 1;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += lookups;
                timing->cache_total += lookups;
                timing->unique_experts += lookups;
            }
        }
    }

    // Stage 2 + Sprint 3B-1 pipelined forward (no checkpoints). Per layer l the command buffer is:
    //   [partA(l) + gpu_router_resolve(l) + signal router(l) unless fused into l-1]
    //   shared expert(l) + Phase 0 RAM hits(l) (ZERO CPU wait!) | wait ready(l) | Phase 1 misses(l)
    //   hc write [partA(l+1) + gpu_router_resolve(l+1) + signal router(l+1) | lm head + argmax]
    void forward_40_pipe(const int32_t* toks, int T, bool compute_logits, StepTiming* timing, int32_t* out_argmax) {
        if (gpu_route_enabled && !SwReplay::get() &&
            resident_backbone_count == cfg.num_layers * cfg.num_experts &&
            tail_skip_rank >= cfg.top_k && T <= 4) {
            forward_40_allhit(toks, T, compute_logits, timing, out_argmax);
            return;
        }
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, sw_route = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0, total_pref_hits = 0, total_pref_issued = 0;
            const bool use_prefetch = (cur_prefk() > 0 && T <= (pref_t4 ? 4 : 2));
            const bool use_gpu_route = gpu_route_enabled && !SwReplay::get() && split_moe;
            PrefetchState pref;
            id<MTLIOCommandBuffer> bank_pref_iocb[2] = {nil, nil};
            std::vector<std::pair<int, int16_t>> bank_pref_pending[2];
            auto publish_bank_pending = [&](int bidx) {
                for (const auto& kv : bank_pref_pending[bidx]) {
                    if (key_to_slot[kv.first] == kv.second) set_gpu_k2s(kv.first, kv.second);
                }
                bank_pref_pending[bidx].clear();
            };
            begin_forward(T);
            io_lat_us.store(0);


            double t0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - t0;

            const uint64_t base = route_seq;
            route_seq += uint64_t(cfg.num_layers + 1);
            auto fused = [&](int l) { return l + 1 < cfg.num_layers && !layers[l + 1].has_ple; };
            auto partA = [&](id<MTLComputeCommandEncoder> enc, int nl) {
                int ai = attn_idx[nl];
                const LayerWeights* pred_after =
                    (use_prefetch && nl + 1 < cfg.num_layers && !layers[nl + 1].has_ple &&
                     (!cfg.has_ple || nl >= 1)) ? &layers[nl + 1] : nullptr;
                encode_layer_partA(enc, layers[nl], gdn_idx[nl],
                                   ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                   (ai >= 0 && kv_q8) ? k_scales[ai] : nil, (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                   b_hyper, pos, T, pred_after);
                if (use_gpu_route) encode_gpu_router_resolve(enc, nl, T);
            };
            const bool use_split = split_moe && (T >= 2);
            std::vector<id<MTLCommandBuffer>> cbs;
            cbs.reserve(size_t(cfg.num_layers));
            auto encode_layer = [&](int l) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (l == 0 || !fused(l - 1)) {
                    partA(enc, l);
                    [enc endEncoding];
                    [cb encodeSignalEvent:router_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                }
                encode_shared_expert(enc, layers[l], T);
                if (use_gpu_route) {
                    // Sprint 3B-1: Phase 0 RAM hits execute IMMEDIATELY with ZERO CPU/hits_event wait!
                    encode_routed_experts_phase(enc, l, T, 0);
                    [enc endEncoding];
                    [cb encodeWaitForEvent:ready_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 1);
                } else if (use_split) {
                    [enc endEncoding];
                    [cb encodeWaitForEvent:hits_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 0);
                    [enc endEncoding];
                    [cb encodeWaitForEvent:ready_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 1);
                } else {
                    [enc endEncoding];
                    [cb encodeWaitForEvent:ready_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 0);
                }
                encode_hc_write(enc, b_hyper, b_branch, b_inj, T);
                if (fused(l)) {
                    partA(enc, l + 1);
                    [enc endEncoding];
                    [cb encodeSignalEvent:router_event value:base + l + 2];
                } else {
                    if (l == cfg.num_layers - 1 && compute_logits) encode_lm_argmax(enc, T);
                    [enc endEncoding];
                }
                [cb commit];
                cbs.push_back(cb);
            };
            auto wait_router = [&](int l, bool after_io) {
                const uint64_t v = base + l + 1;
                if (router_event.signaledValue >= v) return;
                const double tw = now_ms();
                while (router_event.signaledValue < v) {
                    if (after_io) usleep(10);
                    if (now_ms() - tw > 20000.0) {
                        fprintf(stderr, "undertow: GPU stalled before router of layer %d (cb status %ld)\n", l,
                                (long)cbs.back().status);
                        abort();
                    }
                }
            };
            bool prev_io = false;

            encode_layer(0);
            for (int l = 0; l < cfg.num_layers; ++l) {
                @autoreleasepool {
                    wait_router(l, prev_io);
                    double sw_r0 = now_ms();

                    int req_exp[kMaxUniqTN];
                    float req_w[kMaxUniqTN];
                    if (use_gpu_route) {
                        const GpuRouteOut* gro = static_cast<const GpuRouteOut*>([b_gpu_route_out contents]) + l;
                        const int n_req = T * cfg.top_k;
                        for (int i = 0; i < n_req; ++i) { req_exp[i] = gro->exp[i]; req_w[i] = gro->w[i]; }
                    } else {
                        const float* rlog = static_cast<const float*>([b_router contents]);
                        for (int b = 0; b < T; ++b) {
                            router_top_k(rlog + b * cfg.num_experts, cfg.num_experts, cfg.top_k,
                                         cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first,
                                         req_exp + b * cfg.top_k, req_w + b * cfg.top_k);
                        }
                    }
                    SwReplay* swr = (T == 1) ? SwReplay::get() : nullptr;
                    if (swr) swr->take(l, req_exp, req_w);
                    int pred_cand_exp[16] = {};
                    int pred_cand_n = 0;
                    const bool want_next_pref = use_prefetch && (l + 1 < cfg.num_layers) && !layers[l + 1].has_ple && (!cfg.has_ple || l >= 1);
                    if (want_next_pref) {
                        const float* prlog = static_cast<const float*>([b_pred_router contents]);
                        router_top_k_union(prlog, cfg.num_experts, T, cur_prefk(), prefetch_tau, cfg.router_sigmoid, pred_cand_exp, pred_cand_n);
                    }
                    if (want_next_pref && swr && swr->pref_prec >= 0.0f) pred_cand_n = swr->predict_next(cur_prefk(), cfg.num_experts, pred_cand_exp);

                    uint32_t slots[kMaxUniqTN] = {};
                    MoeExpertParams mp_t1_p1{};
                    MoeExpertParamsTN mp_tn{};
                    int miss_exp[kMaxUniqTN] = {};
                    uint32_t miss_slots[kMaxUniqTN] = {};
                    int miss_count = 0, hit_count = 0, uniq_count = 0, pref_hits_l = 0, n_ready = 0;
                    bool need_wait_pref = false;
                    resolve_expert_slots_tn(l, req_exp, req_w, T, slots, (T >= 2 ? &mp_tn : nullptr),
                                            miss_exp, miss_slots, miss_count, hit_count, uniq_count,
                                            use_prefetch ? (l & 1) : -1, use_prefetch ? &pref : nullptr,
                                            &pref_hits_l, &need_wait_pref, &n_ready, (T == 1 ? req_w : nullptr),
                                            /*allow_tail_skip=*/(compute_logits && T <= 2),
                                            /*gpu_phase0_mode=*/use_gpu_route,
                                            /*out_mp_t1_p1=*/(use_gpu_route && T == 1 ? &mp_t1_p1 : nullptr));
                    if (use_gpu_route) {
                        write_route_phase1(l, T, mp_t1_p1, mp_tn, n_ready);
                    } else {
                        write_route(l, T, req_exp, slots, req_w, mp_tn, uniq_count, n_ready, use_split);
                    }
                    sw_route += now_ms() - sw_r0;
                    total_hits += hit_count; total_lookups += uniq_count; total_uniq += uniq_count;
                    total_pref_hits += pref_hits_l;

                    // Publish admitted misses & completed/waited prefetches into gpu_k2s BEFORE ready_event(l)
                    for (int m = 0; m < miss_count; ++m) {
                        if (miss_slots[m] < uint32_t(total_cache_slots)) {
                            int mk = l * cfg.num_experts + miss_exp[m];
                            if (key_to_slot[mk] == int16_t(miss_slots[m])) set_gpu_k2s(mk, int16_t(miss_slots[m]));
                        }
                    }
                    if (pref.layer == l && pref.count > 0) {
                        bool pref_safe = (need_wait_pref || pref.event_val == 0 || pref_event.signaledValue >= pref.event_val);
                        for (int j = 0; j < pref.count; ++j) {
                            if (pref.slots[j] < uint32_t(total_cache_slots)) {
                                int pk = l * cfg.num_experts + pref.exp_ids[j];
                                if (key_to_slot[pk] == int16_t(pref.slots[j])) {
                                    if (pref_safe) set_gpu_k2s(pk, int16_t(pref.slots[j]));
                                    else bank_pref_pending[l & 1].emplace_back(pk, int16_t(pref.slots[j]));
                                }
                            }
                        }
                    }

                    // Admit l+1 prefetch slots BEFORE signaling ready_event(l) (race-free eviction!)
                    PrefetchState next_pref;
                    int next_pref_nl = l + 1;
                    int next_pref_bank_base = total_cache_slots + (next_pref_nl & 1) * 32;
                    int np = 0, n_stage = 0;
                    if (want_next_pref && pred_cand_n > 0) {
                        for (int i = 0; i < pred_cand_n && np < cur_prefk(); ++i) {
                            int e = pred_cand_exp[i];
                            int key = next_pref_nl * cfg.num_experts + e;
                            if (key_to_slot[key] >= 0) continue;
                            uint32_t busy[kMaxUniqTN + 16];
                            int n_busy = 0;
                            for (int j = 0; j < T * cfg.top_k; ++j) busy[n_busy++] = slots[j];
                            if (pref.layer == l) for (int j = 0; j < pref.count; ++j) busy[n_busy++] = pref.slots[j];
                            int cs = admit_to_cache(key, busy, n_busy);
                            next_pref.exp_ids[np] = e;
                            next_pref.slots[np] = cs >= 0 ? uint32_t(cs) : uint32_t(next_pref_bank_base + n_stage++);
                            np++;
                        }
                    }

                    const uint64_t rv = base + l + 1;
                    const bool wait_pref = need_wait_pref && pref.event_val > 0;
                    uint64_t miss_ev = 0;
                    if (miss_count > 0 || wait_pref) {
                        id<MTLIOCommandBuffer> iocb = [io_queue commandBuffer];
                        for (int m = 0; m < miss_count; ++m) {
                            uint64_t file_slot = (uint64_t(l) * expert_num + uint64_t(miss_exp[m])) % experts_total_slots;
                            load_expert_io(iocb, miss_slots[m], file_slot);
                        }
                        if (miss_count > 0) [iocb signalEvent:io_event value:(miss_ev = ++io_event_val)];
                        if (wait_pref) [iocb waitForEvent:pref_event value:pref.event_val];
                        [iocb signalEvent:ready_event value:rv];
                        const double t_issue = now_ms();
                        std::atomic<uint64_t>* lat = &io_lat_us;
                        [iocb addCompletedHandler:^(id<MTLIOCommandBuffer>) {
                            lat->fetch_add(uint64_t((now_ms() - t_issue) * 1000.0));
                        }];
                        [iocb commit];
                        if (!use_gpu_route && use_split) hits_event.signaledValue = rv;
                        prev_io = true;
                    } else {
                        if (!use_gpu_route && use_split) hits_event.signaledValue = rv;
                        ready_event.signaledValue = rv;
                        prev_io = false;
                    }

                    if (np > 0) {
                        id<MTLIOCommandBuffer> __strong& prev_in_bank = bank_pref_iocb[next_pref_nl & 1];
                        if (prev_in_bank != nil) {
                            [prev_in_bank waitUntilCompleted];
                            prev_in_bank = nil;
                            publish_bank_pending(next_pref_nl & 1);
                        }
                        id<MTLIOCommandBuffer> iocb_p = [io_queue commandBuffer];
                        if (prefetch_mode == 0 && miss_ev > 0) [iocb_p waitForEvent:io_event value:miss_ev];
                        for (int j = 0; j < np; ++j) {
                            uint64_t file_slot = (uint64_t(next_pref_nl) * expert_num + uint64_t(next_pref.exp_ids[j])) % experts_total_slots;
                            load_expert_io(iocb_p, next_pref.slots[j], file_slot);
                        }
                        next_pref.event_val = ++pref_event_val;
                        [iocb_p signalEvent:pref_event value:next_pref.event_val];
                        [iocb_p commit];
                        next_pref.layer = next_pref_nl; next_pref.count = np; next_pref.stage_used = n_stage;
                        next_pref.bank_base = next_pref_bank_base;
                        next_pref.iocb = iocb_p;
                        bank_pref_iocb[next_pref_nl & 1] = iocb_p;
                        total_pref_issued += np;
                    }

                    if (cfg.has_ple && l == 0) {
                        double tp0 = now_ms();
                        float* ple_out = static_cast<float*>([b_ple_emb contents]);
                        int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                        for (int b = 0; b < T; ++b) {
                            load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * size_t(cfg.hidden_size));
                            h0 = h1; h1 = int64_t(toks[b]);
                        }
                        t_ple = now_ms() - tp0;
                    }

                    if (l + 1 < cfg.num_layers) encode_layer(l + 1);
                    pref = next_pref;
                }
            }
            [cbs.back() waitUntilCompleted];
            for (int bi = 0; bi < 2; ++bi) {
                if (bank_pref_iocb[bi] != nil) [bank_pref_iocb[bi] waitUntilCompleted];
                publish_bank_pending(bi);
            }
            if (pref.layer >= 0 && pref.count > 0) {
                for (int j = 0; j < pref.count; ++j) {
                    if (pref.slots[j] < uint32_t(total_cache_slots)) {
                        int pk = pref.layer * cfg.num_experts + pref.exp_ids[j];
                        if (key_to_slot[pk] == int16_t(pref.slots[j])) set_gpu_k2s(pk, int16_t(pref.slots[j]));
                    }
                }
            }
            double gpu_busy = 0;
            for (id<MTLCommandBuffer> cb : cbs) {
                if (cb.status == MTLCommandBufferStatusError) fprintf(stderr, "undertow: command buffer error %s\n", cb.error.localizedDescription.UTF8String);
                gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            }
            if (compute_logits) {
                const int32_t* ids_gpu = static_cast<const int32_t*>([b_argmax_ids contents]);
                for (int b = 0; b < T; ++b) out_argmax[b] = ids_gpu[b];
            }
            if (timing) {
                double wall = now_ms() - t_start;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->expert_io_ms += io_lat_us.load() / 1000.0;
                timing->gpu_busy_ms += gpu_busy;
                timing->route_ms += sw_route;
                timing->syncs += 1;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += total_hits;
                timing->cache_total += total_lookups;
                timing->unique_experts += total_uniq;
                timing->prefetch_hits += total_pref_hits;
                timing->prefetch_issued += total_pref_issued;
            }
        }
    }

    // Wide Batched Prefill Part A (T in 5..128, mutates cur_bank states in place!)
    void encode_layer_partA_pf(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                               int gdn_i, id<MTLBuffer> kc, id<MTLBuffer> vc,
                               id<MTLBuffer> ks, id<MTLBuffer> vs,
                               id<MTLBuffer> hyper_buf, int cur_pos, int T) {
        if (lw.df_tap >= 0 && df.on && df.tap_residual) encode_df_tap(enc, hyper_buf, uint32_t(cfg.hc_width), lw.df_tap, T);
        if (lw.has_ple) {
            encode_qmv(enc, ple.key_proj, b_ple_emb, b_ple_k, T);
            encode_qmv(enc, ple.value_proj, b_ple_emb, b_ple_v, T);
            encode_norm_grouped(enc, b_ple_k, ple.norm_key, b_ple_k, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            encode_norm_grouped(enc, hyper_buf, ple.norm_query, b_ple_q, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t hid = uint32_t(cfg.hidden_size);
            [enc setComputePipelineState:p_ple_gate];
            [enc setBuffer:b_ple_k offset:0 atIndex:0];
            [enc setBuffer:b_ple_q offset:0 atIndex:1];
            [enc setBuffer:b_ple_v offset:0 atIndex:2];
            [enc setBuffer:b_ple_gv offset:0 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.hc_streams), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_norm_grouped(enc, b_ple_gv, ple.norm_conv, b_ple_gn, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t wid = uint32_t(cfg.hc_width), bt = uint32_t(T);
            [enc setComputePipelineState:p_ple_conv_pf];
            [enc setBuffer:hyper_buf offset:0 atIndex:0];
            [enc setBuffer:b_ple_gv offset:0 atIndex:1];
            [enc setBuffer:b_ple_gn offset:0 atIndex:2];
            [enc setBuffer:ple_conv_state[cur_bank] offset:0 atIndex:3];
            [enc setBuffer:resident_buf offset:ple.conv_w.offset atIndex:4];
            [enc setBytes:&wid length:4 atIndex:5];
            [enc setBytes:&bt length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        encode_pre_attn(enc, lw, hyper_buf, b_mixed, b_inj, T);
        if (lw.df_tap >= 0 && df.on && !df.tap_residual) encode_df_tap(enc, b_mixed, uint32_t(cfg.hidden_size), lw.df_tap, T);

        if (lw.is_linear) {
            encode_qmv(enc, lw.gdn.qkv, b_mixed, b_qkv, T);
            encode_qmv(enc, lw.gdn.z,   b_mixed, b_z, T);
            encode_qmv(enc, lw.gdn.b,   b_mixed, b_b, T);
            encode_qmv(enc, lw.gdn.a,   b_mixed, b_a, T);

            uint32_t C = uint32_t(cfg.gdn_c), bt = uint32_t(T);
            [enc setComputePipelineState:p_gdn_conv_pf];
            [enc setBuffer:b_qkv offset:0 atIndex:0];
            [enc setBuffer:gdn_conv_states[cur_bank][gdn_i] offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.gdn.conv_w.offset atIndex:2];
            [enc setBuffer:b_conv_out offset:0 atIndex:3];
            [enc setBytes:&C length:4 atIndex:4];
            [enc setBytes:&bt length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_gdn_step_pf];
            [enc setBuffer:b_conv_out offset:0 atIndex:0];
            [enc setBuffer:b_a offset:0 atIndex:1];
            [enc setBuffer:b_b offset:0 atIndex:2];
            [enc setBuffer:resident_buf offset:lw.gdn.A_log.offset atIndex:3];
            [enc setBuffer:resident_buf offset:lw.gdn.dt_bias.offset atIndex:4];
            [enc setBuffer:gdn_states[cur_bank][gdn_i] offset:0 atIndex:5];
            [enc setBuffer:b_gdn_y offset:0 atIndex:6];
            [enc setBytes:&bt length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(cfg.gdn_vd / 4), uint32_t(cfg.gdn_hv)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            float eps = cfg.rms_eps;
            [enc setComputePipelineState:p_gdn_norm];
            [enc setBuffer:b_gdn_y offset:0 atIndex:0];
            [enc setBuffer:b_z offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.gdn.norm_w.offset atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.gdn_hv), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_qmv(enc, lw.gdn.out, b_gdn_y, b_branch, T);
        } else {
            encode_full_attn(enc, lw, kc, vc, ks, vs, cur_pos, T);
        }

        encode_hc_write(enc, hyper_buf, b_branch, b_inj, T);
        encode_pre_mlp(enc, lw, hyper_buf, b_mixed, b_inj, T);
        encode_router(enc, lw, b_mixed, b_router, T);
    }

    // Batched T<=128 MoE-free MTP KV priming during wide prefill
    void run_mtp_prefill(const float* hidden_src, const int32_t* next_toks, int T, double& out_mtp_ms) {
        if (!mtp.enabled || T <= 0) return;
        if (T <= 4) {
            float dc = 0.0f;
            run_mtp(hidden_src, next_toks, T, /*advance_pos=*/true, /*pos_offset=*/0, /*compute_draft=*/false, dc, out_mtp_ms);
            return;
        }
        @autoreleasepool {
            double tm0 = now_ms();
            float* ep = static_cast<float*>([b_mtp_emb contents]);
            for (int b = 0; b < T; ++b) load_embed_vec(next_toks[b], ep + size_t(b) * size_t(cfg.hidden_size));
            std::memcpy([b_mtp_hyper contents], hidden_src, size_t(T) * size_t(cfg.hc_width) * sizeof(float));

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_norm_grouped(enc, b_mtp_emb, mtp.pre_fc_norm_embedding, b_mtp_enorm, uint32_t(T), uint32_t(cfg.hidden_size), 1u, 1u);
            encode_qmv(enc, mtp.fc_embedding, b_mtp_enorm, b_mtp_eproj, T);
            encode_norm_grouped(enc, b_mtp_hyper, mtp.pre_fc_norm_hidden, b_mtp_hnorm, uint32_t(T), uint32_t(cfg.hc_width), 1u, 1u);
            encode_qmv(enc, mtp.fc_hidden, b_mtp_hnorm, b_mtp_hproj, T * cfg.hc_streams);

            uint32_t hid = uint32_t(cfg.hidden_size);
            [enc setComputePipelineState:p_mtp_fuse];
            [enc setBuffer:b_mtp_eproj offset:0 atIndex:0];
            [enc setBuffer:b_mtp_hproj offset:0 atIndex:1];
            [enc setBuffer:b_mtp_hyper offset:0 atIndex:2];
            [enc setBytes:&hid length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hid, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_layer_partA_pf(enc, mtp.layer, -1, mtp_k_cache, mtp_v_cache, mtp_k_scale, mtp_v_scale,
                                  b_mtp_hyper, mtp_pos, T);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            mtp_pos += T;
            out_mtp_ms += (now_ms() - tm0);
        }
    }

    void encode_pf_moe_wave(id<MTLComputeCommandEncoder> enc, uint32_t u_begin, uint32_t u_end, uint32_t total_pairs) {
        if (u_begin >= u_end) return;
        const uint32_t nu = u_end - u_begin;
        [enc setComputePipelineState:p_moe_gu_pf];
        [enc setBuffer:b_mixed offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_pf_h offset:0 atIndex:2];
        [enc setBuffer:b_pf_meta offset:0 atIndex:3];
        [enc setBuffer:(has_expert_index ? b_mixed_had : b_mixed) offset:0 atIndex:4];
        [enc setBytes:&u_begin length:4 atIndex:5];
        [enc setBytes:&u_end length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t((cfg.moe_inter + 3) / 4), nu, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (has_expert_index) {
            [enc setComputePipelineState:p_had128_h_pf];
            [enc setBuffer:b_pf_h offset:0 atIndex:0];
            [enc setBuffer:b_pf_meta offset:0 atIndex:1];
            [enc setBytes:&u_begin length:4 atIndex:2];
            [enc setBytes:&u_end length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.moe_inter / 128), total_pairs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        [enc setComputePipelineState:p_moe_down_pf];
        [enc setBuffer:b_pf_h offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_pf_y offset:0 atIndex:2];
        [enc setBuffer:b_pf_meta offset:0 atIndex:3];
        [enc setBytes:&u_begin length:4 atIndex:4];
        [enc setBytes:&u_end length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t((cfg.hidden_size + 7) / 8), nu, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Wide Batched Prefill (T in 5..128) with 32x32 MMA GEMM, Expert-Grouped MoE,
    // Hit/Miss GPU-NVMe Wave Overlap, and automatic Staging Wave Split (works even at cache=0!).
    void forward_40_prefill(const int32_t* toks, int T, bool compute_logits, StepTiming* timing, int32_t* out_last_argmax) {
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, t_io = 0, gpu_busy = 0, sw_route = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0;
            begin_forward(T);

            double te0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - te0;

            // Pre-run Layer 0 Part A (supports BOTH linear_attention AND full_attention on layer 0!)
            {
                int ai0 = attn_idx[0];
                id<MTLCommandBuffer> cb0 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                encode_layer_partA_pf(enc0, layers[0], gdn_idx[0],
                                      ai0 >= 0 ? k_caches[ai0] : nil, ai0 >= 0 ? v_caches[ai0] : nil,
                                      (ai0 >= 0 && kv_q8) ? k_scales[ai0] : nil, (ai0 >= 0 && kv_q8) ? v_scales[ai0] : nil,
                                      b_hyper, pos, T);
                [enc0 endEncoding];
                [cb0 commit];
                if (cfg.has_ple) {
                    double tp0 = now_ms();
                    float* ple_out = static_cast<float*>([b_ple_emb contents]);
                    int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                    for (int b = 0; b < T; ++b) {
                        load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * size_t(cfg.hidden_size));
                        h0 = h1; h1 = int64_t(toks[b]);
                    }
                    t_ple = now_ms() - tp0;
                }
                [cb0 waitUntilCompleted];
                gpu_busy += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e3;
            }

            std::vector<uint8_t> busy_flag(std::max(1, total_cache_slots), 0);
            const uint32_t total_pairs = uint32_t(T * cfg.top_k);
            id<MTLBuffer> sh_y_buf = b_sh_y ? b_sh_y : b_branch;
            id<MTLBuffer> sh_g_buf = b_sh_gate ? b_sh_gate : b_argmax_probs;

            for (int l = 0; l < cfg.num_layers; ++l) {
                @autoreleasepool {
                    double sr0 = now_ms();
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    int tok_exp[kMaxPrefillPairs];
                    float tok_w[kMaxPrefillPairs];
                    for (int b = 0; b < T; ++b) {
                        router_top_k(rlog + b * cfg.num_experts, cfg.num_experts, cfg.top_k,
                                     cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first,
                                     tok_exp + b * cfg.top_k, tok_w + b * cfg.top_k);
                    }

                    int exp_to_raw[kMaxExperts];
                    std::memset(exp_to_raw, -1, sizeof(exp_to_raw));
                    int raw_exp[kMaxExperts];
                    int raw_cnt[kMaxExperts] = {};
                    int n_raw = 0;
                    for (int i = 0; i < T * cfg.top_k; ++i) {
                        int e = tok_exp[i];
                        int r = exp_to_raw[e];
                        if (r < 0) { r = n_raw++; exp_to_raw[e] = r; raw_exp[r] = e; }
                        raw_cnt[r]++;
                    }

                    int hit_raw[kMaxExperts], miss_raw[kMaxExperts];
                    int n_hits = 0, n_misses = 0;
                    for (int r = 0; r < n_raw; ++r) {
                        int key = l * cfg.num_experts + raw_exp[r];
                        if (key_freq[key] < 65000) key_freq[key] += 1;
                        session_freq[key] += 1;
                        key_last_tok[key] = total_steps_seen;
                        if (key_to_slot[key] >= 0) hit_raw[n_hits++] = r;
                        else miss_raw[n_misses++] = r;
                    }

                    int raw_to_u[kMaxExperts];
                    int uniq_exp[kMaxExperts];
                    int uniq_cnt[kMaxExperts];
                    int u_idx = 0;
                    for (int i = 0; i < n_hits; ++i) {
                        int r = hit_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++;
                    }
                    for (int i = 0; i < n_misses; ++i) {
                        int r = miss_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++;
                    }
                    const int num_unique = u_idx;

                    MoePrefillMeta* meta = static_cast<MoePrefillMeta*>([b_pf_meta contents]);
                    meta->T = uint32_t(T);
                    meta->num_unique = uint32_t(num_unique);
                    meta->expert_stride = kSlotAlign;
                    meta->hidden_dim = uint32_t(cfg.hidden_size);
                    meta->moe_inter = uint32_t(cfg.moe_inter);
                    meta->top_k = uint32_t(cfg.top_k);
                    meta->group_size = uint32_t(cfg.expert_group_size);
                    meta->flags = moe_flags();
                    meta->gw_off = uint32_t(ef[0].offset); meta->gs_off = uint32_t(ef[1].offset); meta->gb_off = uint32_t(ef[2].offset);
                    meta->uw_off = uint32_t(ef[3].offset); meta->us_off = uint32_t(ef[4].offset); meta->ub_off = uint32_t(ef[5].offset);
                    meta->dw_off = uint32_t(ef[6].offset); meta->ds_off = uint32_t(ef[7].offset); meta->db_off = uint32_t(ef[8].offset);
                    meta->c_gw_off = uint32_t(cf[0].offset); meta->c_gs_off = uint32_t(cf[1].offset); meta->c_gb_off = uint32_t(cf[2].offset);
                    meta->c_uw_off = uint32_t(cf[3].offset); meta->c_us_off = uint32_t(cf[4].offset); meta->c_ub_off = uint32_t(cf[5].offset);
                    meta->c_dw_off = uint32_t(cf[6].offset); meta->c_ds_off = uint32_t(cf[7].offset); meta->c_db_off = uint32_t(cf[8].offset);

                    uint32_t off_cur = 0;
                    uint32_t fill_cur[kMaxExperts];
                    for (int u = 0; u < num_unique; ++u) {
                        meta->pair_off[u] = off_cur;
                        meta->pair_cnt[u] = uint32_t(uniq_cnt[u]);
                        fill_cur[u] = off_cur;
                        off_cur += uint32_t(uniq_cnt[u]);
                        uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                        meta->uniq_fmt[u] = expert_fmt(fs);
                    }
                    for (int b = 0; b < T; ++b) {
                        for (int k = 0; k < cfg.top_k; ++k) {
                            int i = b * cfg.top_k + k;
                            int u = raw_to_u[exp_to_raw[tok_exp[i]]];
                            uint32_t p = fill_cur[u]++;
                            meta->pair_tok[p] = uint32_t(b);
                            meta->pair_uniq[p] = uint32_t(u);
                            meta->pair_w[p] = tok_w[i];
                            meta->tok_pair_idx[i] = p;
                        }
                    }

                    if (total_cache_slots > 0) std::fill(busy_flag.begin(), busy_flag.end(), 0);
                    for (int u = 0; u < n_hits; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = key_to_slot[key];
                        slot_stamp[s] = ++access_clock;
                        meta->uniq_slots[u] = slot_off_4k[s];
                        busy_flag[s] = 1;
                    }

                    const bool pf_force_lfu = (num_unique * cfg.num_layers > active_slots);
                    int miss_assigned[kMaxExperts];
                    int stage_needed = 0;
                    for (int u = n_hits; u < num_unique; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = (total_cache_slots > 0) ? admit_to_cache_fast(key, busy_flag.data(), pf_force_lfu) : -1;
                        if (s >= 0) {
                            busy_flag[s] = 1;
                            miss_assigned[u] = s;
                        } else {
                            miss_assigned[u] = -1;
                            stage_needed++;
                        }
                    }
                    sw_route += now_ms() - sr0;
                    total_hits += n_hits;
                    total_lookups += num_unique;
                    total_uniq += num_unique;

                    const bool fuse_next = (l + 1 < cfg.num_layers);
                    const bool fuse_lm = (l == cfg.num_layers - 1) && compute_logits;

                    if (stage_needed <= kStagingSlots) {
                        int st_cur = 0;
                        uint64_t wait_ev = 0;
                        id<MTLIOCommandBuffer> iocb = nil;
                        double tio0 = now_ms();
                        if (n_misses > 0) {
                            iocb = [io_queue commandBuffer];
                            for (int u = n_hits; u < num_unique; ++u) {
                                int dst_s = (miss_assigned[u] >= 0) ? miss_assigned[u] : (total_cache_slots + st_cur++);
                                meta->uniq_slots[u] = slot_off_4k[dst_s];
                                uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                                load_expert_io(iocb, uint32_t(dst_s), fs);
                            }
                            wait_ev = ++io_event_val;
                            [iocb signalEvent:io_event value:wait_ev];
                            [iocb commit];
                        }

                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc1 = [cb computeCommandEncoder];
                        encode_shared_expert(enc1, layers[l], T);
                        if (has_expert_index) {
                            [enc1 setComputePipelineState:p_had128];
                            [enc1 setBuffer:b_mixed offset:0 atIndex:0];
                            [enc1 setBuffer:b_mixed_had offset:0 atIndex:1];
                            [enc1 dispatchThreadgroups:MTLSizeMake(uint32_t(T * (cfg.hidden_size / 128)), 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        if (n_hits > 0) encode_pf_moe_wave(enc1, 0, uint32_t(n_hits), total_pairs);
                        [enc1 endEncoding];

                        if (wait_ev > 0) [cb encodeWaitForEvent:io_event value:wait_ev];

                        id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                        if (n_misses > 0) encode_pf_moe_wave(enc2, uint32_t(n_hits), uint32_t(num_unique), total_pairs);
                        [enc2 setComputePipelineState:p_moe_reduce_pf];
                        [enc2 setBuffer:b_pf_y offset:0 atIndex:0];
                        [enc2 setBuffer:sh_y_buf offset:0 atIndex:1];
                        [enc2 setBuffer:sh_g_buf offset:0 atIndex:2];
                        [enc2 setBuffer:b_branch offset:0 atIndex:3];
                        [enc2 setBuffer:b_pf_meta offset:0 atIndex:4];
                        [enc2 dispatchThreads:MTLSizeMake(uint32_t(cfg.hidden_size), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        encode_hc_write(enc2, b_hyper, b_branch, b_inj, T);
                        if (fuse_next) {
                            int nl = l + 1;
                            int ai = attn_idx[nl];
                            encode_layer_partA_pf(enc2, layers[nl], gdn_idx[nl],
                                                  ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                                  (ai >= 0 && kv_q8) ? k_scales[ai] : nil, (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                                  b_hyper, pos, T);
                        } else if (fuse_lm) {
                            uint64_t last_off = uint64_t(T - 1) * uint64_t(cfg.hc_width) * sizeof(float);
                            encode_final_norm_off(enc2, b_hyper, last_off, b_mixed, 0, 1);
                            encode_qmv(enc2, lm_head, b_mixed, b_logits, 1);
                            uint32_t vocab = uint32_t(cfg.vocab_size);
                            [enc2 setComputePipelineState:p_argmax_conf];
                            [enc2 setBuffer:b_logits offset:0 atIndex:0];
                            [enc2 setBuffer:b_argmax_ids offset:0 atIndex:1];
                            [enc2 setBuffer:b_argmax_probs offset:0 atIndex:2];
                            [enc2 setBytes:&vocab length:4 atIndex:3];
                            [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [enc2 endEncoding];
                        [cb commit];
                        if (iocb != nil) {
                            [iocb waitUntilCompleted];
                            t_io += now_ms() - tio0;
                            for (int u = n_hits; u < num_unique; ++u) {
                                if (miss_assigned[u] >= 0) {
                                    int mk = l * cfg.num_experts + uniq_exp[u];
                                    if (key_to_slot[mk] == int16_t(miss_assigned[u])) set_gpu_k2s(mk, int16_t(miss_assigned[u]));
                                }
                            }
                        }
                        [cb waitUntilCompleted];
                        gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    } else {
                        {
                            id<MTLCommandBuffer> cb_h = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb_h computeCommandEncoder];
                            encode_shared_expert(enc, layers[l], T);
                            if (has_expert_index) {
                                [enc setComputePipelineState:p_had128];
                                [enc setBuffer:b_mixed offset:0 atIndex:0];
                                [enc setBuffer:b_mixed_had offset:0 atIndex:1];
                                [enc dispatchThreadgroups:MTLSizeMake(uint32_t(T * (cfg.hidden_size / 128)), 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            if (n_hits > 0) encode_pf_moe_wave(enc, 0, uint32_t(n_hits), total_pairs);
                            [enc endEncoding];
                            [cb_h commit];
                            [cb_h waitUntilCompleted];
                            gpu_busy += (cb_h.GPUEndTime - cb_h.GPUStartTime) * 1e3;
                        }
                        int u_cur = n_hits;
                        while (u_cur < num_unique) {
                            int st_cur = 0;
                            int u_end = u_cur;
                            double tio0 = now_ms();
                            id<MTLIOCommandBuffer> iocb = [io_queue commandBuffer];
                            while (u_end < num_unique) {
                                int dst_s = miss_assigned[u_end];
                                if (dst_s < 0) {
                                    if (st_cur >= kStagingSlots) break;
                                    dst_s = total_cache_slots + st_cur++;
                                }
                                meta->uniq_slots[u_end] = slot_off_4k[dst_s];
                                uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u_end])) % experts_total_slots;
                                load_expert_io(iocb, uint32_t(dst_s), fs);
                                u_end++;
                            }
                            uint64_t wait_ev = ++io_event_val;
                            [iocb signalEvent:io_event value:wait_ev];
                            [iocb commit];

                            id<MTLCommandBuffer> cb_w = [queue commandBuffer];
                            [cb_w encodeWaitForEvent:io_event value:wait_ev];
                            id<MTLComputeCommandEncoder> enc = [cb_w computeCommandEncoder];
                            encode_pf_moe_wave(enc, uint32_t(u_cur), uint32_t(u_end), total_pairs);
                            [enc endEncoding];
                            [cb_w commit];
                            [iocb waitUntilCompleted];
                            t_io += now_ms() - tio0;
                            for (int uu = u_cur; uu < u_end; ++uu) {
                                if (miss_assigned[uu] >= 0) {
                                    int mk = l * cfg.num_experts + uniq_exp[uu];
                                    if (key_to_slot[mk] == int16_t(miss_assigned[uu])) set_gpu_k2s(mk, int16_t(miss_assigned[uu]));
                                }
                            }
                            [cb_w waitUntilCompleted];
                            gpu_busy += (cb_w.GPUEndTime - cb_w.GPUStartTime) * 1e3;
                            u_cur = u_end;
                        }
                        {
                            id<MTLCommandBuffer> cb_f = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb_f computeCommandEncoder];
                            [enc setComputePipelineState:p_moe_reduce_pf];
                            [enc setBuffer:b_pf_y offset:0 atIndex:0];
                            [enc setBuffer:sh_y_buf offset:0 atIndex:1];
                            [enc setBuffer:sh_g_buf offset:0 atIndex:2];
                            [enc setBuffer:b_branch offset:0 atIndex:3];
                            [enc setBuffer:b_pf_meta offset:0 atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(uint32_t(cfg.hidden_size), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            encode_hc_write(enc, b_hyper, b_branch, b_inj, T);
                            if (fuse_next) {
                                int nl = l + 1;
                                int ai = attn_idx[nl];
                                encode_layer_partA_pf(enc, layers[nl], gdn_idx[nl],
                                                      ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                                      (ai >= 0 && kv_q8) ? k_scales[ai] : nil, (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                                      b_hyper, pos, T);
                            } else if (fuse_lm) {
                                uint64_t last_off = uint64_t(T - 1) * uint64_t(cfg.hc_width) * sizeof(float);
                                encode_final_norm_off(enc, b_hyper, last_off, b_mixed, 0, 1);
                                encode_qmv(enc, lm_head, b_mixed, b_logits, 1);
                                uint32_t vocab = uint32_t(cfg.vocab_size);
                                [enc setComputePipelineState:p_argmax_conf];
                                [enc setBuffer:b_logits offset:0 atIndex:0];
                                [enc setBuffer:b_argmax_ids offset:0 atIndex:1];
                                [enc setBuffer:b_argmax_probs offset:0 atIndex:2];
                                [enc setBytes:&vocab length:4 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [enc endEncoding];
                            [cb_f commit];
                            [cb_f waitUntilCompleted];
                            gpu_busy += (cb_f.GPUEndTime - cb_f.GPUStartTime) * 1e3;
                        }
                    }
                }
            }

            if (compute_logits && out_last_argmax) {
                *out_last_argmax = static_cast<const int32_t*>([b_argmax_ids contents])[0];
            }
            // Return upper prefill staging slots [64..127] to macOS immediately so decode RAM stays lean
            if (pool_mem && kStagingSlots > 64) {
                madvise(pool_mem + slot_byte_off[total_cache_slots + 64],
                        size_t(kStagingSlots - 64) * hot_slot_bytes, MADV_FREE_REUSABLE);
            }
            pos += T;
            for (int b = 0; b < T; ++b) {
                ple_hist[0] = ple_hist[1];
                ple_hist[1] = int64_t(toks[b]);
                tok_history.push_back(toks[b]);
            }
            if (timing) {
                double wall = now_ms() - t_start;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->expert_io_ms += t_io;
                timing->gpu_busy_ms += gpu_busy;
                timing->route_ms += sw_route;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += total_hits;
                timing->cache_total += total_lookups;
                timing->unique_experts += total_uniq;
            }
        }
    }

    // Sprint 3B-3: Speculative Wide Verification for T in 5..8!
    // Uses non-destructive ping-pong `encode_layer_partA` (cur_bank -> alt_bank + replay traces for exact rollback!)
    // paired with 32x32 simdgroup_float8x8 MMA (`qmm_*_pf`) and Expert-Grouped Hit/Miss Wave-Split MoE!
    void forward_40_spec_wide(const int32_t* toks, int T, bool compute_logits, StepTiming* timing, int32_t* out_argmax) {
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, t_io = 0, gpu_busy = 0, sw_route = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0;
            begin_forward(T);

            double te0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - te0;

            if (cfg.has_ple) {
                double tp0 = now_ms();
                float* ple_out = static_cast<float*>([b_ple_emb contents]);
                int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                for (int b = 0; b < T; ++b) {
                    load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * size_t(cfg.hidden_size));
                    h0 = h1; h1 = int64_t(toks[b]);
                }
                t_ple = now_ms() - tp0;
            }

            {
                int ai0 = attn_idx[0];
                id<MTLCommandBuffer> cb0 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                encode_layer_partA(enc0, layers[0], gdn_idx[0],
                                   ai0 >= 0 ? k_caches[ai0] : nil, ai0 >= 0 ? v_caches[ai0] : nil,
                                   (ai0 >= 0 && kv_q8) ? k_scales[ai0] : nil, (ai0 >= 0 && kv_q8) ? v_scales[ai0] : nil,
                                   b_hyper, pos, T, nullptr);
                [enc0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];
                gpu_busy += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e3;
            }

            std::vector<uint8_t> busy_flag(size_t(std::max(1, total_cache_slots)), 0);
            const uint32_t total_pairs = uint32_t(T * cfg.top_k);
            id<MTLBuffer> sh_y_buf = b_sh_y ? b_sh_y : b_branch;
            id<MTLBuffer> sh_g_buf = b_sh_gate ? b_sh_gate : b_argmax_probs;

            for (int l = 0; l < cfg.num_layers; ++l) {
                @autoreleasepool {
                    double sr0 = now_ms();
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    int tok_exp[kMaxSpecT * kMaxTopK];
                    float tok_w[kMaxSpecT * kMaxTopK];
                    for (int b = 0; b < T; ++b) {
                        router_top_k(rlog + b * cfg.num_experts, cfg.num_experts, cfg.top_k,
                                     cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first,
                                     tok_exp + b * cfg.top_k, tok_w + b * cfg.top_k);
                    }

                    int exp_to_raw[kMaxExperts];
                    std::memset(exp_to_raw, -1, sizeof(exp_to_raw));
                    int raw_exp[kMaxExperts];
                    int raw_cnt[kMaxExperts] = {};
                    int n_raw = 0;
                    for (int i = 0; i < T * cfg.top_k; ++i) {
                        int e = tok_exp[i];
                        int r = exp_to_raw[e];
                        if (r < 0) { r = n_raw++; exp_to_raw[e] = r; raw_exp[r] = e; }
                        raw_cnt[r]++;
                    }

                    int hit_raw[kMaxExperts], miss_raw[kMaxExperts];
                    int n_hits = 0, n_misses = 0;
                    for (int r = 0; r < n_raw; ++r) {
                        int key = l * cfg.num_experts + raw_exp[r];
                        if (key_freq[key] < 65000) key_freq[key] += 1;
                        session_freq[key] += 1;
                        key_last_tok[key] = total_steps_seen;
                        step_ws++;
                        if (dual_arena) {
                            uint64_t fs = uint64_t(key) % experts_total_slots;
                            if (expert_fmt(fs) == 0u) step_ws_hot++; else step_ws_cold++;
                        }
                        if (key_to_slot[key] >= 0) hit_raw[n_hits++] = r;
                        else miss_raw[n_misses++] = r;
                    }

                    int raw_to_u[kMaxExperts], uniq_exp[kMaxExperts], uniq_cnt[kMaxExperts];
                    int u_idx = 0;
                    for (int i = 0; i < n_hits; ++i) { int r = hit_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++; }
                    for (int i = 0; i < n_misses; ++i) { int r = miss_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++; }
                    const int num_unique = u_idx;

                    MoePrefillMeta* meta = static_cast<MoePrefillMeta*>([b_pf_meta contents]);
                    meta->T = uint32_t(T);
                    meta->num_unique = uint32_t(num_unique);
                    meta->expert_stride = kSlotAlign;
                    meta->hidden_dim = uint32_t(cfg.hidden_size);
                    meta->moe_inter = uint32_t(cfg.moe_inter);
                    meta->top_k = uint32_t(cfg.top_k);
                    meta->group_size = uint32_t(cfg.expert_group_size);
                    meta->flags = moe_flags();
                    meta->gw_off = uint32_t(ef[0].offset); meta->gs_off = uint32_t(ef[1].offset); meta->gb_off = uint32_t(ef[2].offset);
                    meta->uw_off = uint32_t(ef[3].offset); meta->us_off = uint32_t(ef[4].offset); meta->ub_off = uint32_t(ef[5].offset);
                    meta->dw_off = uint32_t(ef[6].offset); meta->ds_off = uint32_t(ef[7].offset); meta->db_off = uint32_t(ef[8].offset);
                    meta->c_gw_off = uint32_t(cf[0].offset); meta->c_gs_off = uint32_t(cf[1].offset); meta->c_gb_off = uint32_t(cf[2].offset);
                    meta->c_uw_off = uint32_t(cf[3].offset); meta->c_us_off = uint32_t(cf[4].offset); meta->c_ub_off = uint32_t(cf[5].offset);
                    meta->c_dw_off = uint32_t(cf[6].offset); meta->c_ds_off = uint32_t(cf[7].offset); meta->c_db_off = uint32_t(cf[8].offset);

                    uint32_t off_cur = 0;
                    uint32_t fill_cur[kMaxExperts];
                    for (int u = 0; u < num_unique; ++u) {
                        meta->pair_off[u] = off_cur;
                        meta->pair_cnt[u] = uint32_t(uniq_cnt[u]);
                        fill_cur[u] = off_cur;
                        off_cur += uint32_t(uniq_cnt[u]);
                        uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                        meta->uniq_fmt[u] = expert_fmt(fs);
                    }
                    for (int b = 0; b < T; ++b) {
                        for (int k = 0; k < cfg.top_k; ++k) {
                            int i = b * cfg.top_k + k;
                            int u = raw_to_u[exp_to_raw[tok_exp[i]]];
                            uint32_t p = fill_cur[u]++;
                            meta->pair_tok[p] = uint32_t(b);
                            meta->pair_uniq[p] = uint32_t(u);
                            meta->pair_w[p] = tok_w[i];
                            meta->tok_pair_idx[i] = p;
                        }
                    }

                    if (total_cache_slots > 0) std::fill(busy_flag.begin(), busy_flag.end(), 0);
                    for (int u = 0; u < n_hits; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = key_to_slot[key];
                        slot_stamp[s] = ++access_clock;
                        meta->uniq_slots[u] = slot_off_4k[s];
                        busy_flag[s] = 1;
                    }

                    const bool pf_force_lfu = (num_unique * cfg.num_layers > active_slots);
                    int miss_assigned[kMaxExperts];
                    int st_cur = 0;
                    for (int u = n_hits; u < num_unique; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = (total_cache_slots > 0) ? admit_to_cache_fast(key, busy_flag.data(), pf_force_lfu) : -1;
                        if (s >= 0) {
                            busy_flag[s] = 1;
                            miss_assigned[u] = s;
                            meta->uniq_slots[u] = slot_off_4k[s];
                        } else {
                            miss_assigned[u] = -1;
                            meta->uniq_slots[u] = slot_off_4k[total_cache_slots + (st_cur++ % kStagingSlots)];
                        }
                    }
                    sw_route += now_ms() - sr0;
                    total_hits += n_hits; total_lookups += num_unique; total_uniq += num_unique;

                    uint64_t wait_ev = 0;
                    id<MTLIOCommandBuffer> iocb = nil;
                    double tio0 = now_ms();
                    if (n_misses > 0) {
                        iocb = [io_queue commandBuffer];
                        int sc = 0;
                        for (int u = n_hits; u < num_unique; ++u) {
                            int dst_s = (miss_assigned[u] >= 0) ? miss_assigned[u] : (total_cache_slots + (sc++ % kStagingSlots));
                            uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                            load_expert_io(iocb, uint32_t(dst_s), fs);
                        }
                        wait_ev = ++io_event_val;
                        [iocb signalEvent:io_event value:wait_ev];
                        [iocb commit];
                    }

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = [cb computeCommandEncoder];
                    encode_shared_expert(enc1, layers[l], T);
                    if (has_expert_index) {
                        [enc1 setComputePipelineState:p_had128];
                        [enc1 setBuffer:b_mixed offset:0 atIndex:0];
                        [enc1 setBuffer:b_mixed_had offset:0 atIndex:1];
                        [enc1 dispatchThreadgroups:MTLSizeMake(uint32_t(T * (cfg.hidden_size / 128)), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (n_hits > 0) encode_pf_moe_wave(enc1, 0, uint32_t(n_hits), total_pairs);
                    [enc1 endEncoding];

                    if (wait_ev > 0) [cb encodeWaitForEvent:io_event value:wait_ev];

                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                    if (n_misses > 0) encode_pf_moe_wave(enc2, uint32_t(n_hits), uint32_t(num_unique), total_pairs);
                    [enc2 setComputePipelineState:p_moe_reduce_pf];
                    [enc2 setBuffer:b_pf_y offset:0 atIndex:0];
                    [enc2 setBuffer:sh_y_buf offset:0 atIndex:1];
                    [enc2 setBuffer:sh_g_buf offset:0 atIndex:2];
                    [enc2 setBuffer:b_branch offset:0 atIndex:3];
                    [enc2 setBuffer:b_pf_meta offset:0 atIndex:4];
                    [enc2 dispatchThreads:MTLSizeMake(uint32_t(cfg.hidden_size), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_hc_write(enc2, b_hyper, b_branch, b_inj, T);
                    if (l + 1 < cfg.num_layers) {
                        int nl = l + 1;
                        int ai = attn_idx[nl];
                        encode_layer_partA(enc2, layers[nl], gdn_idx[nl],
                                           ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                           (ai >= 0 && kv_q8) ? k_scales[ai] : nil, (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                           b_hyper, pos, T, nullptr);
                    } else if (compute_logits) {
                        encode_lm_argmax(enc2, T);
                    }
                    [enc2 endEncoding];
                    [cb commit];
                    if (iocb != nil) {
                        [iocb waitUntilCompleted];
                        t_io += now_ms() - tio0;
                        for (int u = n_hits; u < num_unique; ++u) {
                            if (miss_assigned[u] >= 0) {
                                int mk = l * cfg.num_experts + uniq_exp[u];
                                if (key_to_slot[mk] == int16_t(miss_assigned[u])) set_gpu_k2s(mk, int16_t(miss_assigned[u]));
                            }
                        }
                    }
                    [cb waitUntilCompleted];
                    gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }

            if (compute_logits && out_argmax) {
                const int32_t* ids_gpu = static_cast<const int32_t*>([b_argmax_ids contents]);
                for (int b = 0; b < T; ++b) out_argmax[b] = ids_gpu[b];
            }
            if (timing) {
                double wall = now_ms() - t_start;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->expert_io_ms += t_io;
                timing->gpu_busy_ms += gpu_busy;
                timing->route_ms += sw_route;
                timing->syncs += cfg.num_layers;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += total_hits;
                timing->cache_total += total_lookups;
                timing->unique_experts += total_uniq;
            }
        }
    }

    // ======================= D30: multi-slot serving =======================
    // A slot is one independent sequence: its own position, PLE history, PLE conv state, GDN conv + recurrent
    // states and KV cache (one bank, it never runs speculative rollback). Weights, expert cache, scratch and
    // command queue stay shared. Prefill binds a slot into the engine's single-sequence state (pointer swaps,
    // no copies) and reuses the wide prefill path unchanged; decode runs B slots in one batched forward.
    struct SeqSlot {
        bool live = false;
        int pos = 0;
        std::vector<int64_t> ple_hist;
        std::vector<int32_t> tok_history;
        id<MTLBuffer> ple_conv = nil;
        std::vector<id<MTLBuffer>> gdn_conv, gdn_state, kc, vc, ks, vs;
        uint64_t logit_hash = 1469598103934665603ull;  // diagnostic (UNDERTOW_ROWS_HASH): FNV-1a over every logits row
        // D31: the MTP head's own KV (models with MTP), so a slot can decode speculatively when it runs alone
        id<MTLBuffer> mtp_kc = nil, mtp_vc = nil, mtp_ks = nil, mtp_vs = nil;
        int mtp_pos = 0;
        bool spec_sync = false;   // MTP state follows every token so far (prefilled with drafts, never row-decoded)
        bool released = true;     // pages handed back with MADV_FREE_REUSABLE until the next prefill
        int prefix_hit = 0;       // prompt tokens restored from the prefix store by the last prefill
        int pf_base = -1;         // position where the prompt being prefilled in pieces started (-1: none)
        std::vector<id<MTLBuffer>> all() const {
            std::vector<id<MTLBuffer>> v{ple_conv, mtp_kc, mtp_vc, mtp_ks, mtp_vs};
            for (auto* g : {&gdn_conv, &gdn_state, &kc, &vc, &ks, &vs}) v.insert(v.end(), g->begin(), g->end());
            return v;
        }
    };
    std::vector<SeqSlot> seq_slots;
    size_t slot_state_bytes = 0;

    // D31 prefix store: immutable snapshots of a sequence state at canonical prefill chunk boundaries b
    // (multiples of the prefill chunk). Key = tokens [0, b] (the token after the boundary is part of the key,
    // because the MTP head's KV row b-1 was primed with it). A prefill that restores anchor b and continues
    // from b runs exactly the chunks a cold prefill runs, so the result is bitwise the same with or without it.
    struct Anchor { PrefixSnapshot s; bool has_mtp = false; uint64_t last_use = 0; size_t bytes = 0; };
    std::vector<std::unique_ptr<Anchor>> anchors;
    size_t anchor_bytes = 0, anchor_budget = size_t(1024) << 20;   // UNDERTOW_PREFIX_STORE_MIB (0 = off)
    uint64_t anchor_clock = 0;
    int anchor_hits = 0;
    long anchor_saved_tokens = 0;
    std::vector<std::vector<int32_t>> recent_prompts;               // last prompts, to see which prefixes repeat
    size_t pf_chunk_tokens() const {
        const int max_pf_for_tk = std::min(kMaxPrefillT, kMaxPrefillPairs / std::max(1, cfg.top_k));
        return size_t(std::max(kMaxT, std::min(max_pf_for_tk, prefill_chunk_t)));
    }
    const Anchor* find_anchor(const std::vector<int32_t>& ids, bool need_mtp) {
        Anchor* best = nullptr;
        for (auto& a : anchors) {
            const size_t k = a->s.tokens.size();   // b + 1
            if (k > ids.size() || (need_mtp && !a->has_mtp)) continue;
            if (best && a->s.tokens.size() <= best->s.tokens.size()) continue;
            if (std::equal(a->s.tokens.begin(), a->s.tokens.end(), ids.begin())) best = a.get();
        }
        if (best) best->last_use = ++anchor_clock;
        return best;
    }
    bool has_anchor(const std::vector<int32_t>& ids, size_t b, bool with_mtp) const {
        for (auto& a : anchors)
            if (a->s.pos == int(b) && (a->has_mtp || !with_mtp) && a->s.tokens.size() == b + 1 &&
                std::equal(a->s.tokens.begin(), a->s.tokens.end(), ids.begin())) return true;
        return false;
    }
    void add_anchor(const std::vector<int32_t>& ids, size_t b, bool with_mtp) {
        if (anchor_budget == 0 || b + 1 > ids.size() || has_anchor(ids, b, with_mtp)) return;
        auto a = std::make_unique<Anchor>();
        a->s.tokens.assign(ids.begin(), ids.begin() + long(b + 1));
        capture_bound(a->s, with_mtp);
        a->has_mtp = with_mtp && mtp.enabled && mtp_k_cache;
        a->bytes = snapshot_bytes(a->s);
        a->last_use = ++anchor_clock;
        if (a->bytes > anchor_budget) return;
        while (!anchors.empty() && anchor_bytes + a->bytes > anchor_budget) {   // least recently used goes first
            auto it = std::min_element(anchors.begin(), anchors.end(),
                                       [](const auto& x, const auto& y) { return x->last_use < y->last_use; });
            anchor_bytes -= (*it)->bytes;
            anchors.erase(it);
            malloc_zone_pressure_relief(nullptr, 0);
        }
        anchor_bytes += a->bytes;
        anchors.push_back(std::move(a));
    }
    // Boundaries worth an anchor for this prompt: the last boundary inside the prompt (repeats, follow-up turns,
    // forks) and the last boundary inside the longest prefix it shares with a recent prompt (a common system
    // prompt or document). At most two per prefill, so a long prompt never floods the store.
    void anchor_targets(const std::vector<int32_t>& ids, size_t from, size_t out[2], int& n) {
        n = 0;
        const size_t C = pf_chunk_tokens(), N = ids.size();
        size_t lcp = 0;
        for (auto& r : recent_prompts) {
            size_t k = 0, m = std::min(r.size(), N);
            while (k < m && r[k] == ids[k]) ++k;
            lcp = std::max(lcp, k);
        }
        auto bnd = [&](size_t len) -> size_t { return len >= 1 ? ((len - 1) / C) * C : 0; };   // b with b+1 <= len
        size_t b1 = bnd(lcp), b2 = bnd(N);
        if (b1 > from && b1 >= C) out[n++] = b1;
        if (b2 > from && b2 >= C && b2 != b1) out[n++] = b2;
    }
    void remember_prompt(const std::vector<int32_t>& ids) {
        if (anchor_budget == 0) return;
        for (auto& r : recent_prompts) if (r == ids) return;
        recent_prompts.push_back(ids);
        if (recent_prompts.size() > 32) recent_prompts.erase(recent_prompts.begin());
    }
    void release_pages(SeqSlot& s, bool give_back) {
        for (id<MTLBuffer> b : s.all()) {
            if (!b) continue;
            size_t len = [b length] & ~size_t(getpagesize() - 1);
            if (len) madvise([b contents], len, give_back ? MADV_FREE_REUSABLE : MADV_FREE_REUSE);
        }
        s.released = give_back;
    }
    // Non-speculative prefill of `ids` into slot s, at most `budget` tokens (whole chunks) per call; true when
    // the prompt is complete (first = greedy next token). A prompt that starts an empty slot first restores the
    // longest prefix-store anchor; chunk boundaries stay canonical, so pieces or not, the result is the same.
    bool prefill_rows(SeqSlot& s, const std::vector<int32_t>& ids, size_t budget, int32_t& first, StepTiming* timing) {
        if (s.released) release_pages(s, false);
        const bool begin = (s.pf_base < 0);
        if (begin) s.pf_base = s.pos;
        const bool fresh = (s.pf_base == 0);
        bind_slot(s);
        if (begin) {
            s.prefix_hit = 0;
            if (fresh && anchor_budget > 0) {
                if (const Anchor* a = find_anchor(ids, false)) {
                    restore_bound(a->s);
                    s.prefix_hit = a->s.pos;
                    anchor_hits++;
                    anchor_saved_tokens += long(a->s.pos);
                }
            }
        }
        const size_t N = ids.size(), pf_chunk = pf_chunk_tokens();
        size_t i = size_t(pos - s.pf_base);
        size_t tg[2] = {0, 0};
        int ntg = 0;
        if (fresh && anchor_budget > 0) anchor_targets(ids, i, tg, ntg);
        size_t done = 0;
        bool stuck = false;
        while (i < N && done < budget) {
            int C = int(std::min(pf_chunk, N - i));
            const int avail = max_seq - pos - 1;
            if (avail <= 0) { stuck = true; break; }
            if (C > avail) C = avail;
            const bool last = (i + size_t(C) == N);
            if (C > kMaxT) {  // wide prefill mutates the bound state in place
                int32_t am = -1;
                forward_40_prefill(ids.data() + i, C, last, timing, &am);
                if (last) first = am;
            } else {          // short tail: T=1 steps (also in place, no second bank needed)
                for (int b = 0; b < C; ++b) {
                    int32_t am[4] = {-1, -1, -1, -1};
                    const int32_t t = ids[i + size_t(b)];
                    const bool lg = last && b + 1 == C;
                    forward_40(&t, 1, lg, nullptr, timing, am);
                    pos += 1;
                    ple_hist[0] = ple_hist[1];
                    ple_hist[1] = int64_t(t);
                    tok_history.push_back(t);
                    if (lg) first = am[0];
                }
            }
            i += size_t(C);
            done += size_t(C);
            for (int k = 0; k < ntg; ++k) if (tg[k] == i) add_anchor(ids, i, false);
        }
        bind_slot(s);
        if (i < N && !stuck) return false;
        s.pf_base = -1;
        s.live = true;
        s.spec_sync = false;
        if (fresh) remember_prompt(ids);
        return true;
    }

    void bind_slot(SeqSlot& s) {  // symmetric: calling it twice restores the engine's own state
        std::swap(ple_conv_state[cur_bank], s.ple_conv);
        std::swap(gdn_conv_states[cur_bank], s.gdn_conv);
        std::swap(gdn_states[cur_bank], s.gdn_state);
        std::swap(k_caches, s.kc);
        std::swap(v_caches, s.vc);
        std::swap(k_scales, s.ks);
        std::swap(v_scales, s.vs);
        std::swap(pos, s.pos);
        std::swap(ple_hist, s.ple_hist);
        std::swap(tok_history, s.tok_history);
        std::swap(mtp_k_cache, s.mtp_kc);
        std::swap(mtp_v_cache, s.mtp_vc);
        std::swap(mtp_k_scale, s.mtp_ks);
        std::swap(mtp_v_scale, s.mtp_vs);
        std::swap(mtp_pos, s.mtp_pos);
    }

    // Only the recurrent states need zeros: KV rows (and MTP KV rows) are always written before they are read,
    // so a fresh slot touches KV pages only up to the length it actually uses.
    void reset_slot(SeqSlot& s) {
        if (s.released) release_pages(s, false);
        s.pos = 0;
        s.mtp_pos = 0;
        s.spec_sync = false;
        s.prefix_hit = 0;
        s.pf_base = -1;
        s.logit_hash = 1469598103934665603ull;
        s.ple_hist = {int64_t(eos_id), int64_t(eos_id)};
        s.tok_history.clear();
        auto z = [](id<MTLBuffer> b) { if (b) std::memset([b contents], 0, [b length]); };
        z(s.ple_conv);
        for (auto b : s.gdn_conv) z(b);
        for (auto b : s.gdn_state) z(b);
    }

    // Layer part A for B rows that belong to B different slots (one row each). Stateless work (norms, HC,
    // projections, router) runs once over all rows; each stateful kernel (PLE conv, GDN conv + recurrence, RoPE
    // at the row's own position, KV write, attention over the slot's own cache) is the exact T=1 kernel bound to
    // that row's slices and that slot's buffers.
    void encode_layer_partA_rows(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, int gdn_i, int attn_i,
                                 const int* sids, int B) {
        const int T = B;
        const uint64_t f4 = sizeof(float);
        if (lw.has_ple) {
            encode_qmv(enc, ple.key_proj, b_ple_emb, b_ple_k, T);
            encode_qmv(enc, ple.value_proj, b_ple_emb, b_ple_v, T);
            encode_norm_grouped(enc, b_ple_k, ple.norm_key, b_ple_k, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            encode_norm_grouped(enc, b_hyper, ple.norm_query, b_ple_q, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t hid = uint32_t(cfg.hidden_size);
            [enc setComputePipelineState:p_ple_gate];
            [enc setBuffer:b_ple_k offset:0 atIndex:0];
            [enc setBuffer:b_ple_q offset:0 atIndex:1];
            [enc setBuffer:b_ple_v offset:0 atIndex:2];
            [enc setBuffer:b_ple_gv offset:0 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.hc_streams), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_norm_grouped(enc, b_ple_gv, ple.norm_conv, b_ple_gn, uint32_t(T * cfg.hc_streams), uint32_t(cfg.hidden_size), 1u, uint32_t(cfg.hc_streams));
            uint32_t wid = uint32_t(cfg.hc_width);
            const uint64_t row = uint64_t(wid) * f4;
            [enc setComputePipelineState:p_ple_conv];
            [enc setBuffer:resident_buf offset:ple.conv_w.offset atIndex:4];
            [enc setBytes:&wid length:4 atIndex:5];
            for (int r = 0; r < B; ++r) {
                [enc setBuffer:b_hyper offset:row * r atIndex:0];
                [enc setBuffer:b_ple_gv offset:row * r atIndex:1];
                [enc setBuffer:b_ple_gn offset:row * r atIndex:2];
                [enc setBuffer:seq_slots[sids[r]].ple_conv offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        encode_pre_attn(enc, lw, b_hyper, b_mixed, b_inj, T);

        if (lw.is_linear) {
            encode_qmv(enc, lw.gdn.qkv, b_mixed, b_qkv, T);
            encode_qmv(enc, lw.gdn.z,   b_mixed, b_z, T);
            encode_qmv(enc, lw.gdn.b,   b_mixed, b_b, T);
            encode_qmv(enc, lw.gdn.a,   b_mixed, b_a, T);
            uint32_t C = uint32_t(cfg.gdn_c);
            const uint64_t rc = uint64_t(C) * f4, rh = uint64_t(cfg.gdn_hv) * f4, rv = uint64_t(cfg.gdn_v) * f4;
            for (int r = 0; r < B; ++r) {
                SeqSlot& s = seq_slots[sids[r]];
                [enc setComputePipelineState:p_gdn_conv];
                [enc setBuffer:b_qkv offset:rc * r atIndex:0];
                [enc setBuffer:s.gdn_conv[gdn_i] offset:0 atIndex:1];
                [enc setBuffer:resident_buf offset:lw.gdn.conv_w.offset atIndex:2];
                [enc setBuffer:b_conv_out offset:rc * r atIndex:3];
                [enc setBytes:&C length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gdn_step];
                [enc setBuffer:b_conv_out offset:rc * r atIndex:0];
                [enc setBuffer:b_a offset:rh * r atIndex:1];
                [enc setBuffer:b_b offset:rh * r atIndex:2];
                [enc setBuffer:resident_buf offset:lw.gdn.A_log.offset atIndex:3];
                [enc setBuffer:resident_buf offset:lw.gdn.dt_bias.offset atIndex:4];
                [enc setBuffer:s.gdn_state[gdn_i] offset:0 atIndex:5];
                [enc setBuffer:b_gdn_y offset:rv * r atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, uint32_t(cfg.gdn_vd), uint32_t(cfg.gdn_hv)) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            float eps = cfg.rms_eps;
            [enc setComputePipelineState:p_gdn_norm];
            [enc setBuffer:b_gdn_y offset:0 atIndex:0];
            [enc setBuffer:b_z offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.gdn.norm_w.offset atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.gdn_hv), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            encode_qmv(enc, lw.gdn.out, b_gdn_y, b_branch, T);
        } else {
            encode_qmv(enc, lw.attn.q, b_mixed, b_q_proj, T);
            encode_qmv(enc, lw.attn.k, b_mixed, b_k, T);
            encode_qmv(enc, lw.attn.v, b_mixed, b_v, T);
            const uint32_t hd = uint32_t(cfg.attn_head_dim), qh = uint32_t(cfg.attn_q_heads), kvh = uint32_t(cfg.attn_kv_heads);
            const uint64_t rq = uint64_t(qh) * hd * f4, rk = uint64_t(kvh) * hd * f4;
            const uint64_t rqp = rq * (cfg.attn_has_gate ? 2u : 1u);
            id<MTLBuffer> gate_buf = cfg.attn_has_gate ? b_gate : b_q;
            for (int r = 0; r < B; ++r) {
                SeqSlot& s = seq_slots[sids[r]];
                AttnPrepParams ap = make_attn_params(s.pos, lw.attn);
                [enc setComputePipelineState:p_attn_q];
                [enc setBuffer:b_q_proj offset:rqp * r atIndex:0];
                [enc setBuffer:resident_buf offset:(lw.attn.has_q_norm ? lw.attn.q_norm.offset : 0) atIndex:1];
                [enc setBuffer:b_q offset:rq * r atIndex:2];
                [enc setBuffer:gate_buf offset:rq * r atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(qh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                if (kv_q8) {
                    [enc setComputePipelineState:p_attn_kv_q8];
                    [enc setBuffer:b_k offset:rk * r atIndex:0];
                    [enc setBuffer:b_v offset:rk * r atIndex:1];
                    [enc setBuffer:resident_buf offset:(lw.attn.has_k_norm ? lw.attn.k_norm.offset : 0) atIndex:2];
                    [enc setBuffer:s.kc[attn_i] offset:0 atIndex:3];
                    [enc setBuffer:s.vc[attn_i] offset:0 atIndex:4];
                    [enc setBuffer:s.ks[attn_i] offset:0 atIndex:5];
                    [enc setBuffer:s.vs[attn_i] offset:0 atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(kvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                    [enc setComputePipelineState:p_attn_sdpa_split_q8];
                    [enc setBuffer:b_q offset:rq * r atIndex:0];
                    [enc setBuffer:gate_buf offset:rq * r atIndex:1];
                    [enc setBuffer:s.kc[attn_i] offset:0 atIndex:2];
                    [enc setBuffer:s.vc[attn_i] offset:0 atIndex:3];
                    [enc setBuffer:s.ks[attn_i] offset:0 atIndex:4];
                    [enc setBuffer:s.vs[attn_i] offset:0 atIndex:5];
                    [enc setBuffer:b_attn_out offset:rq * r atIndex:6];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(qh, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_attn_kv];
                    [enc setBuffer:b_k offset:rk * r atIndex:0];
                    [enc setBuffer:b_v offset:rk * r atIndex:1];
                    [enc setBuffer:resident_buf offset:(lw.attn.has_k_norm ? lw.attn.k_norm.offset : 0) atIndex:2];
                    [enc setBuffer:s.kc[attn_i] offset:0 atIndex:3];
                    [enc setBuffer:s.vc[attn_i] offset:0 atIndex:4];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(kvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                    [enc setComputePipelineState:(use_split_sdpa ? p_attn_sdpa_split : p_attn_sdpa)];
                    [enc setBuffer:b_q offset:rq * r atIndex:0];
                    [enc setBuffer:gate_buf offset:rq * r atIndex:1];
                    [enc setBuffer:s.kc[attn_i] offset:0 atIndex:2];
                    [enc setBuffer:s.vc[attn_i] offset:0 atIndex:3];
                    [enc setBuffer:b_attn_out offset:rq * r atIndex:4];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(qh, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(use_split_sdpa ? 256u : hd, 1, 1)];
                }
            }
            encode_qmv(enc, lw.attn.o, b_attn_out, b_branch, T);
        }

        encode_hc_write(enc, b_hyper, b_branch, b_inj, T);
        encode_pre_mlp(enc, lw, b_hyper, b_mixed, b_inj, T);
        encode_router(enc, lw, b_mixed, b_router, T);
    }

    void encode_gpu_rows_route(id<MTLComputeCommandEncoder> enc, int l, int B) {
        GpuRouteDesc d{};
        d.layer = uint32_t(l);
        d.T = uint32_t(B);
        d.num_experts = uint32_t(cfg.num_experts);
        d.top_k = uint32_t(cfg.top_k);
        d.router_flags = (cfg.router_norm_topk ? 1u : 0u) | (cfg.router_sigmoid ? 2u : 0u) | (cfg.router_top_k_first ? 4u : 0u);
        d.expert_stride = kSlotAlign;
        d.hidden_dim = uint32_t(cfg.hidden_size);
        d.moe_inter = uint32_t(cfg.moe_inter);
        d.group_size = uint32_t(cfg.expert_group_size);
        d.moe_flags = moe_flags();
        d.total_slots_mod = uint32_t(experts_total_slots);
        d.gw_off = uint32_t(ef[0].offset); d.gs_off = uint32_t(ef[1].offset); d.gb_off = uint32_t(ef[2].offset);
        d.uw_off = uint32_t(ef[3].offset); d.us_off = uint32_t(ef[4].offset); d.ub_off = uint32_t(ef[5].offset);
        d.dw_off = uint32_t(ef[6].offset); d.ds_off = uint32_t(ef[7].offset); d.db_off = uint32_t(ef[8].offset);
        d.c_gw_off = uint32_t(cf[0].offset); d.c_gs_off = uint32_t(cf[1].offset); d.c_gb_off = uint32_t(cf[2].offset);
        d.c_uw_off = uint32_t(cf[3].offset); d.c_us_off = uint32_t(cf[4].offset); d.c_ub_off = uint32_t(cf[5].offset);
        d.c_dw_off = uint32_t(cf[6].offset); d.c_ds_off = uint32_t(cf[7].offset); d.c_db_off = uint32_t(cf[8].offset);
        [enc setComputePipelineState:p_gpu_rows_route];
        [enc setBuffer:b_router offset:0 atIndex:0];
        [enc setBuffer:b_gpu_key_to_slot offset:0 atIndex:1];
        [enc setBuffer:b_gpu_slot_off_4k offset:0 atIndex:2];
        [enc setBuffer:b_gpu_exp_fmt offset:0 atIndex:3];
        [enc setBuffer:b_pf_meta offset:0 atIndex:4];
        [enc setBuffer:b_rows_ind offset:size_t(l) * 32 atIndex:5];
        [enc setBuffer:b_rows_route_exp offset:0 atIndex:6];
        [enc setBuffer:b_rows_route_w offset:0 atIndex:7];
        [enc setBytes:&d length:sizeof(d) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Expert-grouped MoE over the GPU-built meta: grids come from gpu_rows_route through b_rows_ind.
    void encode_rows_moe_indirect(id<MTLComputeCommandEncoder> enc, int l, int B) {
        const uint32_t u0 = 0, u1 = uint32_t(kMaxExperts), total_pairs = uint32_t(B * cfg.top_k);
        [enc setComputePipelineState:p_moe_gu_pf];
        [enc setBuffer:b_mixed offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_pf_h offset:0 atIndex:2];
        [enc setBuffer:b_pf_meta offset:0 atIndex:3];
        [enc setBuffer:(has_expert_index ? b_mixed_had : b_mixed) offset:0 atIndex:4];
        [enc setBytes:&u0 length:4 atIndex:5];
        [enc setBytes:&u1 length:4 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_rows_ind indirectBufferOffset:size_t(l) * 32
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (has_expert_index) {
            [enc setComputePipelineState:p_had128_h_pf];
            [enc setBuffer:b_pf_h offset:0 atIndex:0];
            [enc setBuffer:b_pf_meta offset:0 atIndex:1];
            [enc setBytes:&u0 length:4 atIndex:2];
            [enc setBytes:&u1 length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(cfg.moe_inter / 128), total_pairs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc setComputePipelineState:p_moe_down_pf];
        [enc setBuffer:b_pf_h offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_pf_y offset:0 atIndex:2];
        [enc setBuffer:b_pf_meta offset:0 atIndex:3];
        [enc setBytes:&u0 length:4 atIndex:4];
        [enc setBytes:&u1 length:4 atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:b_rows_ind indirectBufferOffset:size_t(l) * 32 + 12
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_moe_reduce_pf];
        [enc setBuffer:b_pf_y offset:0 atIndex:0];
        [enc setBuffer:(b_sh_y ? b_sh_y : b_branch) offset:0 atIndex:1];
        [enc setBuffer:(b_sh_gate ? b_sh_gate : b_argmax_probs) offset:0 atIndex:2];
        [enc setBuffer:b_branch offset:0 atIndex:3];
        [enc setBuffer:b_pf_meta offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(uint32_t(cfg.hidden_size), uint32_t(B), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Embedding + PLE rows are uncached preads (F_NOCACHE): issued for all rows in parallel, since one row
    // after another cost 14.5 ms per step at B=8 (17 reads per row).
    void load_rows_inputs(const int* sids, const int32_t* toks, int B, double& t_embed, double& t_ple) {
        double te0 = now_ms();
        float* hyper = static_cast<float*>([b_hyper contents]);
        float* ple_out = cfg.has_ple ? static_cast<float*>([b_ple_emb contents]) : nullptr;
        const size_t erb = size_t(embed_row_bytes);
        dispatch_apply(size_t(B), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t b) {
            std::vector<uint8_t> scratch(erb);
            float* h = hyper + b * size_t(cfg.hc_width);
            load_embed_vec(toks[b], h, scratch.data());
            for (int c = 1; c < cfg.hc_streams; ++c)
                std::memcpy(h + size_t(c) * size_t(cfg.hidden_size), h, size_t(cfg.hidden_size) * sizeof(float));
            if (ple_out) {
                const SeqSlot& s = seq_slots[sids[b]];
                load_ple_one(s.ple_hist[0], s.ple_hist[1], toks[b], ple_out + b * size_t(cfg.hidden_size));
            }
        });
        t_embed = now_ms() - te0;
        t_ple = 0;
    }

    void finish_rows(const int* sids, const int32_t* toks, int B, int32_t* out_argmax) {
        const int32_t* ids_gpu = static_cast<const int32_t*>([b_argmax_ids contents]);
        static const bool want_hash = getenv("UNDERTOW_ROWS_HASH") != nullptr;
        if (want_hash) {
            const uint8_t* lg = static_cast<const uint8_t*>([b_logits contents]);
            const size_t rb = size_t(cfg.vocab_size) * sizeof(float);
            for (int b = 0; b < B; ++b) {
                uint64_t h = seq_slots[sids[b]].logit_hash;
                for (size_t i = 0; i < rb; ++i) { h ^= lg[size_t(b) * rb + i]; h *= 1099511628211ull; }
                seq_slots[sids[b]].logit_hash = h;
            }
        }
        for (int b = 0; b < B; ++b) {
            if (out_argmax) out_argmax[b] = ids_gpu[b];
            SeqSlot& s = seq_slots[sids[b]];
            s.pos += 1;
            s.ple_hist[0] = s.ple_hist[1];
            s.ple_hist[1] = int64_t(toks[b]);
            s.tok_history.push_back(toks[b]);
        }
    }

    // All experts resident: the whole batched step (40 layers, routing included) is one command buffer.
    void forward_rows_allhit(const int* sids, const int32_t* toks, int B, StepTiming* timing, int32_t* out_argmax) {
        @autoreleasepool {
            double t_start = now_ms(), t_embed = 0, t_ple = 0;
            rows_mode = true;
            begin_forward(B);
            load_rows_inputs(sids, toks, B, t_embed, t_ple);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int l = 0; l < cfg.num_layers; ++l) {
                encode_layer_partA_rows(enc, layers[l], gdn_idx[l], attn_idx[l], sids, B);
                encode_gpu_rows_route(enc, l, B);
                encode_shared_expert(enc, layers[l], B);
                if (has_expert_index) {
                    [enc setComputePipelineState:p_had128];
                    [enc setBuffer:b_mixed offset:0 atIndex:0];
                    [enc setBuffer:b_mixed_had offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(uint32_t(B * (cfg.hidden_size / 128)), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                encode_rows_moe_indirect(enc, l, B);
                encode_hc_write(enc, b_hyper, b_branch, b_inj, B);
            }
            encode_lm_argmax(enc, B);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            rows_mode = false;
            const double gpu_busy = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            finish_rows(sids, toks, B, out_argmax);
            if (timing) {
                double wall = now_ms() - t_start;
                const int lookups = cfg.num_layers * cfg.top_k * B;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->gpu_busy_ms += gpu_busy;
                timing->syncs += 1;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += lookups;
                timing->cache_total += lookups;
            }
        }
    }

    // One decode token for each of B slots (B <= kMaxRows). Expert-grouped MoE: an expert routed by several
    // rows is read (RAM or NVMe) once for all of them; misses are issued in ascending file offset.
    static constexpr int kMaxRows = 16;
    void forward_rows(const int* sids, const int32_t* toks, int B, StepTiming* timing, int32_t* out_argmax) {
        if (rows_allhit && gpu_route_enabled && p_gpu_rows_route &&
            resident_backbone_count == cfg.num_layers * cfg.num_experts) {
            forward_rows_allhit(sids, toks, B, timing, out_argmax);
            return;
        }
        @autoreleasepool {
            const int T = B;
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, t_io = 0, gpu_busy = 0, sw_route = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0;
            rows_mode = true;
            begin_forward(T);
            load_rows_inputs(sids, toks, T, t_embed, t_ple);

            // Routing runs on the GPU in both batched paths (same kernel, bitwise the same experts and weights),
            // so a slot's tokens do not depend on whether its experts were resident or streamed.
            const bool gpu_rt = p_gpu_rows_route && b_gpu_key_to_slot && b_rows_ind;
            {
                id<MTLCommandBuffer> cb0 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                encode_layer_partA_rows(enc0, layers[0], gdn_idx[0], attn_idx[0], sids, T);
                if (gpu_rt) encode_gpu_rows_route(enc0, 0, T);
                [enc0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];
                gpu_busy += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e3;
            }

            std::vector<uint8_t> busy_flag(size_t(std::max(1, total_cache_slots)), 0);
            const uint32_t total_pairs = uint32_t(T * cfg.top_k);
            id<MTLBuffer> sh_y_buf = b_sh_y ? b_sh_y : b_branch;
            id<MTLBuffer> sh_g_buf = b_sh_gate ? b_sh_gate : b_argmax_probs;

            for (int l = 0; l < cfg.num_layers; ++l) {
                @autoreleasepool {
                    double sr0 = now_ms();
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    int tok_exp[kMaxRows * kMaxTopK];
                    float tok_w[kMaxRows * kMaxTopK];
                    if (gpu_rt) {
                        std::memcpy(tok_exp, [b_rows_route_exp contents], size_t(T * cfg.top_k) * sizeof(int));
                        std::memcpy(tok_w, [b_rows_route_w contents], size_t(T * cfg.top_k) * sizeof(float));
                    } else {
                        for (int b = 0; b < T; ++b) {
                            router_top_k(rlog + b * cfg.num_experts, cfg.num_experts, cfg.top_k,
                                         cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first,
                                         tok_exp + b * cfg.top_k, tok_w + b * cfg.top_k);
                        }
                    }
                    int exp_to_raw[kMaxExperts];
                    std::memset(exp_to_raw, -1, sizeof(exp_to_raw));
                    int raw_exp[kMaxExperts];
                    int raw_cnt[kMaxExperts] = {};
                    int n_raw = 0;
                    for (int i = 0; i < T * cfg.top_k; ++i) {
                        int e = tok_exp[i];
                        int r = exp_to_raw[e];
                        if (r < 0) { r = n_raw++; exp_to_raw[e] = r; raw_exp[r] = e; }
                        raw_cnt[r]++;
                    }
                    int hit_raw[kMaxExperts], miss_raw[kMaxExperts];
                    int n_hits = 0, n_misses = 0;
                    for (int r = 0; r < n_raw; ++r) {
                        int key = l * cfg.num_experts + raw_exp[r];
                        if (key_freq[key] < 65000) key_freq[key] += 1;
                        session_freq[key] += 1;
                        key_last_tok[key] = total_steps_seen;
                        step_ws++;
                        if (dual_arena) {
                            uint64_t fs = uint64_t(key) % experts_total_slots;
                            if (expert_fmt(fs) == 0u) step_ws_hot++; else step_ws_cold++;
                        }
                        if (key_to_slot[key] >= 0) hit_raw[n_hits++] = r;
                        else miss_raw[n_misses++] = r;
                    }
                    int raw_to_u[kMaxExperts], uniq_exp[kMaxExperts], uniq_cnt[kMaxExperts];
                    int u_idx = 0;
                    for (int i = 0; i < n_hits; ++i) { int r = hit_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++; }
                    for (int i = 0; i < n_misses; ++i) { int r = miss_raw[i]; raw_to_u[r] = u_idx; uniq_exp[u_idx] = raw_exp[r]; uniq_cnt[u_idx] = raw_cnt[r]; u_idx++; }
                    const int num_unique = u_idx;
                    if (route_trace) {  // UNDERTOW_ROUTE_TRACE: per layer, the distinct experts of this batched step
                        uint16_t hdr[2] = {uint16_t(l), uint16_t(num_unique)};
                        uint16_t ids[kMaxExperts]; uint8_t fm[kMaxExperts];
                        for (int u = 0; u < num_unique; ++u) {
                            ids[u] = uint16_t(uniq_exp[u]);
                            fm[u] = uint8_t(expert_fmt((uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots));
                        }
                        fwrite(hdr, 2, 2, route_trace); fwrite(ids, 2, size_t(num_unique), route_trace);
                        fwrite(fm, 1, size_t(num_unique), route_trace);
                    }

                    MoePrefillMeta* meta = static_cast<MoePrefillMeta*>([b_pf_meta contents]);
                    meta->T = uint32_t(T);
                    meta->num_unique = uint32_t(num_unique);
                    meta->expert_stride = kSlotAlign;
                    meta->hidden_dim = uint32_t(cfg.hidden_size);
                    meta->moe_inter = uint32_t(cfg.moe_inter);
                    meta->top_k = uint32_t(cfg.top_k);
                    meta->group_size = uint32_t(cfg.expert_group_size);
                    meta->flags = moe_flags();
                    meta->gw_off = uint32_t(ef[0].offset); meta->gs_off = uint32_t(ef[1].offset); meta->gb_off = uint32_t(ef[2].offset);
                    meta->uw_off = uint32_t(ef[3].offset); meta->us_off = uint32_t(ef[4].offset); meta->ub_off = uint32_t(ef[5].offset);
                    meta->dw_off = uint32_t(ef[6].offset); meta->ds_off = uint32_t(ef[7].offset); meta->db_off = uint32_t(ef[8].offset);
                    meta->c_gw_off = uint32_t(cf[0].offset); meta->c_gs_off = uint32_t(cf[1].offset); meta->c_gb_off = uint32_t(cf[2].offset);
                    meta->c_uw_off = uint32_t(cf[3].offset); meta->c_us_off = uint32_t(cf[4].offset); meta->c_ub_off = uint32_t(cf[5].offset);
                    meta->c_dw_off = uint32_t(cf[6].offset); meta->c_ds_off = uint32_t(cf[7].offset); meta->c_db_off = uint32_t(cf[8].offset);
                    uint32_t off_cur = 0;
                    uint32_t fill_cur[kMaxExperts];
                    for (int u = 0; u < num_unique; ++u) {
                        meta->pair_off[u] = off_cur;
                        meta->pair_cnt[u] = uint32_t(uniq_cnt[u]);
                        fill_cur[u] = off_cur;
                        off_cur += uint32_t(uniq_cnt[u]);
                        uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                        meta->uniq_fmt[u] = expert_fmt(fs);
                    }
                    for (int b = 0; b < T; ++b) {
                        for (int k = 0; k < cfg.top_k; ++k) {
                            int i = b * cfg.top_k + k;
                            int u = raw_to_u[exp_to_raw[tok_exp[i]]];
                            uint32_t p = fill_cur[u]++;
                            meta->pair_tok[p] = uint32_t(b);
                            meta->pair_uniq[p] = uint32_t(u);
                            meta->pair_w[p] = tok_w[i];
                            meta->tok_pair_idx[i] = p;
                        }
                    }
                    if (total_cache_slots > 0) std::fill(busy_flag.begin(), busy_flag.end(), 0);
                    for (int u = 0; u < n_hits; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = key_to_slot[key];
                        slot_stamp[s] = ++access_clock;
                        meta->uniq_slots[u] = slot_off_4k[s];
                        busy_flag[s] = 1;
                    }
                    const bool pf_force_lfu = (num_unique * cfg.num_layers > active_slots);
                    int miss_dst[kMaxExperts];
                    int miss_assigned[kMaxExperts];
                    int st_cur = 0;
                    for (int u = n_hits; u < num_unique; ++u) {
                        int key = l * cfg.num_experts + uniq_exp[u];
                        int s = (total_cache_slots > 0) ? admit_to_cache_fast(key, busy_flag.data(), pf_force_lfu) : -1;
                        if (s >= 0) {
                            busy_flag[s] = 1;
                            miss_assigned[u] = s;
                            miss_dst[u] = s;
                        } else {
                            miss_assigned[u] = -1;
                            miss_dst[u] = total_cache_slots + (st_cur++ % kStagingSlots);
                        }
                        meta->uniq_slots[u] = slot_off_4k[miss_dst[u]];
                    }
                    sw_route += now_ms() - sr0;
                    total_hits += n_hits; total_lookups += num_unique; total_uniq += num_unique;

                    uint64_t wait_ev = 0;
                    id<MTLIOCommandBuffer> iocb = nil;
                    double tio0 = now_ms();
                    if (n_misses > 0) {
                        int order[kMaxExperts];
                        uint64_t src[kMaxExperts];
                        int n_ord = 0;
                        for (int u = n_hits; u < num_unique; ++u) {
                            uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                            src[u] = (has_expert_index && fs < expert_index.size()) ? expert_index[fs].offset : fs * expert_bytes;
                            order[n_ord++] = u;
                        }
                        if (lba_sort) std::sort(order, order + n_ord, [&](int a, int b) { return src[a] < src[b]; });
                        iocb = [io_queue commandBuffer];
                        for (int i = 0; i < n_ord; ++i) {
                            int u = order[i];
                            uint64_t fs = (uint64_t(l) * expert_num + uint64_t(uniq_exp[u])) % experts_total_slots;
                            load_expert_io(iocb, uint32_t(miss_dst[u]), fs);
                        }
                        wait_ev = ++io_event_val;
                        [iocb signalEvent:io_event value:wait_ev];
                        [iocb commit];
                    }

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = [cb computeCommandEncoder];
                    encode_shared_expert(enc1, layers[l], T);
                    if (has_expert_index) {
                        [enc1 setComputePipelineState:p_had128];
                        [enc1 setBuffer:b_mixed offset:0 atIndex:0];
                        [enc1 setBuffer:b_mixed_had offset:0 atIndex:1];
                        [enc1 dispatchThreadgroups:MTLSizeMake(uint32_t(T * (cfg.hidden_size / 128)), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (n_hits > 0) encode_pf_moe_wave(enc1, 0, uint32_t(n_hits), total_pairs);
                    [enc1 endEncoding];
                    if (wait_ev > 0) [cb encodeWaitForEvent:io_event value:wait_ev];
                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                    if (n_misses > 0) encode_pf_moe_wave(enc2, uint32_t(n_hits), uint32_t(num_unique), total_pairs);
                    [enc2 setComputePipelineState:p_moe_reduce_pf];
                    [enc2 setBuffer:b_pf_y offset:0 atIndex:0];
                    [enc2 setBuffer:sh_y_buf offset:0 atIndex:1];
                    [enc2 setBuffer:sh_g_buf offset:0 atIndex:2];
                    [enc2 setBuffer:b_branch offset:0 atIndex:3];
                    [enc2 setBuffer:b_pf_meta offset:0 atIndex:4];
                    [enc2 dispatchThreads:MTLSizeMake(uint32_t(cfg.hidden_size), uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_hc_write(enc2, b_hyper, b_branch, b_inj, T);
                    if (l + 1 < cfg.num_layers) {
                        encode_layer_partA_rows(enc2, layers[l + 1], gdn_idx[l + 1], attn_idx[l + 1], sids, T);
                        if (gpu_rt) encode_gpu_rows_route(enc2, l + 1, T);
                    } else {
                        encode_lm_argmax(enc2, T);
                    }
                    [enc2 endEncoding];
                    [cb commit];
                    if (iocb != nil) {
                        [iocb waitUntilCompleted];
                        t_io += now_ms() - tio0;
                        for (int u = n_hits; u < num_unique; ++u) {
                            if (miss_assigned[u] >= 0) {
                                int mk = l * cfg.num_experts + uniq_exp[u];
                                if (key_to_slot[mk] == int16_t(miss_assigned[u])) set_gpu_k2s(mk, int16_t(miss_assigned[u]));
                            }
                        }
                    }
                    [cb waitUntilCompleted];
                    gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                }
            }
            rows_mode = false;
            finish_rows(sids, toks, T, out_argmax);
            if (timing) {
                double wall = now_ms() - t_start;
                timing->total_ms += wall;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->expert_io_ms += t_io;
                timing->gpu_busy_ms += gpu_busy;
                timing->route_ms += sw_route;
                timing->syncs += cfg.num_layers + 1;
                timing->gpu_ms += std::max(0.0, wall - t_embed - t_ple);
                timing->cache_hits += total_hits;
                timing->cache_total += total_lookups;
                timing->unique_experts += total_uniq;
            }
        }
    }

    // Core forward pass supporting T in {1..8}!
    // For T>=2: cur_bank is READ-ONLY (S_before_t0), alt_bank gets S_after_t_{T-1}, replay trace holds 0..T-2!
    void forward_40(const int32_t* toks, int T, bool compute_logits,
                    StepCheckpoints* ckpts, StepTiming* timing,
                    int32_t* out_argmax) {
        if (T > kMaxT && ckpts == nullptr) { forward_40_spec_wide(toks, T, compute_logits, timing, out_argmax); return; }
        if (pipelined && ckpts == nullptr && !tap_f && !moe_dump) { forward_40_pipe(toks, T, compute_logits, timing, out_argmax); return; }
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, t_io = 0, t_lm = 0;
            double sw_gpu_busy = 0, sw_route = 0; int sw_syncs = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0;
            int total_pref_hits = 0, total_pref_issued = 0;
            const bool use_prefetch = (cur_prefk() > 0 && T <= (pref_t4 ? 4 : 2) && ckpts == nullptr);
            PrefetchState pref;
            begin_forward(T);

            // 1. Embed lookup for T tokens
            double t0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - t0;
            if (ckpts) {
                float* hp = static_cast<float*>([b_hyper contents]);
                ckpts->embed.assign(hp, hp + 8);
            }

            // Pre-run layer 0 Part A (supports BOTH linear_attention AND full_attention on layer 0!)
            {
                int ai0 = attn_idx[0];
                const LayerWeights* pred0 =
                    (use_prefetch && 1 < cfg.num_layers && !layers[1].has_ple && !cfg.has_ple) ? &layers[1] : nullptr;
                id<MTLCommandBuffer> cb0 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                encode_layer_partA(enc0, layers[0], gdn_idx[0],
                                   ai0 >= 0 ? k_caches[ai0] : nil, ai0 >= 0 ? v_caches[ai0] : nil,
                                   (ai0 >= 0 && kv_q8) ? k_scales[ai0] : nil, (ai0 >= 0 && kv_q8) ? v_scales[ai0] : nil,
                                   b_hyper, pos, T, pred0);
                [enc0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];
                sw_gpu_busy += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e3; sw_syncs++;
            }

            bool logits_already_computed = false;
            bool gpu_argmax_computed = false;

            // 2. Decoder layers
            for (int l = 0; l < cfg.num_layers; ++l) {
                @autoreleasepool {
                    const auto& lw = layers[l];

                    double sw_r0 = now_ms();
                    int req_exp[kMaxUniqTN];
                    float req_w[kMaxUniqTN];
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    for (int b = 0; b < T; ++b) {
                        router_top_k(rlog + b * cfg.num_experts, cfg.num_experts, cfg.top_k,
                                     cfg.router_norm_topk, cfg.router_sigmoid, cfg.router_top_k_first,
                                     req_exp + b * cfg.top_k, req_w + b * cfg.top_k);
                    }
                    SwReplay* swr = (T == 1) ? SwReplay::get() : nullptr;
                    if (swr) swr->take(l, req_exp, req_w);

                    int pred_cand_exp[16] = {};
                    int pred_cand_n = 0;
                    const bool want_next_pref = use_prefetch && (l + 1 < cfg.num_layers) && !layers[l + 1].has_ple && (!cfg.has_ple || l >= 1);
                    if (want_next_pref) {
                        const float* prlog = static_cast<const float*>([b_pred_router contents]);
                        router_top_k_union(prlog, cfg.num_experts, T, cur_prefk(), prefetch_tau, cfg.router_sigmoid, pred_cand_exp, pred_cand_n);
                    }
                    if (want_next_pref && swr && swr->pref_prec >= 0.0f) pred_cand_n = swr->predict_next(cur_prefk(), cfg.num_experts, pred_cand_exp);

                    uint32_t slots[kMaxUniqTN] = {};
                    MoeExpertParamsTN mp_tn{};
                    int miss_exp[kMaxUniqTN] = {};
                    uint32_t miss_slots[kMaxUniqTN] = {};
                    int miss_count = 0, hit_count = 0, uniq_count = 0;
                    int pref_hits_l = 0;
                    bool need_wait_pref = false;
                    resolve_expert_slots_tn(l, req_exp, req_w, T, slots, (T >= 2 ? &mp_tn : nullptr),
                                            miss_exp, miss_slots, miss_count, hit_count, uniq_count,
                                            use_prefetch ? (l & 1) : -1,
                                            use_prefetch ? &pref : nullptr,
                                            &pref_hits_l, &need_wait_pref);
                    sw_route += now_ms() - sw_r0;
                    total_hits += hit_count;
                    total_lookups += uniq_count;
                    total_uniq += uniq_count;
                    total_pref_hits += pref_hits_l;

                    double tio0 = now_ms();
                    uint64_t wait_ev = 0;
                    id<MTLIOCommandBuffer> iocb = nil;
                    if (miss_count > 0) {
                        iocb = [io_queue commandBuffer];
                        for (int m = 0; m < miss_count; ++m) {
                            uint64_t file_slot = (uint64_t(l) * expert_num + uint64_t(miss_exp[m])) % experts_total_slots;
                            load_expert_io(iocb, miss_slots[m], file_slot);
                        }
                        wait_ev = ++io_event_val;
                        [iocb signalEvent:io_event value:wait_ev];
                        [iocb commit];
                    }

                    write_route(l, T, req_exp, slots, req_w, mp_tn, uniq_count, 0, false);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    if (lw.moe.has_shared) {
                        id<MTLComputeCommandEncoder> enc_sh = [cb computeCommandEncoder];
                        encode_shared_expert(enc_sh, lw, T);
                        [enc_sh endEncoding];
                    }

                    if (need_wait_pref && pref.event_val > 0) [cb encodeWaitForEvent:pref_event value:pref.event_val];
                    if (wait_ev > 0) [cb encodeWaitForEvent:io_event value:wait_ev];

                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc2, l, T, 0);

                    encode_hc_write(enc2, b_hyper, b_branch, b_inj, T);

                    bool fuse_next = (l + 1 < cfg.num_layers) && !layers[l + 1].has_ple && (ckpts == nullptr) && !tap_f && !moe_dump;
                    bool fuse_lm = (l == cfg.num_layers - 1) && compute_logits && (ckpts == nullptr) && !tap_f && !moe_dump;
                    if (fuse_next) {
                        int nl = l + 1;
                        int ai = attn_idx[nl];
                        const LayerWeights* pred_after_nl =
                            (use_prefetch && nl + 1 < cfg.num_layers && !layers[nl + 1].has_ple && (!cfg.has_ple || nl >= 1)) ? &layers[nl + 1] : nullptr;
                        encode_layer_partA(enc2, layers[nl], gdn_idx[nl],
                                           ai >= 0 ? k_caches[ai] : nil,
                                           ai >= 0 ? v_caches[ai] : nil,
                                           (ai >= 0 && kv_q8) ? k_scales[ai] : nil,
                                           (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                           b_hyper, pos, T, pred_after_nl);
                    } else if (fuse_lm) {
                        encode_lm_argmax(enc2, T);
                        logits_already_computed = true;
                        gpu_argmax_computed = true;
                    }
                    [enc2 endEncoding];
                    [cb commit];

                    PrefetchState next_pref;
                    if (want_next_pref && pred_cand_n > 0) {
                        int nl = l + 1;
                        int next_bank_base = total_cache_slots + (nl & 1) * 32;
                        int np = 0;
                        int n_stage = 0;
                        for (int i = 0; i < pred_cand_n && np < cur_prefk(); ++i) {
                            int e = pred_cand_exp[i];
                            int key = nl * cfg.num_experts + e;
                            if (key_to_slot[key] >= 0) continue;
                            uint32_t busy[kMaxUniqTN + 16];
                            int n_busy = 0;
                            for (int j = 0; j < T * cfg.top_k; ++j) busy[n_busy++] = slots[j];
                            if (pref.layer == l) for (int j = 0; j < pref.count; ++j) busy[n_busy++] = pref.slots[j];
                            int cs = admit_to_cache(key, busy, n_busy);
                            next_pref.exp_ids[np] = e;
                            next_pref.slots[np] = cs >= 0 ? uint32_t(cs) : uint32_t(next_bank_base + n_stage++);
                            np++;
                        }
                        if (np > 0) {
                            id<MTLIOCommandBuffer> iocb_p = [io_queue commandBuffer];
                            if (prefetch_mode == 0 && wait_ev > 0) [iocb_p waitForEvent:io_event value:wait_ev];
                            for (int j = 0; j < np; ++j) {
                                uint64_t file_slot = (uint64_t(nl) * expert_num + uint64_t(next_pref.exp_ids[j])) % experts_total_slots;
                                load_expert_io(iocb_p, next_pref.slots[j], file_slot);
                            }
                            next_pref.event_val = ++pref_event_val;
                            [iocb_p signalEvent:pref_event value:next_pref.event_val];
                            [iocb_p commit];
                            next_pref.layer = nl;
                            next_pref.count = np;
                            next_pref.stage_used = n_stage;
                            next_pref.bank_base = next_bank_base;
                            next_pref.iocb = iocb_p;
                            total_pref_issued += np;
                        }
                    }

                    if (cfg.has_ple && l == 0) {
                        double tp0 = now_ms();
                        float* ple_out = static_cast<float*>([b_ple_emb contents]);
                        int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                        for (int b = 0; b < T; ++b) {
                            load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * size_t(cfg.hidden_size));
                            h0 = h1;
                            h1 = int64_t(toks[b]);
                        }
                        t_ple = now_ms() - tp0;
                    }

                    if (need_wait_pref && pref.iocb != nil) {
                        [pref.iocb waitUntilCompleted];
                        pref.iocb = nil;
                    }
                    if (iocb != nil) {
                        [iocb waitUntilCompleted];
                        for (int m = 0; m < miss_count; ++m) {
                            if (miss_slots[m] < uint32_t(total_cache_slots)) {
                                int mk = l * cfg.num_experts + miss_exp[m];
                                if (key_to_slot[mk] == int16_t(miss_slots[m])) set_gpu_k2s(mk, int16_t(miss_slots[m]));
                            }
                        }
                    }
                    if (iocb != nil || need_wait_pref) {
                        t_io += now_ms() - tio0;
                    }
                    [cb waitUntilCompleted];
                    sw_gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; sw_syncs++;
                    if (pref.iocb != nil) {
                        [pref.iocb waitUntilCompleted];
                        pref.iocb = nil;
                    }
                    pref = next_pref;
                    if (tap_f && T == 1) tap_after_layer(l);
                    if (moe_dump && T == 1) {  // record: i32 layer, i32 top_k, top_k x i32 ids, top_k x f32 w, hidden x f32 x
                        int32_t hdr[2] = {int32_t(l), int32_t(cfg.top_k)};
                        int32_t ids[kMaxUniqTN];
                        for (int k = 0; k < cfg.top_k; ++k) ids[k] = req_exp[k];
                        fwrite(hdr, 4, 2, moe_dump);
                        fwrite(ids, 4, size_t(cfg.top_k), moe_dump);
                        fwrite(req_w, 4, size_t(cfg.top_k), moe_dump);
                        fwrite([b_mixed contents], 4, size_t(cfg.hidden_size), moe_dump);
                    }

                    if (ckpts && (l == 0 || l == 1 || l == 2 || l == 3 || l == cfg.num_layers - 1)) {
                        float* hp = static_cast<float*>([b_hyper contents]);
                        std::vector<float> v(hp, hp + 8);
                        if (l == 0) ckpts->layer0 = v;
                        else if (l == 1) ckpts->layer1 = v;
                        else if (l == 2) ckpts->layer2 = v;
                        else if (l == 3) ckpts->layer3 = v;
                        else if (l == cfg.num_layers - 1) ckpts->layer39 = v;
                    }

                    if (l + 1 < cfg.num_layers && !fuse_next) {
                        int nl = l + 1;
                        int ai = attn_idx[nl];
                        const LayerWeights* pred_after_nl =
                            (use_prefetch && nl + 1 < cfg.num_layers && !layers[nl + 1].has_ple && (!cfg.has_ple || nl >= 1)) ? &layers[nl + 1] : nullptr;
                        id<MTLCommandBuffer> cba = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enca = [cba computeCommandEncoder];
                        encode_layer_partA(enca, layers[nl], gdn_idx[nl],
                                           ai >= 0 ? k_caches[ai] : nil,
                                           ai >= 0 ? v_caches[ai] : nil,
                                           (ai >= 0 && kv_q8) ? k_scales[ai] : nil,
                                           (ai >= 0 && kv_q8) ? v_scales[ai] : nil,
                                           b_hyper, pos, T, pred_after_nl);
                        [enca endEncoding];
                        [cba commit];
                        [cba waitUntilCompleted];
                        sw_gpu_busy += (cba.GPUEndTime - cba.GPUStartTime) * 1e3; sw_syncs++;
                    }
                }
            }

            if (tap_f && T == 1 && !tap_layers.empty()) {
                int32_t hdr[2] = {toks[0], int32_t(pos)};
                fwrite(hdr, sizeof(int32_t), 2, tap_f);
                fwrite(tap_rec.data(), sizeof(float), tap_rec.size(), tap_f);
                fflush(tap_f);
            }
            if (compute_logits) {
                if (!logits_already_computed) {
                    double tlm0 = now_ms();
                    id<MTLCommandBuffer> cbf = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encf = [cbf computeCommandEncoder];
                    encode_final_norm_off(encf, b_hyper, 0, b_mixed, 0, T);
                    encode_qmv(encf, lm_head, b_mixed, b_logits, T);
                    [encf endEncoding];
                    [cbf commit];
                    [cbf waitUntilCompleted];
                    sw_gpu_busy += (cbf.GPUEndTime - cbf.GPUStartTime) * 1e3; sw_syncs++;
                    t_lm = now_ms() - tlm0;
                }
                if (ckpts) {
                    float* mp = static_cast<float*>([b_mixed contents]);
                    ckpts->mixed.assign(mp, mp + 8);
                }
                if (gpu_argmax_computed) {
                    const int32_t* ids_gpu = static_cast<const int32_t*>([b_argmax_ids contents]);
                    for (int b = 0; b < T; ++b) out_argmax[b] = ids_gpu[b];
                } else {
                    const float* lg = static_cast<const float*>([b_logits contents]);
                    for (int b = 0; b < T; ++b) {
                        out_argmax[b] = argmax_logits(lg + size_t(b) * size_t(cfg.vocab_size), cfg.vocab_size, (b == 0 && ckpts) ? &ckpts->top5 : nullptr);
                    }
                }
            }

            if (timing) {
                timing->total_ms += now_ms() - t_start;
                timing->embed_ms += t_embed;
                timing->ple_ms += t_ple;
                timing->expert_io_ms += t_io;
                timing->lm_head_ms += t_lm;
                timing->gpu_busy_ms += sw_gpu_busy;
                timing->route_ms += sw_route;
                timing->syncs += sw_syncs;
                timing->gpu_ms += std::max(0.0, (now_ms() - t_start) - t_embed - t_ple - t_io - t_lm);
                timing->cache_hits += total_hits;
                timing->cache_total += total_lookups;
                timing->unique_experts += total_uniq;
                timing->prefetch_hits += total_pref_hits;
                timing->prefetch_issued += total_pref_issued;
            }
        }
    }
};

Engine::Engine() : impl_(new Impl()) {}
Engine::~Engine() { delete impl_; }

bool Engine::load(const std::string& bundle_dir,
                  const std::string& metal_source_path,
                  int max_seq_len,
                  std::string& error_out,
                  int expert_cache_slots,
                  bool enable_mtp) {
    @autoreleasepool {
        try {
            impl_->max_seq = max_seq_len;
            impl_->cache_slots = std::max(0, expert_cache_slots);
            impl_->device = MTLCreateSystemDefaultDevice();
            if (!impl_->device) { error_out = "MTLCreateSystemDefaultDevice failed"; return false; }
            impl_->queue = [impl_->device newCommandQueue];
            impl_->io_event = [impl_->device newSharedEvent];
            impl_->io_event_val = 0;
            impl_->pref_event = [impl_->device newSharedEvent];
            impl_->router_event = [impl_->device newSharedEvent];
            impl_->hits_event = [impl_->device newSharedEvent];
            impl_->ready_event = [impl_->device newSharedEvent];
            impl_->pipelined = getenv("UNDERTOW_SYNC") == nullptr;
            impl_->lba_sort = getenv("UNDERTOW_NO_LBA_SORT") == nullptr;
            impl_->rows_allhit = getenv("UNDERTOW_ROWS_NO_ALLHIT") == nullptr;
            if (const char* ps = getenv("UNDERTOW_PREFIX_STORE_MIB")) impl_->anchor_budget = size_t(std::max(0, atoi(ps))) << 20;
            if (const char* rt = getenv("UNDERTOW_ROUTE_TRACE")) {
                impl_->route_trace = fopen(rt, "wb");
                if (impl_->route_trace) fprintf(stderr, "route_trace hot_bytes=%llu cold_bytes=%llu\n",
                    (unsigned long long)impl_->expert_bytes, (unsigned long long)impl_->cold_expert_bytes);
            }
            if (const char* tf = getenv("UNDERTOW_TAP_DUMP")) {
                if (const char* tl = getenv("UNDERTOW_TAP_LAYERS")) {
                    for (const char* q = tl; *q;) { char* e; long v = strtol(q, &e, 10); if (e == q) break; impl_->tap_layers.push_back(int(v)); q = (*e == ',') ? e + 1 : e; }
                }
                impl_->tap_f = fopen(tf, "wb");
                impl_->pipelined = false;
            }
            if (const char* md = getenv("UNDERTOW_MOE_DUMP")) {
                impl_->moe_dump = fopen(md, "wb");
                impl_->pipelined = false;
            }
            impl_->split_moe = getenv("UNDERTOW_SPLIT_MOE") != nullptr;
            impl_->pref_t4 = getenv("UNDERTOW_PREF_T2_ONLY") == nullptr;
            impl_->use_split_sdpa = getenv("UNDERTOW_OLD_SDPA") == nullptr;
            if (const char* kvq = getenv("UNDERTOW_KV_QUANT")) {
                impl_->kv_q8 = (strcmp(kvq, "q8") == 0 || strcmp(kvq, "1") == 0);
            }
            if (getenv("UNDERTOW_PREFIX_CACHE")) impl_->prefix_cache_enabled = true;
            if (const char* pft = getenv("UNDERTOW_PREFILL_T")) {
                impl_->prefill_chunk_t = std::max(kMaxT, std::min(kMaxPrefillT, atoi(pft)));
            }
            impl_->allow_draft_zero = getenv("UNDERTOW_NO_SPEC_GOV") == nullptr;
            static_assert(sizeof(MoeExpertParamsTN) <= Impl::kRouteStride, "route params slot too small");
            impl_->pref_event_val = 0;

            NSError* err = nil;
            NSString* src = [NSString stringWithContentsOfFile:@(metal_source_path.c_str())
                                                      encoding:NSUTF8StringEncoding error:&err];
            if (!src) { error_out = "Cannot read Metal source"; return false; }
            id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:nil error:&err];
            if (!lib) {
                error_out = std::string("Metal compile failed: ") + (err ? err.localizedDescription.UTF8String : "");
                return false;
            }
            auto make_pipe = [&](const char* fn) -> id<MTLComputePipelineState> {
                id<MTLFunction> f = [lib newFunctionWithName:@(fn)];
                if (!f) throw std::runtime_error(std::string("Missing Metal kernel: ") + fn);
                NSError* perr = nil;
                id<MTLComputePipelineState> p = [impl_->device newComputePipelineStateWithFunction:f error:&perr];
                if (!p) throw std::runtime_error(std::string("Pipeline error ") + fn + ": " + perr.localizedDescription.UTF8String);
                return p;
            };
            impl_->p_qmv_q8          = make_pipe("qmv_q8");
            impl_->p_qmv_q4          = make_pipe("qmv_q4");
            impl_->p_qmv_q6          = make_pipe("qmv_q6");
            impl_->p_mv_bf16         = make_pipe("mv_bf16");
            impl_->p_residual_add    = make_pipe("residual_add");
            impl_->p_add_bias_bf16   = make_pipe("add_bias_bf16");
            impl_->p_qmv_q8_t2_fast  = make_pipe("qmv_q8_t2_fast");
            impl_->p_qmv_q6_t2_fast  = make_pipe("qmv_q6_t2_fast");
            impl_->p_qmv_q4_t2_fast  = make_pipe("qmv_q4_t2_fast");
            impl_->p_qmv_q8_tn       = make_pipe("qmv_q8_tn");
            impl_->p_qmv_q6_tn       = make_pipe("qmv_q6_tn");
            impl_->p_qmv_q4_tn       = make_pipe("qmv_q4_tn");
            impl_->p_mv_bf16_tn      = make_pipe("mv_bf16_tn");
            impl_->p_moe_gu          = make_pipe("moe_experts_gate_up_swiglu");
            impl_->p_moe_down        = make_pipe("moe_experts_down_accum");
            impl_->p_moe_gu_t2_fast  = make_pipe("moe_experts_gate_up_swiglu_t2_fast");
            impl_->p_moe_down_t2_fast= make_pipe("moe_experts_down_accum_t2_fast");
            impl_->p_moe_gu_tn       = make_pipe("moe_experts_gate_up_swiglu_tn");
            impl_->p_moe_down_tn     = make_pipe("moe_experts_down_accum_tn");
            impl_->p_had128          = make_pipe("hadamard128_rotate");
            impl_->p_had128_h_t1     = make_pipe("hadamard128_rotate_h_t1");
            impl_->p_had128_h_tn     = make_pipe("hadamard128_rotate_h_tn");
            impl_->p_rms_grouped     = make_pipe("rms_norm_grouped");
            impl_->p_silu_scale      = make_pipe("silu_div_scale");
            impl_->p_hc_mix          = make_pipe("hc_mix_streams");
            impl_->p_df_tap          = make_pipe("df_tap_copy");
            impl_->p_df_norm         = make_pipe("df_rmsnorm");
            impl_->p_df_rope         = make_pipe("df_head_norm_rope");
            impl_->p_df_conv         = make_pipe("df_conv");
            impl_->p_df_swiglu       = make_pipe("df_swiglu");
            impl_->p_df_attn         = make_pipe("df_attn");
            impl_->p_df_topk         = make_pipe("df_topk");
            impl_->p_hc_write        = make_pipe("hc_write_branch");
            impl_->p_mtp_fuse        = make_pipe("mtp_fuse_add");
            impl_->p_ple_gate        = make_pipe("ple_gate_values");
            impl_->p_ple_conv        = make_pipe("ple_conv_add");
            impl_->p_ple_conv_tn     = make_pipe("ple_conv_add_tn");
            impl_->p_ple_conv_replay = make_pipe("ple_conv_replay");
            impl_->p_gdn_conv        = make_pipe("gdn_conv1d_step");
            impl_->p_gdn_conv_tn     = make_pipe("gdn_conv1d_step_tn");
            impl_->p_gdn_conv_replay = make_pipe("gdn_conv1d_replay");
            impl_->p_gdn_step        = make_pipe("gdn_recurrent_step");
            impl_->p_gdn_step_tn     = make_pipe("gdn_recurrent_step_tn");
            impl_->p_gdn_step_replay = make_pipe("gdn_recurrent_replay");
            impl_->p_gdn_norm        = make_pipe("gdn_norm_gate");
            impl_->p_attn_q          = make_pipe("attn_prep_q");
            impl_->p_attn_kv         = make_pipe("attn_prep_kv_store");
            impl_->p_attn_kv_q8      = make_pipe("attn_prep_kv_store_q8");
            impl_->p_attn_sdpa       = make_pipe("attn_sdpa_gate");
            impl_->p_attn_sdpa_split = make_pipe("attn_sdpa_gate_split");
            impl_->p_attn_sdpa_split_q8 = make_pipe("attn_sdpa_gate_split_q8");
            impl_->p_swiglu          = make_pipe("swiglu_mul");
            impl_->p_argmax_conf     = make_pipe("argmax_conf_tn");
            impl_->p_qmv_q4_idx      = make_pipe("qmv_q4_indexed");
            impl_->p_qmv_q6_idx      = make_pipe("qmv_q6_indexed");
            impl_->p_qmv_q8_idx      = make_pipe("qmv_q8_indexed");
            impl_->p_argmax_idx      = make_pipe("argmax_conf_indexed");
            impl_->p_qmm_q4_pf       = make_pipe("qmm_q4_pf");
            impl_->p_qmm_q6_pf       = make_pipe("qmm_q6_pf");
            impl_->p_qmm_q8_pf       = make_pipe("qmm_q8_pf");
            impl_->p_mm_bf16_pf      = make_pipe("mm_bf16_pf");
            impl_->p_ple_conv_pf     = make_pipe("ple_conv_add_pf");
            impl_->p_gdn_conv_pf     = make_pipe("gdn_conv1d_step_pf");
            impl_->p_gdn_step_pf     = make_pipe("gdn_recurrent_step_pf");
            impl_->p_gpu_rows_route  = make_pipe("gpu_rows_route");
            for (int v = 0; v < 4; ++v) {
                MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
                uint32_t rows = 1u << v;
                [fcv setConstantValue:&rows type:MTLDataTypeUInt atIndex:0];
                auto make_rows = [&](const char* fn) -> id<MTLComputePipelineState> {
                    NSError* ferr = nil;
                    id<MTLFunction> f = [lib newFunctionWithName:@(fn) constantValues:fcv error:&ferr];
                    if (!f) throw std::runtime_error(std::string("Missing Metal kernel: ") + fn);
                    NSError* perr = nil;
                    id<MTLComputePipelineState> pp = [impl_->device newComputePipelineStateWithFunction:f error:&perr];
                    if (!pp) throw std::runtime_error(std::string("Pipeline error ") + fn + ": " + perr.localizedDescription.UTF8String);
                    return pp;
                };
                impl_->p_qmv_q4_rows[v]  = make_rows("qmv_q4_rows");
                impl_->p_qmv_q6_rows[v]  = make_rows("qmv_q6_rows");
                impl_->p_qmv_q8_rows[v]  = make_rows("qmv_q8_rows");
                impl_->p_mv_bf16_rows[v] = make_rows("mv_bf16_rows");
            }
            impl_->p_moe_gu_pf       = make_pipe("moe_experts_gu_pf");
            impl_->p_had128_h_pf     = make_pipe("hadamard128_rotate_h_pf");
            impl_->p_moe_down_pf     = make_pipe("moe_experts_down_pf_grouped");
            impl_->p_moe_reduce_pf   = make_pipe("moe_pf_reduce_branch");
            impl_->p_gpu_router_resolve = make_pipe("gpu_router_resolve");
            impl_->gpu_route_enabled = !getenv("UNDERTOW_NO_GPU_ROUTE");

            // Parse manifest.json and build dynamic ModelConfig (zero hardcoded model sizes!)
            NSString* mpath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"manifest.json"];
            NSData* mdata = [NSData dataWithContentsOfFile:mpath options:0 error:&err];
            if (!mdata) { error_out = "Cannot read manifest.json"; return false; }
            NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
            if (![manifest isKindOfClass:[NSDictionary class]]) { error_out = "Invalid manifest.json"; return false; }

            NSDictionary* tcfg = manifest[@"text_config"];
            if (![tcfg isKindOfClass:[NSDictionary class]]) tcfg = manifest;
            NSDictionary* res_meta = manifest[@"resident"];
            NSDictionary* em = manifest[@"embed"];
            NSDictionary* pm = manifest[@"ple"];
            NSDictionary* xm = manifest[@"experts"];

            uint64_t total_res_bytes = [res_meta[@"total_bytes"] unsignedLongLongValue];
            uint64_t non_mtp_end = 0;
            bool has_mtp_tensors = false;
            NSDictionary* tensors = res_meta[@"tensors"];
            for (NSString* key in tensors) {
                NSDictionary* rec = tensors[key];
                TensorLoc loc;
                loc.offset = [rec[@"offset"] unsignedLongLongValue];
                loc.nbytes = [rec[@"nbytes"] unsignedLongLongValue];
                loc.bits = [rec[@"bits"] unsignedIntValue];
                loc.group_size = [rec[@"group_size"] unsignedIntValue];
                for (NSNumber* dim in rec[@"shape"]) loc.shape.push_back([dim intValue]);
                std::string kstr = key.UTF8String;
                impl_->locs[kstr] = loc;
                if (kstr.find("mtp.") == 0) {
                    has_mtp_tensors = true;
                } else {
                    non_mtp_end = std::max<uint64_t>(non_mtp_end, loc.offset + loc.nbytes);
                }
            }
            bool use_mtp = enable_mtp && has_mtp_tensors;

            // Populate ModelConfig dynamically from manifest + tensor introspection
            auto& cfg = impl_->cfg;
            cfg = ModelConfig{};
            if (impl_->locs.count("language_model.model.layers.0.mlp.gate.weight")) {
                cfg.model_prefix = "language_model.model";
                cfg.lm_head_key = "language_model.lm_head";
            } else {
                cfg.model_prefix = "model";
                cfg.lm_head_key = impl_->locs.count("lm_head.weight") ? "lm_head" : "language_model.lm_head";
            }
            cfg.use_hyper_connections = impl_->locs.count(cfg.model_prefix + ".layers.0.attn_hyper_connection.hc_norm.weight") > 0;
            cfg.num_layers = xm[@"num_layers"] ? [xm[@"num_layers"] intValue]
                           : (tcfg[@"num_hidden_layers"] ? [tcfg[@"num_hidden_layers"] intValue] : 40);
            cfg.hidden_size = tcfg[@"hidden_size"] ? [tcfg[@"hidden_size"] intValue] : 2048;
            cfg.hc_streams = cfg.use_hyper_connections ? (tcfg[@"hc_count"] ? [tcfg[@"hc_count"] intValue] : 4) : 1;
            cfg.hc_width = cfg.hc_streams * cfg.hidden_size;
            cfg.hc_lowrank = tcfg[@"hc_lowrank"] ? [tcfg[@"hc_lowrank"] intValue] : 256;
            cfg.vocab_size = tcfg[@"vocab_size"] ? [tcfg[@"vocab_size"] intValue]
                           : (em[@"rows"] ? [em[@"rows"] intValue] : 248320);
            cfg.rms_eps = tcfg[@"rms_norm_eps"] ? [tcfg[@"rms_norm_eps"] floatValue] : 1e-6f;
            cfg.num_experts = xm[@"num_experts"] ? [xm[@"num_experts"] intValue]
                            : (tcfg[@"num_experts"] ? [tcfg[@"num_experts"] intValue]
                            : (tcfg[@"num_local_experts"] ? [tcfg[@"num_local_experts"] intValue] : 256));
            cfg.top_k = tcfg[@"num_experts_per_tok"] ? [tcfg[@"num_experts_per_tok"] intValue]
                      : (tcfg[@"experts_per_token"] ? [tcfg[@"experts_per_token"] intValue]
                      : (xm[@"top_k"] ? [xm[@"top_k"] intValue] : 8));
            cfg.moe_inter = tcfg[@"moe_intermediate_size"] ? [tcfg[@"moe_intermediate_size"] intValue] : 512;
            if (!tcfg[@"moe_intermediate_size"] && [xm[@"fields"] count] > 0) {
                NSArray* f0sh = xm[@"fields"][0][@"shape"];
                if ([f0sh count] >= 1) cfg.moe_inter = [f0sh[0] intValue];
            }
            cfg.expert_group_size = xm[@"group_size"] ? [xm[@"group_size"] intValue] : 64;
            if (cfg.num_experts > kMaxExperts) { error_out = "num_experts exceeds kMaxExperts (512)"; return false; }
            if (cfg.top_k > kMaxTopK) { error_out = "top_k exceeds kMaxTopK (16)"; return false; }

            cfg.attn_q_heads = tcfg[@"num_attention_heads"] ? [tcfg[@"num_attention_heads"] intValue] : 16;
            cfg.attn_kv_heads = tcfg[@"num_key_value_heads"] ? [tcfg[@"num_key_value_heads"] intValue] : cfg.attn_q_heads;
            cfg.attn_head_dim = tcfg[@"head_dim"] ? [tcfg[@"head_dim"] intValue] : (cfg.hidden_size / cfg.attn_q_heads);
            if (cfg.attn_head_dim != 64 && cfg.attn_head_dim != 128 && cfg.attn_head_dim != 256) {
                error_out = "Unsupported head_dim (expected 64, 128, or 256): " + std::to_string(cfg.attn_head_dim);
                return false;
            }
            cfg.attn_scale = 1.0f / std::sqrt(float(cfg.attn_head_dim));

            // RoPE theta & rotary_dim (supports full RoPE and partial_rotary_factor)
            NSDictionary* rope_p = [tcfg[@"rope_parameters"] isKindOfClass:[NSDictionary class]] ? tcfg[@"rope_parameters"] : nil;
            if (tcfg[@"rope_theta"]) cfg.rope_theta = [tcfg[@"rope_theta"] floatValue];
            else if (rope_p && rope_p[@"rope_theta"]) cfg.rope_theta = [rope_p[@"rope_theta"] floatValue];
            else cfg.rope_theta = cfg.use_hyper_connections ? 10000000.0f : 1000000.0f;

            if (tcfg[@"rotary_dim"]) {
                cfg.rotary_dim = [tcfg[@"rotary_dim"] intValue];
            } else if (tcfg[@"partial_rotary_factor"]) {
                cfg.rotary_dim = int(std::round(cfg.attn_head_dim * [tcfg[@"partial_rotary_factor"] floatValue]));
            } else if (rope_p && rope_p[@"partial_rotary_factor"]) {
                cfg.rotary_dim = int(std::round(cfg.attn_head_dim * [rope_p[@"partial_rotary_factor"] floatValue]));
            } else {
                cfg.rotary_dim = cfg.use_hyper_connections ? 64 : cfg.attn_head_dim;
            }

            // Detect shared expert, attention output gate, QK-norm, RMSNorm (1+w vs w), PLE, GDN
            std::string lp0 = cfg.model_prefix + ".layers.0";
            cfg.has_shared_expert = impl_->locs.count(lp0 + ".mlp.shared_expert.gate_proj.weight") > 0;
            cfg.has_shared_gate   = impl_->locs.count(lp0 + ".mlp.shared_expert_gate.weight") > 0;
            if (cfg.has_shared_expert) {
                cfg.shared_inter = tcfg[@"shared_expert_intermediate_size"] ? [tcfg[@"shared_expert_intermediate_size"] intValue] : 0;
                if (cfg.shared_inter == 0) {
                    const auto& shw = impl_->locs[lp0 + ".mlp.shared_expert.gate_proj.weight"];
                    if (!shw.shape.empty()) cfg.shared_inter = shw.shape[0];
                }
            }
            cfg.norm_one_plus = tcfg[@"rms_one_plus"] ? [tcfg[@"rms_one_plus"] boolValue] : cfg.use_hyper_connections;
            cfg.router_norm_topk = tcfg[@"norm_topk_prob"] ? [tcfg[@"norm_topk_prob"] boolValue] : true;
            cfg.router_sigmoid = tcfg[@"router_sigmoid"] ? [tcfg[@"router_sigmoid"] boolValue]
                               : (tcfg[@"scoring_func"] && [tcfg[@"scoring_func"] isEqualToString:@"sigmoid"]);
            cfg.router_top_k_first = tcfg[@"router_top_k_first"] ? [tcfg[@"router_top_k_first"] boolValue] : false;

            // GDN dims (used only if any layer is linear_attention)
            cfg.gdn_hk = tcfg[@"linear_num_key_heads"] ? [tcfg[@"linear_num_key_heads"] intValue] : 16;
            cfg.gdn_hv = tcfg[@"linear_num_value_heads"] ? [tcfg[@"linear_num_value_heads"] intValue] : 32;
            cfg.gdn_kd = tcfg[@"linear_key_head_dim"] ? [tcfg[@"linear_key_head_dim"] intValue] : 128;
            cfg.gdn_vd = tcfg[@"linear_value_head_dim"] ? [tcfg[@"linear_value_head_dim"] intValue] : 128;
            cfg.gdn_v  = cfg.gdn_hv * cfg.gdn_vd;
            cfg.gdn_c  = 2 * cfg.gdn_hk * cfg.gdn_kd + cfg.gdn_v;
            // D32: the GDN output gate activation is a family trait the packer records ("silu" / "sigmoid");
            // bundles without the field keep the activation they were verified with (sigmoid for Qwen4 HC,
            // silu for the plain pre-norm hybrid, which is the Qwen3-Next / Qwen3.5 reference).
            if (NSString* ga = [tcfg[@"gdn_norm_gate_act"] isKindOfClass:[NSString class]] ? tcfg[@"gdn_norm_gate_act"] : nil) {
                cfg.gdn_gate_silu = [ga isEqualToString:@"silu"];
            } else {
                cfg.gdn_gate_silu = !cfg.use_hyper_connections;
            }

            // PLE detection
            cfg.has_ple = ([pm isKindOfClass:[NSDictionary class]] &&
                           impl_->locs.count(cfg.model_prefix + ".layers.1.ple.key_proj.weight") > 0);
            cfg.ple_layer_idx = cfg.has_ple ? 1 : -1;

            // Auto-detect attn_has_gate & attn_has_qk_norm from the first full_attention layer
            NSArray* ltypes = [tcfg[@"layer_types"] isKindOfClass:[NSArray class]] ? tcfg[@"layer_types"] : nil;
            // D32: HF configs that state the hybrid pattern as full_attention_interval (Qwen3-Next) instead of
            // layer_types: layer l is full attention iff (l + 1) % interval == 0, as in the reference model.
            if (!ltypes && tcfg[@"full_attention_interval"] && [tcfg[@"full_attention_interval"] intValue] > 1) {
                const int fai = [tcfg[@"full_attention_interval"] intValue];
                NSMutableArray* lt = [NSMutableArray arrayWithCapacity:NSUInteger(cfg.num_layers)];
                for (int l = 0; l < cfg.num_layers; ++l) [lt addObject:((l + 1) % fai == 0) ? @"full_attention" : @"linear_attention"];
                ltypes = lt;
            }
            if (ltypes) {
                bool any_lin = false;
                for (id t in ltypes) any_lin = any_lin || [t isEqual:@"linear_attention"];
                // The GDN kernels are specialised for 16 key heads / 32 value heads / head dim 128 (Qwen4, Qwen3-Next,
                // Qwen3.5-35B); refuse other shapes instead of computing garbage.
                if (any_lin && (cfg.gdn_hk != 16 || cfg.gdn_hv != 32 || cfg.gdn_kd != 128 || cfg.gdn_vd != 128)) {
                    error_out = "GDN kernels support 16 key / 32 value heads of dim 128 only; got " +
                                std::to_string(cfg.gdn_hk) + "/" + std::to_string(cfg.gdn_hv) + "/" +
                                std::to_string(cfg.gdn_kd) + "/" + std::to_string(cfg.gdn_vd);
                    return false;
                }
            }
            int first_attn_l = -1;
            for (int l = 0; l < cfg.num_layers; ++l) {
                bool is_lin = (ltypes && l < (int)[ltypes count] && [ltypes[l] isEqualToString:@"linear_attention"]);
                if (!is_lin) { first_attn_l = l; break; }
            }
            if (first_attn_l >= 0) {
                std::string ap0 = cfg.model_prefix + ".layers." + std::to_string(first_attn_l) + ".self_attn";
                auto itq = impl_->locs.find(ap0 + ".q_proj.weight");
                if (itq != impl_->locs.end() && !itq->second.shape.empty()) {
                    cfg.attn_has_gate = (itq->second.shape[0] == cfg.attn_q_heads * cfg.attn_head_dim * 2);
                }
                cfg.attn_has_qk_norm = (impl_->locs.count(ap0 + ".q_norm.weight") > 0 &&
                                        impl_->locs.count(ap0 + ".k_norm.weight") > 0);
            }

            cfg.mtp_layer_slot = cfg.num_layers;
            cfg.total_layer_slots = cfg.num_layers + (has_mtp_tensors ? 1 : 0);
            cfg.embed_bits = em[@"bits"] ? [em[@"bits"] intValue] : 8;
            cfg.embed_group_size = em[@"group_size"] ? [em[@"group_size"] intValue] : 64;
            if (tcfg[@"eos_token_id"]) {
                id ev = tcfg[@"eos_token_id"];
                cfg.eos_id = [ev isKindOfClass:[NSArray class]] && [(NSArray*)ev count] > 0
                           ? [[(NSArray*)ev firstObject] intValue] : [ev intValue];
            } else {
                cfg.eos_id = 2;
            }
            if (tcfg[@"im_end_token_id"]) cfg.im_end_id = [tcfg[@"im_end_token_id"] intValue];
            else if (cfg.vocab_size == 248320) cfg.im_end_id = 248046;
            else cfg.im_end_id = -1;
            impl_->eos_id = cfg.eos_id;

            cfg.arch_name = cfg.use_hyper_connections ? "qwen4_hc"
                          : ((ltypes != nil) ? "gqa_moe_hybrid" : "gqa_moe");

            if (const char* tsr = getenv("UNDERTOW_TAIL_SKIP_RANK")) {
                impl_->tail_skip_rank = std::max(4, std::min(cfg.top_k, atoi(tsr)));
            } else if (impl_->tail_skip_rank > cfg.top_k) {
                impl_->tail_skip_rank = cfg.top_k;
            }

            impl_->b_route_params = impl_->make_shared(size_t(cfg.total_layer_slots) * 2 * Impl::kRouteStride);
            impl_->b_route_indirect = impl_->make_shared(size_t(cfg.total_layer_slots) * 2 * 16);

            impl_->resident_bytes = use_mtp ? total_res_bytes
                                            : ((non_mtp_end > 0 && non_mtp_end <= total_res_bytes) ? non_mtp_end : total_res_bytes);

            // Load resident.bin via F_NOCACHE pread
            NSString* rpath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"resident.bin"];
            int rfd = open(rpath.UTF8String, O_RDONLY);
            if (rfd < 0) { error_out = "Cannot open resident.bin"; return false; }
            fcntl(rfd, F_NOCACHE, 1);
            impl_->resident_buf = [impl_->device newBufferWithLength:impl_->resident_bytes options:MTLResourceStorageModeShared];
            if (!impl_->resident_buf) { close(rfd); error_out = "Failed to allocate resident MTLBuffer"; return false; }
            uint8_t* dst = static_cast<uint8_t*>([impl_->resident_buf contents]);
            constexpr size_t kChunk = 64 * 1024 * 1024;
            uint64_t done = 0;
            while (done < impl_->resident_bytes) {
                size_t want = size_t(std::min<uint64_t>(kChunk, impl_->resident_bytes - done));
                if (!pread_all(rfd, dst + done, want, off_t(done))) {
                    close(rfd);
                    error_out = "Short read on resident.bin";
                    return false;
                }
                done += want;
            }
            close(rfd);

            // Open streaming files
            impl_->embed_row_bytes = [em[@"row_bytes"] unsignedLongLongValue];
            impl_->embed_w_bytes = [em[@"weight_bytes"] unsignedLongLongValue];
            impl_->embed_s_bytes = [em[@"scales_bytes"] unsignedLongLongValue];
            NSString* epath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"embed.bin"];
            impl_->embed_fd = open(epath.UTF8String, O_RDONLY);
            if (impl_->embed_fd < 0) { error_out = "Cannot open embed.bin"; return false; }
            fcntl(impl_->embed_fd, F_NOCACHE, 1);
            { struct stat st{}; fstat(impl_->embed_fd, &st); impl_->embed_num_rows = std::max<uint64_t>(1, uint64_t(st.st_size) / impl_->embed_row_bytes); }

            if (cfg.has_ple) {
                impl_->ple_row_bytes = [pm[@"row_bytes"] unsignedLongLongValue];
                impl_->ple_w_bytes = [pm[@"weight_bytes"] unsignedLongLongValue];
                impl_->ple_s_bytes = [pm[@"scales_bytes"] unsignedLongLongValue];
                NSString* ppath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"ple.bin"];
                impl_->ple_fd = open(ppath.UTF8String, O_RDONLY);
                if (impl_->ple_fd < 0) { error_out = "Cannot open ple.bin"; return false; }
                fcntl(impl_->ple_fd, F_NOCACHE, 1);
                { struct stat st{}; fstat(impl_->ple_fd, &st); impl_->ple_num_rows = std::max<uint64_t>(1, uint64_t(st.st_size) / impl_->ple_row_bytes); }
            }

            impl_->expert_bytes = [xm[@"expert_bytes"] unsignedLongLongValue];
            impl_->expert_num = cfg.num_experts;
            NSArray* xfields = xm[@"fields"];
            for (int i = 0; i < 9; ++i) {
                impl_->ef[i].offset = [xfields[i][@"offset"] unsignedLongLongValue];
                impl_->ef[i].nbytes = [xfields[i][@"nbytes"] unsignedLongLongValue];
            }
            NSString* xpath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"experts.bin"];
            { struct stat st{}; if (stat(xpath.UTF8String, &st) == 0) impl_->experts_total_slots = std::max<uint64_t>(1, uint64_t(st.st_size) / impl_->expert_bytes); }
            impl_->has_expert_index = false;
            impl_->expert_index.clear();
            if (NSString* idx_name = xm[@"index_file"]) {
                NSString* idx_path = [@(bundle_dir.c_str()) stringByAppendingPathComponent:idx_name];
                if (FILE* fidx = fopen(idx_path.UTF8String, "rb")) {
                    fseek(fidx, 0, SEEK_END);
                    long fsz = ftell(fidx);
                    fseek(fidx, 0, SEEK_SET);
                    size_t n_ent = size_t(fsz) / sizeof(ExpertIndexEntry);
                    if (n_ent > 0) {
                        impl_->expert_index.resize(n_ent);
                        if (fread(impl_->expert_index.data(), sizeof(ExpertIndexEntry), n_ent, fidx) == n_ent) {
                            impl_->has_expert_index = true;
                            impl_->experts_total_slots = uint64_t(n_ent);
                        }
                    }
                    fclose(fidx);
                }
                if (NSDictionary* cf_dict = xm[@"cold_format"]) {
                    // Kernels read H128-rotated Q2 gate/up and Q3 (fmt 1) or Q2 (fmt 2, D33) down, gs 64.
                    const int gub = cf_dict[@"gate_up_bits"] ? [cf_dict[@"gate_up_bits"] intValue] : 2;
                    const int dnb = cf_dict[@"down_bits"] ? [cf_dict[@"down_bits"] intValue] : 3;
                    const int cgs = cf_dict[@"group_size"] ? [cf_dict[@"group_size"] intValue] : 64;
                    if (gub != 2 || (dnb != 2 && dnb != 3) || cgs != 64) {
                        error_out = "unsupported cold_format (gate_up_bits/down_bits/group_size)"; return false;
                    }
                    impl_->cold_expert_bytes = [cf_dict[@"expert_bytes"] unsignedLongLongValue];
                    NSArray* cfields = cf_dict[@"fields"];
                    for (int i = 0; i < 9 && i < (int)[cfields count]; ++i) {
                        impl_->cf[i].offset = [cfields[i][@"offset"] unsignedLongLongValue];
                        impl_->cf[i].nbytes = [cfields[i][@"nbytes"] unsignedLongLongValue];
                    }
                }
            }
            if (!getenv("UNDERTOW_PAGECACHE")) { int gfd = open(xpath.UTF8String, O_RDONLY); if (gfd >= 0) fcntl(gfd, F_GLOBAL_NOCACHE, 1); }
            impl_->experts_handle = [impl_->device newIOFileHandleWithURL:[NSURL fileURLWithPath:xpath] error:&err];
            if (!impl_->experts_handle) { error_out = "newIOFileHandle failed"; return false; }
            MTLIOCommandQueueDescriptor* iod = [MTLIOCommandQueueDescriptor new];
            iod.type = MTLIOCommandQueueTypeConcurrent;
            iod.priority = MTLIOPriorityHigh;
            iod.maxCommandBufferCount = 16;
            impl_->io_queue = [impl_->device newIOCommandQueueWithDescriptor:iod error:&err];
            if (!impl_->io_queue) { error_out = "newIOCommandQueue failed"; return false; }
            if (const char* pm_env = getenv("Q4MOB_PREF_MODE")) impl_->prefetch_mode = atoi(pm_env);
            if (const char* pt_env = getenv("Q4MOB_PREF_TAU"))  impl_->prefetch_tau = float(atof(pt_env));
            if (const char* mmt = getenv("UNDERTOW_MMA_MIN_T")) impl_->mma_min_t = std::max(2, std::min(16, atoi(mmt)));

            // Bind layers 0..num_layers-1 dynamically
            if (cfg.gdn_gate_silu) impl_->p_gdn_norm = make_pipe("gdn_norm_gate_silu");
            impl_->layers.assign(size_t(cfg.num_layers), LayerWeights{});
            impl_->gdn_idx.assign(size_t(cfg.num_layers), -1);
            impl_->attn_idx.assign(size_t(cfg.num_layers), -1);
            int g_count = 0, a_count = 0;
            for (int l = 0; l < cfg.num_layers; ++l) {
                auto& lw = impl_->layers[l];
                std::string lp = cfg.model_prefix + ".layers." + std::to_string(l);
                lw.is_linear = (ltypes && l < (int)[ltypes count] && [ltypes[l] isEqualToString:@"linear_attention"]);
                lw.has_ple = (cfg.has_ple && l == cfg.ple_layer_idx);
                if (cfg.use_hyper_connections) {
                    lw.attn_hc = impl_->load_hc(lp + ".attn_hyper_connection", true);
                    lw.mlp_hc = impl_->load_hc(lp + ".mlp_hyper_connection", true);
                } else {
                    lw.input_norm = impl_->must_loc(lp + ".input_layernorm.weight");
                    lw.post_attn_norm = impl_->must_loc(lp + ".post_attention_layernorm.weight");
                }
                if (lw.is_linear) {
                    impl_->gdn_idx[l] = g_count++;
                    impl_->attn_idx[l] = -1;
                    std::string gp = lp + ".linear_attn";
                    lw.gdn.qkv = impl_->load_qproj(gp + ".in_proj_qkv", uint32_t(cfg.gdn_c), uint32_t(cfg.hidden_size));
                    lw.gdn.z   = impl_->load_qproj(gp + ".in_proj_z", uint32_t(cfg.gdn_v), uint32_t(cfg.hidden_size));
                    lw.gdn.b   = impl_->load_qproj(gp + ".in_proj_b", uint32_t(cfg.gdn_hv), uint32_t(cfg.hidden_size));
                    lw.gdn.a   = impl_->load_qproj(gp + ".in_proj_a", uint32_t(cfg.gdn_hv), uint32_t(cfg.hidden_size));
                    lw.gdn.out = impl_->load_qproj(gp + ".out_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.gdn_v));
                    lw.gdn.conv_w  = impl_->must_loc(gp + ".conv1d.weight");
                    lw.gdn.A_log   = impl_->must_loc(gp + ".A_log");
                    lw.gdn.dt_bias = impl_->must_loc(gp + ".dt_bias");
                    lw.gdn.norm_w  = impl_->must_loc(gp + ".norm.weight");
                } else {
                    impl_->attn_idx[l] = a_count++;
                    impl_->gdn_idx[l] = -1;
                    std::string ap = lp + ".self_attn";
                    uint32_t q_out_dim = uint32_t(cfg.attn_q_heads * cfg.attn_head_dim * (cfg.attn_has_gate ? 2 : 1));
                    lw.attn.q = impl_->load_qproj(ap + ".q_proj", q_out_dim, uint32_t(cfg.hidden_size));
                    lw.attn.k = impl_->load_qproj(ap + ".k_proj", uint32_t(cfg.attn_kv_heads * cfg.attn_head_dim), uint32_t(cfg.hidden_size));
                    lw.attn.v = impl_->load_qproj(ap + ".v_proj", uint32_t(cfg.attn_kv_heads * cfg.attn_head_dim), uint32_t(cfg.hidden_size));
                    lw.attn.o = impl_->load_qproj(ap + ".o_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.attn_q_heads * cfg.attn_head_dim));
                    auto it_qn = impl_->locs.find(ap + ".q_norm.weight");
                    auto it_kn = impl_->locs.find(ap + ".k_norm.weight");
                    if (it_qn != impl_->locs.end() && it_kn != impl_->locs.end()) {
                        lw.attn.q_norm = it_qn->second;
                        lw.attn.k_norm = it_kn->second;
                        lw.attn.has_q_norm = true;
                        lw.attn.has_k_norm = true;
                    }
                }
                std::string mp = lp + ".mlp";
                if (impl_->locs.count(mp + ".gate.scales") && impl_->locs.count(mp + ".gate.biases")) {
                    lw.moe.gate_is_quant = true;
                    lw.moe.gate_q = impl_->load_qproj(mp + ".gate", uint32_t(cfg.num_experts), uint32_t(cfg.hidden_size));
                } else {
                    lw.moe.gate_is_quant = false;
                    lw.moe.gate_bf16 = impl_->must_loc(mp + ".gate.weight");
                    auto it_gb = impl_->locs.find(mp + ".gate.bias");
                    if (it_gb != impl_->locs.end()) {
                        lw.moe.gate_bias = it_gb->second;
                        lw.moe.has_gate_bias = true;
                    }
                }
                lw.moe.has_shared = cfg.has_shared_expert;
                lw.moe.has_shared_gate = cfg.has_shared_gate;
                if (cfg.has_shared_expert) {
                    lw.moe.shared_gate = impl_->load_qproj(mp + ".shared_expert.gate_proj", uint32_t(cfg.shared_inter), uint32_t(cfg.hidden_size));
                    lw.moe.shared_up   = impl_->load_qproj(mp + ".shared_expert.up_proj", uint32_t(cfg.shared_inter), uint32_t(cfg.hidden_size));
                    lw.moe.shared_down = impl_->load_qproj(mp + ".shared_expert.down_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.shared_inter));
                    if (cfg.has_shared_gate) {
                        lw.moe.shared_expert_gate = impl_->load_qproj(mp + ".shared_expert_gate", 1u, uint32_t(cfg.hidden_size));
                    }
                }
            }

            // Optional PLE metadata
            if (cfg.has_ple) {
                std::string pp = cfg.model_prefix + ".layers." + std::to_string(cfg.ple_layer_idx) + ".ple";
                impl_->ple.key_proj   = impl_->load_qproj(pp + ".key_proj", uint32_t(cfg.hc_width), uint32_t(cfg.hidden_size));
                impl_->ple.value_proj = impl_->load_qproj(pp + ".value_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.hidden_size));
                impl_->ple.norm_key   = impl_->must_loc(pp + ".norm_key.weight");
                impl_->ple.norm_query = impl_->must_loc(pp + ".norm_query.weight");
                impl_->ple.norm_conv  = impl_->must_loc(pp + ".norm_conv.weight");
                impl_->ple.conv_w     = impl_->must_loc(pp + ".conv1d.weight");
                auto copy_from_res = [&](const std::string& k, void* out_p, size_t n) {
                    auto loc = impl_->must_loc(k);
                    std::memcpy(out_p, dst + loc.offset, n);
                };
                uint16_t ws_bf16 = 0;
                copy_from_res(pp + ".ple_embedding.ngram_embedding.weight_scale", &ws_bf16, 2);
                impl_->ple.weight_scale = bf16_to_f32_host(ws_bf16);
                copy_from_res(pp + ".ple_embedding.layer_multipliers", impl_->ple.multipliers, sizeof(impl_->ple.multipliers));
                copy_from_res(pp + ".ple_embedding.ngram_heads_vocab_sizes", impl_->ple.head_sizes, sizeof(impl_->ple.head_sizes));
                copy_from_res(pp + ".ple_embedding.ngram_heads_offsets", impl_->ple.head_offsets, sizeof(impl_->ple.head_offsets));
            }

            if (cfg.use_hyper_connections) {
                impl_->final_mixer = impl_->load_hc(cfg.model_prefix + ".hyper_connection_mixer", false);
            } else {
                impl_->final_norm = impl_->must_loc(cfg.model_prefix + ".norm.weight");
            }
            impl_->lm_head = impl_->load_qproj(cfg.lm_head_key, uint32_t(cfg.vocab_size), uint32_t(cfg.hidden_size));

            // Bind MTP module if enabled
            impl_->mtp.enabled = use_mtp;
            if (use_mtp) {
                impl_->mtp.pre_fc_norm_embedding = impl_->must_loc("mtp.pre_fc_norm_embedding.weight");
                impl_->mtp.pre_fc_norm_hidden    = impl_->must_loc("mtp.pre_fc_norm_hidden.weight");
                impl_->mtp.fc_embedding          = impl_->load_qproj("mtp.fc_embedding", uint32_t(cfg.hidden_size), uint32_t(cfg.hidden_size));
                impl_->mtp.fc_hidden             = impl_->load_qproj("mtp.fc_hidden", uint32_t(cfg.hidden_size), uint32_t(cfg.hidden_size));
                impl_->mtp.final_mixer           = impl_->load_hc("mtp.hyper_connection_mixer", false);

                auto& ml = impl_->mtp.layer;
                ml.is_linear = false;
                ml.has_ple = false;
                ml.attn_hc = impl_->load_hc("mtp.layers.0.attn_hyper_connection", true);
                ml.mlp_hc  = impl_->load_hc("mtp.layers.0.mlp_hyper_connection", true);
                uint32_t q_out_dim = uint32_t(cfg.attn_q_heads * cfg.attn_head_dim * (cfg.attn_has_gate ? 2 : 1));
                ml.attn.q  = impl_->load_qproj("mtp.layers.0.self_attn.q_proj", q_out_dim, uint32_t(cfg.hidden_size));
                ml.attn.k  = impl_->load_qproj("mtp.layers.0.self_attn.k_proj", uint32_t(cfg.attn_kv_heads * cfg.attn_head_dim), uint32_t(cfg.hidden_size));
                ml.attn.v  = impl_->load_qproj("mtp.layers.0.self_attn.v_proj", uint32_t(cfg.attn_kv_heads * cfg.attn_head_dim), uint32_t(cfg.hidden_size));
                ml.attn.o  = impl_->load_qproj("mtp.layers.0.self_attn.o_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.attn_q_heads * cfg.attn_head_dim));
                if (impl_->locs.count("mtp.layers.0.self_attn.q_norm.weight")) {
                    ml.attn.q_norm = impl_->must_loc("mtp.layers.0.self_attn.q_norm.weight");
                    ml.attn.k_norm = impl_->must_loc("mtp.layers.0.self_attn.k_norm.weight");
                    ml.attn.has_q_norm = true;
                    ml.attn.has_k_norm = true;
                }
                ml.moe.gate_bf16 = impl_->must_loc("mtp.layers.0.mlp.gate.weight");
                ml.moe.has_shared = cfg.has_shared_expert;
                ml.moe.has_shared_gate = cfg.has_shared_gate;
                if (cfg.has_shared_expert) {
                    ml.moe.shared_gate = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.gate_proj", uint32_t(cfg.shared_inter), uint32_t(cfg.hidden_size));
                    ml.moe.shared_up   = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.up_proj", uint32_t(cfg.shared_inter), uint32_t(cfg.hidden_size));
                    ml.moe.shared_down = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.down_proj", uint32_t(cfg.hidden_size), uint32_t(cfg.shared_inter));
                    if (cfg.has_shared_gate) {
                        ml.moe.shared_expert_gate = impl_->load_qproj("mtp.layers.0.mlp.shared_expert_gate", 1u, uint32_t(cfg.hidden_size));
                    }
                }
            }

            // Allocate ping-pong recurrent states ONLY when the model actually uses PLE / GDN!
            for (int bank = 0; bank < 2; ++bank) {
                if (cfg.has_ple) {
                    impl_->ple_conv_state[bank] = impl_->make_shared(9 * size_t(cfg.hc_width) * sizeof(float));
                }
                for (int i = 0; i < g_count; ++i) {
                    impl_->gdn_conv_states[bank].push_back(impl_->make_shared(3 * size_t(cfg.gdn_c) * sizeof(float)));
                    impl_->gdn_states[bank].push_back(impl_->make_shared(size_t(cfg.gdn_hv) * size_t(cfg.gdn_vd) * size_t(cfg.gdn_kd) * sizeof(uint16_t)));
                }
            }
            if (cfg.has_ple) {
                impl_->b_ple_trace = impl_->make_shared(size_t(kMaxSpecT - 1) * size_t(cfg.hc_width) * sizeof(float));
            }
            if (g_count > 0) {
                impl_->b_gdn_qkv_trace  = impl_->make_shared(size_t(g_count) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_c) * sizeof(uint16_t));
                impl_->b_gdn_conv_trace = impl_->make_shared(size_t(g_count) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_c) * sizeof(uint16_t));
                impl_->b_gdn_ab_trace   = impl_->make_shared(size_t(g_count) * size_t(kMaxSpecT - 1) * size_t(cfg.gdn_hv * 2) * sizeof(float));
            }

            size_t kv_elem_sz = impl_->kv_q8 ? sizeof(int8_t) : sizeof(uint16_t);
            size_t kv_bytes = size_t(cfg.attn_kv_heads) * size_t(max_seq_len) * size_t(cfg.attn_head_dim) * kv_elem_sz;
            size_t kv_sc_bytes = size_t(cfg.attn_kv_heads) * size_t(max_seq_len) * sizeof(float);
            for (int i = 0; i < a_count; ++i) {
                impl_->k_caches.push_back(impl_->make_shared(kv_bytes));
                impl_->v_caches.push_back(impl_->make_shared(kv_bytes));
                if (impl_->kv_q8) {
                    impl_->k_scales.push_back(impl_->make_shared(kv_sc_bytes));
                    impl_->v_scales.push_back(impl_->make_shared(kv_sc_bytes));
                }
            }
            if (use_mtp) {
                impl_->mtp_k_cache = impl_->make_shared(kv_bytes);
                impl_->mtp_v_cache = impl_->make_shared(kv_bytes);
                if (impl_->kv_q8) {
                    impl_->mtp_k_scale = impl_->make_shared(kv_sc_bytes);
                    impl_->mtp_v_scale = impl_->make_shared(kv_sc_bytes);
                }
            }

            // Dynamic scratch buffers (allocate HC / PLE / GDN / Shared / MTP scratch only when used!)
            const size_t pfT = size_t(kMaxPrefillT);
            const size_t hid = size_t(cfg.hidden_size);
            const size_t hcw = size_t(cfg.hc_width);
            impl_->b_hyper = impl_->make_shared(pfT * hcw * 4);
            impl_->b_mixed = impl_->make_shared(pfT * hid * 4);
            if (impl_->tap_f) impl_->b_tapmix = impl_->make_shared(hid * 4);
            impl_->b_mixed_had = impl_->make_shared(pfT * hid * 4);
            impl_->b_branch = impl_->make_shared(pfT * hid * 4);
            if (cfg.use_hyper_connections) {
                impl_->b_normed  = impl_->make_shared(pfT * hcw * 4);
                impl_->b_mix_low = impl_->make_shared(pfT * size_t(cfg.hc_lowrank) * 4);
                impl_->b_mix_up  = impl_->make_shared(pfT * hcw * 4);
                impl_->b_inj     = impl_->make_shared(pfT * size_t(cfg.hc_streams) * 4);
            }
            if (cfg.has_ple) {
                impl_->b_ple_emb = impl_->make_shared(pfT * hid * 4);
                impl_->b_ple_k   = impl_->make_shared(pfT * hcw * 4);
                impl_->b_ple_q   = impl_->make_shared(pfT * hcw * 4);
                impl_->b_ple_v   = impl_->make_shared(pfT * hid * 4);
                impl_->b_ple_gv  = impl_->make_shared(pfT * hcw * 4);
                impl_->b_ple_gn  = impl_->make_shared(pfT * hcw * 4);
            }
            if (g_count > 0) {
                impl_->b_qkv      = impl_->make_shared(pfT * size_t(cfg.gdn_c) * 4);
                impl_->b_conv_out = impl_->make_shared(pfT * size_t(cfg.gdn_c) * 4);
                impl_->b_z        = impl_->make_shared(pfT * size_t(cfg.gdn_v) * 4);
                impl_->b_a        = impl_->make_shared(pfT * size_t(cfg.gdn_hv) * 4);
                impl_->b_b        = impl_->make_shared(pfT * size_t(cfg.gdn_hv) * 4);
                impl_->b_gdn_y    = impl_->make_shared(pfT * size_t(cfg.gdn_v) * 4);
            }
            if (a_count > 0 || use_mtp) {
                const size_t q_dim = size_t(cfg.attn_q_heads) * size_t(cfg.attn_head_dim);
                const size_t kv_dim = size_t(cfg.attn_kv_heads) * size_t(cfg.attn_head_dim);
                impl_->b_q_proj   = impl_->make_shared(pfT * q_dim * (cfg.attn_has_gate ? 2u : 1u) * 4);
                impl_->b_q        = impl_->make_shared(pfT * q_dim * 4);
                if (cfg.attn_has_gate) impl_->b_gate = impl_->make_shared(pfT * q_dim * 4);
                impl_->b_k        = impl_->make_shared(pfT * kv_dim * 4);
                impl_->b_v        = impl_->make_shared(pfT * kv_dim * 4);
                impl_->b_attn_out = impl_->make_shared(pfT * q_dim * 4);
            }
            impl_->b_router      = impl_->make_shared(pfT * size_t(cfg.num_experts) * 4);
            impl_->b_pred_mixed   = impl_->make_shared(size_t(kMaxT) * hid * 4);
            impl_->b_pred_router  = impl_->make_shared(size_t(kMaxT) * size_t(cfg.num_experts) * 4);
            if (cfg.has_shared_expert) {
                impl_->b_sh_g    = impl_->make_shared(pfT * size_t(cfg.shared_inter) * 4);
                impl_->b_sh_u    = impl_->make_shared(pfT * size_t(cfg.shared_inter) * 4);
                impl_->b_sh_h    = impl_->make_shared(pfT * size_t(cfg.shared_inter) * 4);
                impl_->b_sh_y    = impl_->make_shared(pfT * hid * 4);
                if (cfg.has_shared_gate) impl_->b_sh_gate = impl_->make_shared(std::max<size_t>(64, pfT * 4));
            }
            impl_->b_ex_h_all     = impl_->make_shared(size_t(kMaxUniqTN) * size_t(kMaxT) * size_t(cfg.moe_inter) * 4);
            impl_->b_logits       = impl_->make_shared(size_t(kMaxSpecT) * size_t(cfg.vocab_size) * 4);
            impl_->b_argmax_ids   = impl_->make_shared(size_t(kMaxSpecT) * sizeof(int32_t));
            impl_->b_argmax_probs = impl_->make_shared(size_t(kMaxSpecT) * sizeof(float));
            if (use_mtp) {
                impl_->b_mtp_emb     = impl_->make_shared(pfT * hid * 4);
                impl_->b_mtp_enorm   = impl_->make_shared(pfT * hid * 4);
                impl_->b_mtp_eproj   = impl_->make_shared(pfT * hid * 4);
                impl_->b_mtp_hnorm   = impl_->make_shared(pfT * hcw * 4);
                impl_->b_mtp_hproj   = impl_->make_shared(pfT * hcw * 4);
                impl_->b_mtp_hyper   = impl_->make_shared(pfT * hcw * 4);
                impl_->b_mtp_chain_h = impl_->make_shared(hcw * 4);
                impl_->b_draft_vocab_ids = impl_->make_shared(size_t(cfg.vocab_size) * sizeof(uint32_t));
            }
            impl_->b_saved_hyper = impl_->make_shared(pfT * hcw * 4);
            impl_->b_pf_meta = impl_->make_shared(sizeof(MoePrefillMeta));
            impl_->b_pf_h = impl_->make_shared(size_t(kMaxPrefillPairs) * size_t(cfg.moe_inter) * 4);
            impl_->b_pf_y = impl_->make_shared(size_t(kMaxPrefillPairs) * hid * 4);

            impl_->ws_ema = double(cfg.num_layers * cfg.top_k + (use_mtp ? cfg.top_k : 0));
            impl_->ws_hot_ema = impl_->ws_ema * 0.6;
            impl_->ws_cold_ema = impl_->ws_ema * 0.4;

            if (const char* ep = getenv("UNDERTOW_PROFILE_PATH")) {
                impl_->profile_path = ep;
            } else {
                impl_->profile_path = bundle_dir + "/expert_profile.bin";
            }

            // Dual-Size Hot/Cold Expert Arena: packs Hot Q4 and Cold Hadamard Q2/Q3 inside the exact same RAM budget!
            const uint64_t align4k = Impl::kSlotAlign;
            impl_->hot_slot_bytes  = (impl_->expert_bytes + align4k - 1) & ~(align4k - 1);
            impl_->cold_slot_bytes = (impl_->cold_expert_bytes > 0)
                                   ? ((impl_->cold_expert_bytes + align4k - 1) & ~(align4k - 1))
                                   : impl_->hot_slot_bytes;

            impl_->dual_arena = false;
            impl_->hot_slots = impl_->cache_slots;
            impl_->cold_slots = 0;
            const uint32_t total_keys = uint32_t(cfg.total_layer_slots * cfg.num_experts);
            if (impl_->has_expert_index && impl_->cold_expert_bytes > 0 &&
                impl_->cold_slot_bytes < impl_->hot_slot_bytes && impl_->cache_slots >= 32 &&
                !getenv("UNDERTOW_FLAT_POOL")) {
                int n_hot_b = 0, n_cold_b = 0;
                for (const auto& ent : impl_->expert_index) {
                    if (ent.fmt == 0u) n_hot_b++; else n_cold_b++;
                }
                if (n_hot_b >= 16 && n_cold_b >= 16) {
                    double hot_frac = double(n_hot_b) / double(n_hot_b + n_cold_b);
                    if (FILE* pfp = fopen(impl_->profile_path.c_str(), "rb")) {
                        Impl::ProfileHeader hdr{};
                        std::vector<float> scores(total_keys, 0.0f);
                        if (fread(&hdr, sizeof(hdr), 1, pfp) == 1 && hdr.magic == Impl::kProfileMagic &&
                            hdr.num_keys == total_keys && fread(scores.data(), sizeof(float), total_keys, pfp) == total_keys) {
                            uint64_t lim = std::min<uint64_t>(total_keys, impl_->experts_total_slots);
                            std::vector<std::pair<float, uint64_t>> rk;
                            rk.reserve(lim);
                            for (uint64_t k = 0; k < lim; ++k) if (scores[k] > 0.0f) rk.emplace_back(scores[k], k);
                            // D33: share of all routed traffic (profile mass over every expert) that lands on
                            // hot-format experts. The old estimate used only the top-N experts and was clamped to
                            // [0.25, 0.80], which starved the cold arena once most traffic moved to cold experts.
                            double hot_w = 0.0, tot_w = 0.0;
                            for (const auto& r : rk) {
                                tot_w += double(r.first);
                                if (impl_->expert_fmt(r.second) == 0u) hot_w += double(r.first);
                            }
                            if (tot_w > 0.0) hot_frac = hot_w / tot_w;
                        }
                        fclose(pfp);
                    }
                    if (const char* hf_env = getenv("UNDERTOW_HOT_FRAC")) hot_frac = atof(hf_env);
                    hot_frac = std::max(0.0, std::min(1.0, hot_frac));

                    uint64_t budget_bytes = uint64_t(impl_->cache_slots) * impl_->hot_slot_bytes;
                    double avg_b = hot_frac * double(impl_->hot_slot_bytes) + (1.0 - hot_frac) * double(impl_->cold_slot_bytes);
                    int est_total = int(double(budget_bytes) / avg_b);
                    int nh = std::min(n_hot_b, std::max(16, int(std::round(est_total * hot_frac))));
                    if (getenv("UNDERTOW_ARENA_DEBUG")) fprintf(stderr, "arena: hot_frac=%.3f est_total=%d\n", hot_frac, est_total);
                    if (uint64_t(nh) * impl_->hot_slot_bytes > budget_bytes) nh = int(budget_bytes / impl_->hot_slot_bytes);
                    uint64_t rem = budget_bytes - uint64_t(nh) * impl_->hot_slot_bytes;
                    int nc = std::min(n_cold_b, int(rem / impl_->cold_slot_bytes));
                    if (nc >= 16) {
                        impl_->dual_arena = true;
                        impl_->hot_slots = nh;
                        impl_->cold_slots = nc;
                    }
                }
            }
            impl_->total_cache_slots = impl_->hot_slots + impl_->cold_slots;
            const size_t total_slots_all = size_t(impl_->total_cache_slots + Impl::kStagingSlots);
            impl_->slot_byte_off.resize(total_slots_all);
            impl_->slot_off_4k.resize(total_slots_all);
            uint64_t cur_off = 0;
            for (int s = 0; s < impl_->hot_slots; ++s) {
                impl_->slot_byte_off[s] = cur_off;
                impl_->slot_off_4k[s] = uint32_t(cur_off / align4k);
                cur_off += impl_->hot_slot_bytes;
            }
            for (int s = 0; s < impl_->cold_slots; ++s) {
                int idx = impl_->hot_slots + s;
                impl_->slot_byte_off[idx] = cur_off;
                impl_->slot_off_4k[idx] = uint32_t(cur_off / align4k);
                cur_off += impl_->cold_slot_bytes;
            }
            for (int s = 0; s < Impl::kStagingSlots; ++s) {
                int idx = impl_->total_cache_slots + s;
                impl_->slot_byte_off[idx] = cur_off;
                impl_->slot_off_4k[idx] = uint32_t(cur_off / align4k);
                cur_off += impl_->hot_slot_bytes;
            }

            {
                size_t pg = size_t(getpagesize());
                size_t bytes = size_t((cur_off + pg - 1) / pg * pg);
                void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
                if (mem == MAP_FAILED) { error_out = "mmap expert pool failed"; return false; }
                impl_->pool_mem = static_cast<uint8_t*>(mem);
                impl_->b_exp_pool = [impl_->device newBufferWithBytesNoCopy:mem length:bytes
                                                                    options:MTLResourceStorageModeShared
                                                                deallocator:^(void* p, NSUInteger n) { munmap(p, n); }];
            }
            if (!impl_->b_exp_pool) { error_out = "Failed to allocate expert pool MTLBuffer"; return false; }
            impl_->slot_key.assign(impl_->total_cache_slots, -1);
            impl_->slot_stamp.assign(impl_->total_cache_slots, 0);
            impl_->active_hot_slots = impl_->hot_slots;
            impl_->active_cold_slots = impl_->cold_slots;
            impl_->active_slots = impl_->total_cache_slots;
            if (getenv("UNDERTOW_RAM_GOVERNOR") && impl_->cache_slots > 0) {
                undertow::MemoryGovernor::Config gc;
                gc.cap_slots = impl_->cache_slots;
                gc.min_slots = std::min(128, impl_->cache_slots);
                gc.slot_gib = double(impl_->hot_slot_bytes) / 1073741824.0;
                int init = undertow::MemoryGovernor::initial_slots(gc);
                impl_->governor = std::make_unique<undertow::MemoryGovernor>(gc, init);
                impl_->apply_budget();
                impl_->governor->start();
            }
            impl_->choose_policy();
            impl_->key_to_slot.assign(total_keys, -1);
            impl_->key_freq.assign(total_keys, 0);
            impl_->session_freq.assign(total_keys, 0);
            impl_->key_last_tok.assign(total_keys, 0);
            impl_->total_steps_seen = 0;
            // Allocate & initialize Sprint 3B-1 GPU router metadata buffers (< 60 KiB total!)
            impl_->resident_backbone_count = 0;
            impl_->b_gpu_key_to_slot = impl_->make_shared(size_t(total_keys) * sizeof(int16_t));
            std::memset([impl_->b_gpu_key_to_slot contents], 0xFF, size_t(total_keys) * sizeof(int16_t));
            impl_->b_gpu_slot_off_4k = impl_->make_shared(impl_->slot_off_4k.size() * sizeof(uint32_t));
            std::memcpy([impl_->b_gpu_slot_off_4k contents], impl_->slot_off_4k.data(), impl_->slot_off_4k.size() * sizeof(uint32_t));
            impl_->b_gpu_exp_fmt = impl_->make_shared(size_t(impl_->experts_total_slots));
            {
                uint8_t* fmts = static_cast<uint8_t*>([impl_->b_gpu_exp_fmt contents]);
                for (uint64_t fs = 0; fs < impl_->experts_total_slots; ++fs) fmts[fs] = uint8_t(impl_->expert_fmt(fs));
            }
            impl_->b_gpu_route_out = impl_->make_shared(size_t(cfg.total_layer_slots) * sizeof(GpuRouteOut));
            impl_->warm_start_from_profile();
            impl_->load_flash_head_index(bundle_dir);

            reset_state();
            return true;
        } catch (const std::exception& e) {
            error_out = e.what();
            return false;
        }
    }
}

bool Engine::load_dflash(const std::string& dir, std::string& error_out) {
    auto& df = impl_->df;
    auto& cfg = impl_->cfg;
    @autoreleasepool {
        NSString* mpath = [@(dir.c_str()) stringByAppendingPathComponent:@"dflash2_manifest.json"];
        NSData* md = [NSData dataWithContentsOfFile:mpath];
        if (!md) { error_out = "Cannot read dflash2_manifest.json in " + dir; return false; }
        NSDictionary* man = [NSJSONSerialization JSONObjectWithData:md options:0 error:nil];
        if (![man[@"format"] isEqual:@"dflash2-v1"]) { error_out = "Unknown draft format (want dflash2-v1)"; return false; }
        NSDictionary* c = man[@"config"];
        NSDictionary* tens = man[@"tensors"];
        auto ci = [&](NSString* k) { return [c[k] intValue]; };
        df.L = ci(@"num_hidden_layers"); df.H = ci(@"hidden_size"); df.I = ci(@"intermediate_size");
        df.nh = ci(@"num_attention_heads"); df.nkv = ci(@"num_key_value_heads"); df.hd = ci(@"head_dim");
        df.B = ci(@"block_size"); df.ksz = ci(@"conv_kernel_size"); df.gsz = std::max(1, ci(@"conv_group_size"));
        df.G = df.H / df.gsz; df.rank = ci(@"selector_rank"); df.topk = ci(@"selector_top_k");
        df.mask_id = ci(@"mask_token_id"); df.vocab = cfg.vocab_size;
        df.eps = [c[@"rms_norm_eps"] floatValue]; df.theta = [c[@"rope_theta"] floatValue];
        df.out_mult = [c[@"output_multiplier"] floatValue];
        df.softcap = [c[@"final_logit_softcapping"] isKindOfClass:[NSNumber class]] ? [c[@"final_logit_softcapping"] floatValue] : 0.0f;
        df.v_scale = [c[@"attention_value_scale"] isKindOfClass:[NSNumber class]] ? [c[@"attention_value_scale"] floatValue] : 0.0f;
        df.causal = [c[@"is_causal"] boolValue];
        df.taps.clear(); df.windows.clear();
        for (NSNumber* n in c[@"target_layer_ids"]) df.taps.push_back(n.intValue);
        for (NSNumber* n in c[@"layer_windows"]) df.windows.push_back(n.intValue);
        df.ntaps = int(df.taps.size());
        df.target_hidden = cfg.hidden_size;
        if (df.topk <= 0) df.topk = 1;
        if (int(df.windows.size()) != df.L) df.windows.assign(size_t(df.L), 0);
        NSString* tm = man[@"tap_mode"] ?: @"auto";
        df.tap_residual = [tm isEqual:@"residual"] || ([tm isEqual:@"auto"] && !cfg.use_hyper_connections);
        if (!df.causal) { error_out = "Bidirectional DFlash blocks are not supported (is_causal=false)"; return false; }
        if (df.hd > 256 || df.topk > 32 || df.B > 64 || df.B < 2) { error_out = "DFlash2 shape out of range"; return false; }
        if (df.H != cfg.hidden_size) { error_out = "Draft hidden_size differs from the target's (shared embed/lm_head)"; return false; }
        df.chunks = (df.vocab + 4095) / 4096;
        if (df.chunks * df.topk > 4096) { error_out = "Vocabulary too large for two-pass top-k"; return false; }
        for (int L : df.taps) {
            if (L < 0 || L + 1 >= cfg.num_layers) { error_out = "Tap layer out of range: " + std::to_string(L); return false; }
        }

        NSString* bpath = [@(dir.c_str()) stringByAppendingPathComponent:(man[@"file"] ?: @"dflash2.bin")];
        int fd = open(bpath.UTF8String, O_RDONLY);
        if (fd < 0) { error_out = "Cannot open dflash2.bin"; return false; }
        const uint64_t dense = [man[@"dense_bytes"] unsignedLongLongValue];
        const uint64_t mmo = [man[@"mmap_offset"] unsignedLongLongValue];
        const uint64_t total = [man[@"total_bytes"] unsignedLongLongValue];
        df.wbuf = impl_->make_shared(size_t(dense));
        if (!pread_all(fd, [df.wbuf contents], size_t(dense), 0)) { close(fd); error_out = "Short read on dflash2.bin"; return false; }
        if (total > mmo) {
            df.map_len = size_t(total - mmo);
            df.map = mmap(nullptr, df.map_len, PROT_READ, MAP_SHARED, fd, off_t(mmo));
            if (df.map == MAP_FAILED) { df.map = nullptr; close(fd); error_out = "mmap of draft codebooks failed"; return false; }
        }
        close(fd);

        bool ok = true;
        std::string missing;
        auto off = [&](const std::string& name) -> uint64_t {
            NSDictionary* t = tens[@(name.c_str())];
            if (!t) { ok = false; missing = name; return 0; }
            return [t[@"offset"] unsignedLongLongValue];
        };
        auto qp = [&](const std::string& base, int out_dim, int in_dim) {
            QProj p;
            p.buf = df.wbuf; p.out_dim = uint32_t(out_dim); p.in_dim = uint32_t(in_dim);
            NSDictionary* t = tens[@((base + ".weight").c_str())];
            if (!t) { ok = false; missing = base + ".weight"; return p; }
            p.w.offset = [t[@"offset"] unsignedLongLongValue];
            if ([t[@"dtype"] isEqual:@"U32"]) {
                p.bits = [t[@"bits"] unsignedIntValue]; p.group_size = [t[@"group_size"] unsignedIntValue];
                p.w.bits = p.bits; p.w.group_size = p.group_size;
                p.s.offset = off(base + ".scales"); p.b.offset = off(base + ".biases");
                p.is_bf16 = false;
            } else {
                p.is_bf16 = true; p.bits = 16;
            }
            return p;
        };
        const int qd = df.nh * df.hd, kvd = df.nkv * df.hd, cproj = 2 * df.ksz * df.G;
        df.layers.assign(size_t(df.L), DfLayer{});
        for (int l = 0; l < df.L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            DfLayer& dl = df.layers[size_t(l)];
            dl.q = qp(p + "self_attn.q_proj", qd, df.H);
            dl.k = qp(p + "self_attn.k_proj", kvd, df.H);
            dl.v = qp(p + "self_attn.v_proj", kvd, df.H);
            dl.o = qp(p + "self_attn.o_proj", df.H, qd);
            dl.gate = qp(p + "mlp.gate_proj", df.I, df.H);
            dl.up = qp(p + "mlp.up_proj", df.I, df.H);
            dl.down = qp(p + "mlp.down_proj", df.H, df.I);
            dl.in_norm = off(p + "input_layernorm.weight");
            dl.post_norm = off(p + "post_attention_layernorm.weight");
            dl.q_norm = off(p + "self_attn.q_norm.weight");
            dl.k_norm = off(p + "self_attn.k_norm.weight");
            if (df.ksz > 0) {
                dl.aconv = qp(p + "attention_conv.kernel_projection", cproj, df.H);
                dl.mconv = qp(p + "mlp_conv.kernel_projection", cproj, df.H);
                dl.abase = off(p + "attention_conv.base_kernel");
                dl.mbase = off(p + "mlp_conv.base_kernel");
            }
        }
        df.fc = qp("fc", df.H, df.ntaps * df.target_hidden);
        df.hidden_norm = off("hidden_norm.weight");
        df.final_norm = off("norm.weight");
        if (df.rank > 0) {
            df.hid_proj = qp("candidate_selector.hidden_projection", df.rank, df.H);
            NSDictionary* pc = tens[@"candidate_selector.predecessor_codebook"];
            NSDictionary* sc = tens[@"candidate_selector.successor_codebook"];
            if (!pc || !sc || !df.map) { error_out = "Selector codebooks missing"; return false; }
            df.pred_cb = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(df.map) + ([pc[@"offset"] unsignedLongLongValue] - mmo));
            df.succ_cb = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(df.map) + ([sc[@"offset"] unsignedLongLongValue] - mmo));
        }
        if (!ok) { error_out = "Draft tensor missing: " + missing; return false; }

        int maxw = 0;
        for (int w : df.windows) maxw = std::max(maxw, w);
        bool any_full = false;
        for (int w : df.windows) any_full |= (w == 0);
        df.ring = (any_full || maxw == 0) ? (impl_->max_seq + df.B) : std::min(maxw + df.B, impl_->max_seq + df.B);
        const size_t maxT = size_t(kMaxPrefillT);
        const size_t B = size_t(df.B), H = size_t(df.H);
        df.kring.clear(); df.vring.clear();
        for (int l = 0; l < df.L; ++l) {
            df.kring.push_back(impl_->make_shared(size_t(df.ring) * size_t(kvd) * 4));
            df.vring.push_back(impl_->make_shared(size_t(df.ring) * size_t(kvd) * 4));
        }
        df.taps_buf = impl_->make_shared(maxT * size_t(df.ntaps) * size_t(df.target_hidden) * 4);
        df.ctx = impl_->make_shared(maxT * H * 4);
        df.ktmp = impl_->make_shared(maxT * size_t(kvd) * 4);
        df.vtmp = impl_->make_shared(maxT * size_t(kvd) * 4);
        for (id<MTLBuffer> __strong* b : {&df.r, &df.h, &df.h2, &df.a, &df.a2, &df.y}) *b = impl_->make_shared(B * H * 4);
        df.q = impl_->make_shared(B * size_t(qd) * 4);
        df.att = impl_->make_shared(B * size_t(qd) * 4);
        df.k = impl_->make_shared(B * size_t(kvd) * 4);
        df.v = impl_->make_shared(B * size_t(kvd) * 4);
        df.coef = impl_->make_shared(B * size_t(std::max(cproj, 1)) * 4);
        df.coef2 = impl_->make_shared(B * size_t(std::max(cproj, 1)) * 4);
        df.gate = impl_->make_shared(B * size_t(df.I) * 4);
        df.up = impl_->make_shared(B * size_t(df.I) * 4);
        df.act = impl_->make_shared(B * size_t(df.I) * 4);
        df.logits = impl_->make_shared(B * size_t(df.vocab) * 4);
        df.tk_v1 = impl_->make_shared(B * size_t(df.chunks) * size_t(df.topk) * 4);
        df.tk_i1 = impl_->make_shared(B * size_t(df.chunks) * size_t(df.topk) * 4);
        df.tk_v2 = impl_->make_shared(B * size_t(df.topk) * 4);
        df.tk_i2 = impl_->make_shared(B * size_t(df.topk) * 4);
        df.g = impl_->make_shared(B * size_t(std::max(df.rank, 1)) * 4);
        df.mask_embed.assign(H, 0.0f);
        impl_->load_embed_vec(df.mask_id, df.mask_embed.data());
        for (auto& lw : impl_->layers) lw.df_tap = -1;
        for (int i = 0; i < df.ntaps; ++i) impl_->layers[size_t(df.taps[size_t(i)] + 1)].df_tap = i;
        if (const char* dp = getenv("UNDERTOW_DFLASH_DUMP")) df.dump = fopen(dp, "wb");
        df.on = true;
    }
    return true;
}

bool Engine::has_dflash() const { return impl_->df.on; }
int Engine::dflash_block_size() const { return impl_->df.on ? impl_->df.B : 0; }
double Engine::dflash_resident_mib() const {
    return impl_->df.on ? double([impl_->df.wbuf length]) / 1048576.0 : 0.0;
}

int Engine::load_lora(const std::string& lora_path, std::string& error_out, float scale_override) {
    @autoreleasepool {
        if (!impl_->resident_buf) { error_out = "Engine not loaded"; return -1; }
        NSFileManager* fm = [NSFileManager defaultManager];
        BOOL is_dir = NO;
        if (![fm fileExistsAtPath:@(lora_path.c_str()) isDirectory:&is_dir]) {
            error_out = "LoRA path not found: " + lora_path;
            return -1;
        }

        std::string st_path = lora_path;
        float lora_scale = 1.0f;
        if (is_dir) {
            NSString* dir = @(lora_path.c_str());
            NSString* cfg_path = [dir stringByAppendingPathComponent:@"adapter_config.json"];
            if ([fm fileExistsAtPath:cfg_path]) {
                NSData* cdata = [NSData dataWithContentsOfFile:cfg_path];
                NSDictionary* cfg = cdata ? [NSJSONSerialization JSONObjectWithData:cdata options:0 error:nil] : nil;
                if ([cfg isKindOfClass:[NSDictionary class]]) {
                    if (NSDictionary* lp = cfg[@"lora_parameters"]) {
                        if (lp[@"scale"]) lora_scale = [lp[@"scale"] floatValue];
                        else if (lp[@"alpha"] && lp[@"rank"] && [lp[@"rank"] floatValue] > 0)
                            lora_scale = [lp[@"alpha"] floatValue] / [lp[@"rank"] floatValue];
                    } else if (cfg[@"lora_alpha"] && cfg[@"r"] && [cfg[@"r"] floatValue] > 0) {
                        lora_scale = [cfg[@"lora_alpha"] floatValue] / [cfg[@"r"] floatValue];
                    }
                }
            }
            NSString* cand1 = [dir stringByAppendingPathComponent:@"adapters.safetensors"];
            NSString* cand2 = [dir stringByAppendingPathComponent:@"adapter_model.safetensors"];
            if ([fm fileExistsAtPath:cand1]) st_path = cand1.UTF8String;
            else if ([fm fileExistsAtPath:cand2]) st_path = cand2.UTF8String;
            else { error_out = "No adapters.safetensors or adapter_model.safetensors in " + lora_path; return -1; }
        }
        if (scale_override != 0.0f) lora_scale = scale_override;

        FILE* fp = fopen(st_path.c_str(), "rb");
        if (!fp) { error_out = "Cannot open safetensors: " + st_path; return -1; }
        uint64_t hdr_len = 0;
        if (fread(&hdr_len, 8, 1, fp) != 1 || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            fclose(fp); error_out = "Invalid safetensors header"; return -1;
        }
        std::vector<char> hdr_buf(static_cast<size_t>(hdr_len));
        if (fread(hdr_buf.data(), 1, size_t(hdr_len), fp) != size_t(hdr_len)) {
            fclose(fp); error_out = "Truncated safetensors header"; return -1;
        }
        const uint64_t data_base = 8ULL + hdr_len;
        NSError* jerr = nil;
        NSDictionary* hdr = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:hdr_buf.data() length:hdr_buf.size()]
                                                            options:0 error:&jerr];
        if (![hdr isKindOfClass:[NSDictionary class]]) {
            fclose(fp); error_out = "Invalid safetensors JSON"; return -1;
        }

        struct StEntry { std::string dtype; int64_t d0 = 0, d1 = 0; uint64_t off0 = 0, off1 = 0; };
        struct PairEntry { StEntry a, b; bool has_a = false, has_b = false; };
        std::unordered_map<std::string, PairEntry> pairs;

        auto strip_suffix = [](const std::string& s, const char* suf, std::string& out) -> bool {
            size_t sl = strlen(suf);
            if (s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0) {
                out = s.substr(0, s.size() - sl);
                return true;
            }
            return false;
        };

        for (NSString* k in hdr) {
            if ([k isEqualToString:@"__metadata__"]) continue;
            NSDictionary* rec = hdr[k];
            if (![rec isKindOfClass:[NSDictionary class]]) continue;
            NSArray* sh = rec[@"shape"];
            NSArray* offs = rec[@"data_offsets"];
            if (!sh || [sh count] != 2 || !offs || [offs count] != 2) continue;
            StEntry e;
            e.dtype = [rec[@"dtype"] UTF8String];
            e.d0 = [sh[0] longLongValue];
            e.d1 = [sh[1] longLongValue];
            e.off0 = [offs[0] unsignedLongLongValue];
            e.off1 = [offs[1] unsignedLongLongValue];

            std::string ks = k.UTF8String, base;
            if (strip_suffix(ks, ".lora_a", base) || strip_suffix(ks, ".lora_A.weight", base) || strip_suffix(ks, ".lora_a.weight", base)) {
                pairs[base].a = e; pairs[base].has_a = true;
            } else if (strip_suffix(ks, ".lora_b", base) || strip_suffix(ks, ".lora_B.weight", base) || strip_suffix(ks, ".lora_b.weight", base)) {
                pairs[base].b = e; pairs[base].has_b = true;
            }
        }

        auto load_st_f32 = [&](const StEntry& e, std::vector<float>& out) -> bool {
            size_t n = size_t(e.d0 * e.d1);
            size_t nb = size_t(e.off1 - e.off0);
            std::vector<uint8_t> raw(nb);
            if (fseeko(fp, off_t(data_base + e.off0), SEEK_SET) != 0 || fread(raw.data(), 1, nb, fp) != nb) return false;
            out.resize(n);
            if (e.dtype == "F32" && nb == n * 4) {
                std::memcpy(out.data(), raw.data(), nb);
            } else if (e.dtype == "BF16" && nb == n * 2) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(p[i]);
            } else if (e.dtype == "F16" && nb == n * 2) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_host(p[i]);
            } else {
                return false;
            }
            return true;
        };

        auto resolve_base = [&](const std::string& raw_base) -> std::string {
            std::vector<std::string> cands = {raw_base};
            std::string trimmed = raw_base;
            if (trimmed.rfind("base_model.model.", 0) == 0) trimmed = trimmed.substr(17);
            cands.push_back(trimmed);
            if (trimmed.rfind("model.", 0) == 0) cands.push_back("language_model." + trimmed);
            cands.push_back("language_model.model." + trimmed);
            for (const auto& c : cands) {
                if (impl_->locs.count(c + ".weight") && impl_->locs.count(c + ".scales") && impl_->locs.count(c + ".biases"))
                    return c;
            }
            return "";
        };

        uint8_t* res_ptr = static_cast<uint8_t*>([impl_->resident_buf contents]);
        int merged = 0;

        for (const auto& kv : pairs) {
            if (!kv.second.has_a || !kv.second.has_b) continue;
            std::string target = resolve_base(kv.first);
            if (target.empty()) continue;

            const TensorLoc& wl = impl_->locs[target + ".weight"];
            const TensorLoc& sl = impl_->locs[target + ".scales"];
            const TensorLoc& bl = impl_->locs[target + ".biases"];
            if (wl.shape.size() != 2 || sl.shape.size() != 2) continue;
            const uint32_t bits = wl.bits;
            const uint32_t gs = wl.group_size;
            if ((bits != 4u && bits != 6u && bits != 8u) || (gs != 32u && gs != 64u && gs != 128u)) continue;

            const uint32_t out_dim = uint32_t(sl.shape[0]);
            const uint32_t ng = uint32_t(sl.shape[1]);
            const uint32_t in_dim = ng * gs;

            std::vector<float> raw_a, raw_b;
            if (!load_st_f32(kv.second.a, raw_a) || !load_st_f32(kv.second.b, raw_b)) continue;

            // Auto-orient A -> [rank, in_dim] and B -> [out_dim, rank] (handles both MLX and PEFT layouts!)
            uint32_t rank = 0;
            bool a_trans = false, b_trans = false;
            if (kv.second.a.d1 == in_dim && kv.second.b.d0 == out_dim && kv.second.a.d0 == kv.second.b.d1) {
                rank = uint32_t(kv.second.a.d0); a_trans = false; b_trans = false; // PEFT: A[r, in], B[out, r]
            } else if (kv.second.a.d0 == in_dim && kv.second.b.d1 == out_dim && kv.second.a.d1 == kv.second.b.d0) {
                rank = uint32_t(kv.second.a.d1); a_trans = true; b_trans = true;   // MLX: A[in, r], B[r, out]
            } else if (kv.second.a.d0 == in_dim && kv.second.b.d0 == out_dim && kv.second.a.d1 == kv.second.b.d1) {
                rank = uint32_t(kv.second.a.d1); a_trans = true; b_trans = false;
            } else if (kv.second.a.d1 == in_dim && kv.second.b.d1 == out_dim && kv.second.a.d0 == kv.second.b.d0) {
                rank = uint32_t(kv.second.a.d0); a_trans = false; b_trans = true;
            } else {
                continue;
            }
            if (rank == 0) continue;

            std::vector<float> A(size_t(rank) * in_dim);
            for (uint32_t k = 0; k < rank; ++k) {
                for (uint32_t c = 0; c < in_dim; ++c) {
                    A[size_t(k) * in_dim + c] = a_trans ? raw_a[size_t(c) * rank + k] : raw_a[size_t(k) * in_dim + c];
                }
            }
            std::vector<float> row_f(in_dim);
            std::vector<uint32_t> qvals(in_dim);
            uint16_t* sc_all = reinterpret_cast<uint16_t*>(res_ptr + sl.offset);
            uint16_t* bi_all = reinterpret_cast<uint16_t*>(res_ptr + bl.offset);
            const float qmax = float((1u << bits) - 1u);

            for (uint32_t r = 0; r < out_dim; ++r) {
                uint16_t* sc_r = sc_all + size_t(r) * ng;
                uint16_t* bi_r = bi_all + size_t(r) * ng;

                // 2. Check if row r has any non-zero LoRA contribution before touching resident weights
                bool row_nonzero = false;
                for (uint32_t k = 0; k < rank; ++k) {
                    float brk = lora_scale * (b_trans ? raw_b[size_t(k) * out_dim + r] : raw_b[size_t(r) * rank + k]);
                    if (brk != 0.0f) { row_nonzero = true; break; }
                }
                if (!row_nonzero) continue;

                // 3. Dequantize row r
                if (bits == 4u) {
                    const uint8_t* wr = res_ptr + wl.offset + size_t(r) * (in_dim / 2);
                    for (uint32_t g = 0; g < ng; ++g) {
                        float sc = bf16_to_f32_host(sc_r[g]), bi = bf16_to_f32_host(bi_r[g]);
                        uint32_t base = g * gs;
                        for (uint32_t j = 0; j < gs; j += 2) {
                            uint8_t byte = wr[(base + j) >> 1];
                            row_f[base + j]     = float(byte & 0x0Fu) * sc + bi;
                            row_f[base + j + 1] = float(byte >> 4)    * sc + bi;
                        }
                    }
                } else if (bits == 8u) {
                    const uint8_t* wr = res_ptr + wl.offset + size_t(r) * in_dim;
                    for (uint32_t g = 0; g < ng; ++g) {
                        float sc = bf16_to_f32_host(sc_r[g]), bi = bf16_to_f32_host(bi_r[g]);
                        uint32_t base = g * gs;
                        for (uint32_t j = 0; j < gs; ++j) row_f[base + j] = float(wr[base + j]) * sc + bi;
                    }
                } else { // bits == 6
                    const uint32_t u32_row = (in_dim * 3u) >> 4;
                    const uint32_t* wr = reinterpret_cast<const uint32_t*>(res_ptr + wl.offset) + size_t(r) * u32_row;
                    for (uint32_t g = 0; g < ng; ++g) {
                        float sc = bf16_to_f32_host(sc_r[g]), bi = bf16_to_f32_host(bi_r[g]);
                        uint32_t base = g * gs;
                        for (uint32_t blk = 0; blk < gs; blk += 16) {
                            uint32_t uoff = ((base + blk) * 3u) >> 4;
                            uint32_t u0 = wr[uoff], u1 = wr[uoff + 1], u2 = wr[uoff + 2];
                            uint32_t q16[16] = {
                                u0 & 0x3Fu, (u0 >> 6) & 0x3Fu, (u0 >> 12) & 0x3Fu, (u0 >> 18) & 0x3Fu,
                                (u0 >> 24) & 0x3Fu, ((u0 >> 30) | (u1 << 2)) & 0x3Fu, (u1 >> 4) & 0x3Fu, (u1 >> 10) & 0x3Fu,
                                (u1 >> 16) & 0x3Fu, (u1 >> 22) & 0x3Fu, ((u1 >> 28) | (u2 << 4)) & 0x3Fu, (u2 >> 2) & 0x3Fu,
                                (u2 >> 8) & 0x3Fu, (u2 >> 14) & 0x3Fu, (u2 >> 20) & 0x3Fu, (u2 >> 26) & 0x3Fu
                            };
                            for (uint32_t j = 0; j < 16; ++j) row_f[base + blk + j] = float(q16[j]) * sc + bi;
                        }
                    }
                }

                // 4. Add lora_scale * (B[r, :] @ A[:, :])
                for (uint32_t k = 0; k < rank; ++k) {
                    float brk = lora_scale * (b_trans ? raw_b[size_t(k) * out_dim + r] : raw_b[size_t(r) * rank + k]);
                    if (brk == 0.0f) continue;
                    const float* ak = A.data() + size_t(k) * in_dim;
                    for (uint32_t c = 0; c < in_dim; ++c) row_f[c] += brk * ak[c];
                }

                // 3. Re-quantize group-by-group back into resident_buf (MLX affine format)
                for (uint32_t g = 0; g < ng; ++g) {
                    uint32_t base = g * gs;
                    float mn = row_f[base], mx = row_f[base];
                    for (uint32_t j = 1; j < gs; ++j) {
                        mn = std::min(mn, row_f[base + j]);
                        mx = std::max(mx, row_f[base + j]);
                    }
                    float sc_f = (mx > mn) ? ((mx - mn) / qmax) : 1.0f;
                    uint16_t sc_b = f32_to_bf16_host(sc_f);
                    uint16_t bi_b = f32_to_bf16_host(mn);
                    sc_r[g] = sc_b;
                    bi_r[g] = bi_b;
                    float sc_q = bf16_to_f32_host(sc_b);
                    float bi_q = bf16_to_f32_host(bi_b);
                    float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
                    for (uint32_t j = 0; j < gs; ++j) {
                        float qf = std::round((row_f[base + j] - bi_q) * inv_sc);
                        qf = std::max(0.0f, std::min(qmax, qf));
                        qvals[base + j] = uint32_t(qf);
                    }
                }

                if (bits == 4u) {
                    uint8_t* wr = res_ptr + wl.offset + size_t(r) * (in_dim / 2);
                    for (uint32_t c = 0; c < in_dim; c += 2) {
                        wr[c >> 1] = uint8_t((qvals[c] & 0x0Fu) | ((qvals[c + 1] & 0x0Fu) << 4));
                    }
                } else if (bits == 8u) {
                    uint8_t* wr = res_ptr + wl.offset + size_t(r) * in_dim;
                    for (uint32_t c = 0; c < in_dim; ++c) wr[c] = uint8_t(qvals[c] & 0xFFu);
                } else { // bits == 6
                    const uint32_t u32_row = (in_dim * 3u) >> 4;
                    uint32_t* wr = reinterpret_cast<uint32_t*>(res_ptr + wl.offset) + size_t(r) * u32_row;
                    for (uint32_t c = 0; c < in_dim; c += 16) {
                        const uint32_t* q = qvals.data() + c;
                        uint32_t uoff = (c * 3u) >> 4;
                        wr[uoff]     = q[0] | (q[1] << 6) | (q[2] << 12) | (q[3] << 18) | (q[4] << 24) | ((q[5] & 3u) << 30);
                        wr[uoff + 1] = (q[5] >> 2) | (q[6] << 4) | (q[7] << 10) | (q[8] << 16) | (q[9] << 22) | ((q[10] & 15u) << 28);
                        wr[uoff + 2] = (q[10] >> 4) | (q[11] << 2) | (q[12] << 8) | (q[13] << 14) | (q[14] << 20) | (q[15] << 26);
                    }
                }
            }
            merged++;
        }
        fclose(fp);
        return merged;
    }
}

void Engine::reset_state() {
    impl_->pos = 0;
    impl_->mtp_pos = 0;
    impl_->cur_bank = 0;
    impl_->ple_hist = {int64_t(impl_->eos_id), int64_t(impl_->eos_id)};
    impl_->tok_history.clear();
    for (int bank = 0; bank < 2; ++bank) {
        if (impl_->ple_conv_state[bank]) std::memset([impl_->ple_conv_state[bank] contents], 0, [impl_->ple_conv_state[bank] length]);
        for (auto b : impl_->gdn_conv_states[bank]) std::memset([b contents], 0, [b length]);
        for (auto b : impl_->gdn_states[bank]) std::memset([b contents], 0, [b length]);
    }
    for (auto b : impl_->k_caches) std::memset([b contents], 0, [b length]);
    for (auto b : impl_->v_caches) std::memset([b contents], 0, [b length]);
    for (auto b : impl_->k_scales) std::memset([b contents], 0, [b length]);
    for (auto b : impl_->v_scales) std::memset([b contents], 0, [b length]);
    if (impl_->mtp_k_cache) std::memset([impl_->mtp_k_cache contents], 0, [impl_->mtp_k_cache length]);
    if (impl_->mtp_v_cache) std::memset([impl_->mtp_v_cache contents], 0, [impl_->mtp_v_cache length]);
    if (impl_->mtp_k_scale) std::memset([impl_->mtp_k_scale contents], 0, [impl_->mtp_k_scale length]);
    if (impl_->mtp_v_scale) std::memset([impl_->mtp_v_scale contents], 0, [impl_->mtp_v_scale length]);
    impl_->reset_draft_vocab();
}

int32_t Engine::step(int32_t token_id, bool compute_logits, StepCheckpoints* ckpts, StepTiming* timing) {
    if (timing) *timing = StepTiming{};
    if (impl_->pos + 1 >= impl_->max_seq) return impl_->eos_id;
    int32_t out_am[4] = {-1, -1, -1, -1};
    impl_->ensure_knobs(false);
    const double t0 = now_ms();
    impl_->forward_40(&token_id, 1, compute_logits, ckpts, timing, out_am);
    if (compute_logits) impl_->tuner.record(1, now_ms() - t0);
    impl_->pos += 1;
    impl_->ple_hist[0] = impl_->ple_hist[1];
    impl_->ple_hist[1] = int64_t(token_id);
    impl_->tok_history.push_back(token_id);
    return out_am[0];
}

int32_t Engine::prefill_and_draft(const std::vector<int32_t>& prompt_ids,
                                  int32_t& out_draft,
                                  StepTiming* timing) {
    int32_t drafts[3] = {-1, -1, -1};
    int nd = 0;
    int32_t first = prefill_and_draft_n(prompt_ids, drafts, nd, 1, timing);
    out_draft = (nd > 0) ? drafts[0] : -1;
    return first;
}

int32_t Engine::prefill_and_spec(const std::vector<int32_t>& prompt_ids,
                                 int32_t out_drafts[7],
                                 int& out_num_drafts,
                                 int max_drafts,
                                 StepTiming* timing) {
    for (int i = 0; i < 7; ++i) out_drafts[i] = -1;
    out_num_drafts = 0;
    const bool use_df = impl_->df.on;
    if (max_drafts <= 0) {
        if (use_df) max_drafts = std::min(impl_->df.B - 1, kMaxSpecDrafts);
        else { impl_->ensure_knobs(true); max_drafts = impl_->tuner.value(impl_->knob_drafts); }
    }
    if (prompt_ids.empty()) return -1;
    if (timing) *timing = StepTiming{};
    const size_t N = prompt_ids.size();
    impl_->update_draft_vocab_from_tokens(prompt_ids.data(), N);
    int32_t first_tok = -1;
    double mtp_ms = 0.0;

    size_t i = impl_->spec_pf_start;
    if (i == 0 && !use_df && impl_->try_restore_prefix_snapshot(prompt_ids)) {  // the drafter needs every prompt row's taps
        i = impl_->prefix_snap.tokens.size();
        if (impl_->mtp.enabled && !impl_->prefix_snap.last_hidden.empty()) {
            float dummy_c = 0.0f;
            int32_t bridge_tok = prompt_ids[i];
            impl_->run_mtp(impl_->prefix_snap.last_hidden.data(), &bridge_tok, 1,
                           /*advance_pos=*/true, /*pos_offset=*/0, /*compute_draft=*/false, dummy_c, mtp_ms);
        }
    }

    const bool want_save_snap = impl_->prefix_cache_enabled && (i == 0) && (impl_->pos == 0) && (N >= 32);
    const size_t snap_boundary = want_save_snap ? (N - 1) : 0;

    const int max_pf_for_tk = std::min(kMaxPrefillT, kMaxPrefillPairs / std::max(1, impl_->cfg.top_k));
    const size_t pf_chunk = size_t(std::max(kMaxT, std::min(max_pf_for_tk, impl_->prefill_chunk_t)));
    const size_t hcw = size_t(impl_->cfg.hc_width);
    while (i < N) {
        size_t target_end = (want_save_snap && i < snap_boundary) ? snap_boundary : N;
        int C = int(std::min<size_t>(pf_chunk, target_end - i));
        int avail = impl_->max_seq - impl_->pos - 1;
        if (avail <= 0) break;
        if (C > avail) C = avail;
        bool at_snap = (want_save_snap && i + size_t(C) == snap_boundary);
        bool last_chunk = (i + size_t(C) == N);

        int32_t chunk[kMaxPrefillT] = {};
        for (int b = 0; b < C; ++b) chunk[b] = prompt_ids[i + size_t(b)];
        const int chunk_pos0 = impl_->pos;

        if (C > kMaxT) {
            int32_t last_am = -1;
            impl_->forward_40_prefill(chunk, C, last_chunk, timing, &last_am);
            if (last_chunk) first_tok = last_am;
        } else {
            int32_t am[4] = {-1, -1, -1, -1};
            impl_->forward_40(chunk, C, last_chunk, nullptr, timing, am);
            impl_->commit_state_tn(C, C, chunk);
            if (last_chunk) first_tok = am[C - 1];
        }
        if (use_df) impl_->df_step(C, chunk_pos0, 0, 0, false, 0, nullptr, timing);

        if (at_snap) {
            std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], size_t(C) * hcw * sizeof(float));
            const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
            if (impl_->mtp.enabled && C > 1) {
                int32_t mtp_next[kMaxPrefillT] = {};
                for (int b = 0; b < C - 1; ++b) mtp_next[b] = prompt_ids[i + size_t(b) + 1];
                impl_->run_mtp_prefill(sh, mtp_next, C - 1, mtp_ms);
            }
            const float* last_h = sh + size_t(C - 1) * hcw;
            std::vector<int32_t> pfx(prompt_ids.begin(), prompt_ids.begin() + snap_boundary);
            impl_->save_prefix_snapshot(pfx, last_h);
            if (impl_->mtp.enabled) {
                float dummy_c = 0.0f;
                int32_t bridge_tok = prompt_ids[snap_boundary];
                impl_->run_mtp(last_h, &bridge_tok, 1, /*advance_pos=*/true, /*pos_offset=*/0, /*compute_draft=*/false, dummy_c, mtp_ms);
            }
        } else if (impl_->mtp.enabled) {
            std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], size_t(C) * hcw * sizeof(float));
            const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
            int32_t mtp_next[kMaxPrefillT] = {};
            for (int b = 0; b < C - 1; ++b) mtp_next[b] = prompt_ids[i + size_t(b) + 1];
            mtp_next[C - 1] = last_chunk ? first_tok : prompt_ids[i + size_t(C)];
            if (C > kMaxT) {
                if (last_chunk) {
                    if (C > 1) impl_->run_mtp_prefill(sh, mtp_next, C - 1, mtp_ms);
                    float conf0 = 0.0f;
                    int32_t d0 = impl_->run_mtp(sh + size_t(C - 1) * hcw, &first_tok, 1,
                                                /*advance_pos=*/true, /*pos_offset=*/0, /*compute_draft=*/true, conf0, mtp_ms);
                    if (d0 >= 0) impl_->extend_drafts(first_tok, d0, conf0, max_drafts, out_drafts, out_num_drafts, mtp_ms);
                } else {
                    impl_->run_mtp_prefill(sh, mtp_next, C, mtp_ms);
                }
            } else {
                float conf0 = 0.0f;
                int32_t d0 = impl_->run_mtp(sh, mtp_next, C, /*advance_pos=*/true, /*pos_offset=*/0, last_chunk, conf0, mtp_ms);
                if (last_chunk && d0 >= 0) {
                    impl_->extend_drafts(first_tok, d0, conf0, max_drafts, out_drafts, out_num_drafts, mtp_ms);
                }
            }
        } else if (last_chunk && first_tok >= 0 && max_drafts > 0) {
            // Generalized Zero-RAM Prompt/History N-Gram drafting even on models with NO MTP head!
            int32_t tail[5] = {};
            int tl = 0;
            const int hlen = int(impl_->tok_history.size());
            for (int k = std::max(0, hlen - 4); k < hlen; ++k) tail[tl++] = impl_->tok_history[size_t(k)];
            tail[tl++] = first_tok;
            impl_->match_ngram_drafts(tail, tl, std::min(max_drafts, kMaxSpecDrafts), out_drafts, out_num_drafts, /*min_gram=*/4);
        }
        i += size_t(C);
        if (impl_->spec_pf_hook) impl_->spec_pf_hook(i);
    }
    if (use_df) {
        for (int k = 0; k < 7; ++k) out_drafts[k] = -1;
        out_num_drafts = 0;
        const bool stop = first_tok < 0 || first_tok == impl_->eos_id || (impl_->cfg.im_end_id >= 0 && first_tok == impl_->cfg.im_end_id);
        if (!stop && max_drafts > 0 && impl_->pos + 2 < impl_->max_seq) {
            int32_t d[64] = {};
            int n = impl_->df_step(0, 0, first_tok, impl_->pos, true, std::min(max_drafts, kMaxSpecDrafts), d, timing);
            for (int k = 0; k < n; ++k) out_drafts[k] = d[k];
            out_num_drafts = n;
        }
    }
    if (timing) {
        timing->mtp_ms += mtp_ms;
        timing->total_ms += mtp_ms;
    }
    return first_tok;
}

int32_t Engine::prefill_and_draft_n(const std::vector<int32_t>& prompt_ids,
                                    int32_t out_drafts[3],
                                    int& out_num_drafts,
                                    int max_drafts,
                                    StepTiming* timing) {
    int32_t d7[7] = {-1, -1, -1, -1, -1, -1, -1};
    int nd7 = 0;
    int cap = (max_drafts <= 0) ? max_drafts : std::min(max_drafts, 3);
    int32_t tok = prefill_and_spec(prompt_ids, d7, nd7, cap, timing);
    out_num_drafts = std::min(nd7, 3);
    for (int i = 0; i < 3; ++i) out_drafts[i] = (i < out_num_drafts) ? d7[i] : -1;
    return tok;
}

int Engine::step_mtp(int32_t cur_tok,
                     int32_t draft_tok,
                     int32_t& out_tok0,
                     int32_t& out_tok1,
                     int32_t& out_next_draft,
                     bool& out_accepted,
                     StepTiming* timing) {
    int32_t toks[4] = {-1, -1, -1, -1};
    int32_t next_d[3] = {-1, -1, -1};
    int next_nd = 0;
    int acc = 0;
    int emitted = step_mtp_n(cur_tok, &draft_tok, (draft_tok >= 0 ? 1 : 0), toks, next_d, next_nd, acc, 1, timing);
    out_tok0 = (emitted >= 1) ? toks[0] : -1;
    out_tok1 = (emitted >= 2) ? toks[1] : -1;
    out_next_draft = (next_nd >= 1) ? next_d[0] : -1;
    out_accepted = (acc >= 1);
    return emitted;
}

int Engine::step_spec_n(int32_t cur_tok,
                        const int32_t* drafts,
                        int num_drafts,
                        int32_t out_toks[8],
                        int32_t out_next_drafts[7],
                        int& out_next_num_drafts,
                        int& out_accepted_drafts,
                        int max_drafts,
                        StepTiming* timing) {
    if (timing) *timing = StepTiming{};
    const bool use_df = impl_->df.on;
    const bool auto_drafts = max_drafts <= 0;
    impl_->ensure_knobs(auto_drafts && !use_df);
    if (auto_drafts) max_drafts = use_df ? std::min(impl_->df.B - 1, kMaxSpecDrafts) : impl_->tuner.value(impl_->knob_drafts);
    const double t_step0 = now_ms();
    const int pos_before = impl_->pos;
    for (int i = 0; i < kMaxSpecT; ++i) out_toks[i] = -1;
    for (int i = 0; i < kMaxSpecDrafts; ++i) out_next_drafts[i] = -1;
    out_next_num_drafts = 0;
    out_accepted_drafts = 0;

    int clamped_d = std::max(0, std::min(std::min(num_drafts, kMaxSpecDrafts), std::min(max_drafts, kMaxSpecDrafts)));
    while (clamped_d > 0 && impl_->pos + 1 + clamped_d >= impl_->max_seq) clamped_d--;

    const size_t hcw = size_t(impl_->cfg.hc_width);
    auto is_stop = [&](int32_t t) { return t == impl_->eos_id || (impl_->cfg.im_end_id >= 0 && t == impl_->cfg.im_end_id); };

    auto draft_ngram_only = [&](int32_t last_tok) {
        if (is_stop(last_tok) || max_drafts <= 0 || impl_->pos + 2 >= impl_->max_seq) return;
        int32_t tail[5] = {};
        int tl = 0;
        const int hlen = int(impl_->tok_history.size());
        for (int k = std::max(0, hlen - 4); k < hlen; ++k) tail[tl++] = impl_->tok_history[size_t(k)];
        tail[tl++] = last_tok;
        impl_->match_ngram_drafts(tail, tl, std::min(max_drafts, kMaxSpecDrafts), out_next_drafts, out_next_num_drafts, /*min_gram=*/4);
    };

    auto df_next = [&](int n_ctx, int32_t anchor, bool stop) {
        bool want = !stop && max_drafts > 0 && impl_->pos + 2 < impl_->max_seq;
        int32_t d[64] = {};
        int n = impl_->df_step(n_ctx, pos_before, anchor, impl_->pos, want, std::min(max_drafts, kMaxSpecDrafts), d, timing);
        for (int k = 0; k < n; ++k) out_next_drafts[k] = d[k];
        out_next_num_drafts = n;
    };

    if (!drafts || clamped_d <= 0) {
        out_toks[0] = step(cur_tok, true, nullptr, timing);
        if (out_toks[0] >= 0 && use_df) {
            df_next(1, out_toks[0], is_stop(out_toks[0]));
        } else if (out_toks[0] >= 0) {
            if (impl_->mtp.enabled) {
                std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], hcw * sizeof(float));
                const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
                double mtp_ms = 0.0;
                float conf0 = 0.0f;
                bool is_end = is_stop(out_toks[0]);
                bool want_draft = !is_end && (max_drafts > 0) && (impl_->pos + 2 < impl_->max_seq);
                int32_t d0 = impl_->run_mtp(sh, out_toks, 1, /*advance_pos=*/true, /*pos_offset=*/0, want_draft, conf0, mtp_ms);
                if (want_draft && d0 >= 0) {
                    impl_->extend_drafts(out_toks[0], d0, conf0, max_drafts, out_next_drafts, out_next_num_drafts, mtp_ms);
                }
                if (timing) { timing->mtp_ms += mtp_ms; timing->total_ms += mtp_ms; }
            } else {
                draft_ngram_only(out_toks[0]);
            }
        }
        impl_->tuner.record(1, now_ms() - t_step0);
        return 1;
    }

    int T = 1 + clamped_d; // 2..8
    int32_t in_toks[kMaxSpecT] = {};
    in_toks[0] = cur_tok;
    for (int k = 0; k < clamped_d; ++k) in_toks[1 + k] = drafts[k];

    int32_t am[kMaxSpecT] = {};
    for (int i = 0; i < kMaxSpecT; ++i) am[i] = -1;
    impl_->forward_40(in_toks, T, true, nullptr, timing, am);

    if (impl_->mtp.enabled) {
        std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], size_t(T) * hcw * sizeof(float));
    }

    int emitted = 0;
    int accepted_drafts = 0;
    bool hit_stop = false;
    for (int k = 0; k < clamped_d; ++k) {
        int32_t g = am[k];
        out_toks[emitted++] = g;
        if (g == drafts[k]) {
            accepted_drafts++;
            if (is_stop(g)) { hit_stop = true; break; }
        } else {
            if (is_stop(g)) hit_stop = true;
            break;
        }
    }
    if (!hit_stop && accepted_drafts == clamped_d) {
        int32_t bonus = am[clamped_d];
        out_toks[emitted++] = bonus;
        if (is_stop(bonus)) hit_stop = true;
    }

    out_accepted_drafts = accepted_drafts;

    // Commit exact GDN + PLE state for `emitted` input tokens (0-ns bank flip if emitted==T, else <0.4ms replay!)
    impl_->commit_state_tn(T, emitted, in_toks);
    impl_->update_draft_vocab_from_tokens(out_toks, size_t(emitted));

    double mtp_ms = 0.0;
    if (use_df) {
        df_next(emitted, out_toks[emitted - 1], hit_stop);
    } else if (impl_->mtp.enabled) {
        const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
        float conf0 = 0.0f;
        bool want_draft = !hit_stop && (max_drafts > 0) && (impl_->pos + 2 < impl_->max_seq);
        int32_t d0 = impl_->run_mtp(sh, out_toks, emitted, /*advance_pos=*/true, /*pos_offset=*/0, want_draft, conf0, mtp_ms);
        if (want_draft && d0 >= 0) {
            impl_->extend_drafts(out_toks[emitted - 1], d0, conf0, max_drafts, out_next_drafts, out_next_num_drafts, mtp_ms);
        }
        if (timing) {
            timing->mtp_ms += mtp_ms;
            timing->total_ms += mtp_ms;
        }
    } else if (!hit_stop) {
        draft_ngram_only(out_toks[emitted - 1]);
    }

    impl_->tuner.record(emitted, now_ms() - t_step0);
    return emitted;
}

int Engine::step_mtp_n(int32_t cur_tok,
                       const int32_t* drafts,
                       int num_drafts,
                       int32_t out_toks[4],
                       int32_t out_next_drafts[3],
                       int& out_next_num_drafts,
                       int& out_accepted_drafts,
                       int max_drafts,
                       StepTiming* timing) {
    int32_t t8[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t d7[7] = {-1, -1, -1, -1, -1, -1, -1};
    int nd7 = 0;
    int cap = (max_drafts <= 0) ? max_drafts : std::min(max_drafts, 3);
    int emitted = step_spec_n(cur_tok, drafts, std::min(num_drafts, 3), t8, d7, nd7, out_accepted_drafts, cap, timing);
    for (int i = 0; i < 4; ++i) out_toks[i] = (i < emitted) ? t8[i] : -1;
    out_next_num_drafts = std::min(nd7, 3);
    for (int i = 0; i < 3; ++i) out_next_drafts[i] = (i < out_next_num_drafts) ? d7[i] : -1;
    return emitted;
}

void Engine::set_prefetch_k(int k) {
    impl_->prefetch_k = std::max(-1, std::min(k, int(Impl::kPrefMax)));
}

int Engine::prefetch_k() const {
    return impl_->prefetch_k;
}

void Engine::set_tail_skip_rank(int rank) {
    impl_->tail_skip_rank = std::max(4, std::min(impl_->cfg.top_k, rank));
}

int Engine::tail_skip_rank() const {
    return impl_->tail_skip_rank;
}

void Engine::set_kv_q8(bool enable) {
    impl_->kv_q8 = enable;
}

bool Engine::kv_q8() const {
    return impl_->kv_q8;
}

void Engine::set_prefix_cache_enabled(bool enable) {
    impl_->prefix_cache_enabled = enable;
}

void Engine::clear_prefix_cache() {
    impl_->prefix_snap = Impl::PrefixSnapshot{};
}

int Engine::prefix_cache_hits() const {
    return impl_->prefix_cache_hits_count;
}

int Engine::prefix_cache_saved_tokens() const {
    return impl_->prefix_snap.pos;
}

void Engine::save_expert_profile() {
    impl_->save_expert_profile();
}

int Engine::warm_loaded_slots() const {
    return impl_->warm_loaded_slots;
}

double Engine::warm_load_ms() const {
    return impl_->warm_load_ms;
}

// ======================= D30: multi-slot serving =======================
int Engine::slots_init(int n, std::string& error_out) {
    auto& I = *impl_;
    if (!I.device || I.layers.empty()) { error_out = "slots_init: engine not loaded"; return 0; }
    n = std::max(0, n);
    I.seq_slots.clear();
    I.seq_slots.resize(size_t(n));
    size_t bytes = 0;
    auto mk = [&](id<MTLBuffer> like) -> id<MTLBuffer> {
        if (!like) return nil;
        id<MTLBuffer> b = I.make_vm([like length]);
        bytes += [b length];
        return b;
    };
    for (auto& s : I.seq_slots) {
        s.ple_conv = mk(I.ple_conv_state[0]);
        for (auto b : I.gdn_conv_states[0]) s.gdn_conv.push_back(mk(b));
        for (auto b : I.gdn_states[0]) s.gdn_state.push_back(mk(b));
        for (auto b : I.k_caches) s.kc.push_back(mk(b));
        for (auto b : I.v_caches) s.vc.push_back(mk(b));
        for (auto b : I.k_scales) s.ks.push_back(mk(b));
        for (auto b : I.v_scales) s.vs.push_back(mk(b));
        s.mtp_kc = mk(I.mtp_k_cache); s.mtp_vc = mk(I.mtp_v_cache);
        s.mtp_ks = mk(I.mtp_k_scale); s.mtp_vs = mk(I.mtp_v_scale);
        I.reset_slot(s);
    }
    I.slot_state_bytes = bytes;
    if (!I.b_rows_ind) {
        I.b_rows_ind = I.make_shared(size_t(I.cfg.total_layer_slots) * 32);
        I.b_rows_route_exp = I.make_shared(size_t(Impl::kMaxRows) * kMaxTopK * sizeof(int32_t));
        I.b_rows_route_w = I.make_shared(size_t(Impl::kMaxRows) * kMaxTopK * sizeof(float));
    }
    const size_t rows = size_t(Impl::kMaxRows);
    if ([I.b_argmax_ids length] < rows * sizeof(int32_t)) {
        I.b_logits = I.make_shared(rows * size_t(I.cfg.vocab_size) * sizeof(float));
        I.b_argmax_ids = I.make_shared(rows * sizeof(int32_t));
        I.b_argmax_probs = I.make_shared(rows * sizeof(float));
    }
    return n;
}

int Engine::num_slots() const { return int(impl_->seq_slots.size()); }
uint64_t Engine::slot_logit_hash(int slot) const {
    return (slot >= 0 && slot < int(impl_->seq_slots.size())) ? impl_->seq_slots[size_t(slot)].logit_hash : 0;
}
int Engine::max_batch_rows() const { return Impl::kMaxRows; }
double Engine::slots_state_mib() const { return impl_->slot_state_bytes / 1048576.0; }

int Engine::slot_pos(int slot) const {
    if (slot < 0 || slot >= int(impl_->seq_slots.size())) return -1;
    return impl_->seq_slots[size_t(slot)].pos;
}

void Engine::slot_reset(int slot) {
    if (slot < 0 || slot >= int(impl_->seq_slots.size())) return;
    impl_->reset_slot(impl_->seq_slots[size_t(slot)]);
    impl_->seq_slots[size_t(slot)].live = false;
}

int32_t Engine::slot_prefill(int slot, const std::vector<int32_t>& ids, StepTiming* timing,
                             int32_t* drafts, int* num_drafts) {
    auto& I = *impl_;
    if (num_drafts) *num_drafts = 0;
    if (slot < 0 || slot >= int(I.seq_slots.size()) || ids.empty()) return -1;
    if (timing) *timing = StepTiming{};
    Impl::SeqSlot& s = I.seq_slots[size_t(slot)];
    const bool fresh = (s.pos == 0);
    // Speculative prefill primes the MTP head too, so the slot can later decode with drafts while it runs alone.
    const bool spec = drafts && num_drafts && I.mtp.enabled && I.mtp_k_cache && s.mtp_kc && !I.df.on &&
                      (fresh || s.spec_sync) && s.pf_base < 0;
    I.ensure_knobs(spec);
    int32_t first = -1;
    if (!spec) {
        while (!I.prefill_rows(s, ids, SIZE_MAX, first, timing)) {}
        return first;
    }
    if (s.released) I.release_pages(s, false);
    I.bind_slot(s);
    size_t start = 0;
    if (fresh && I.anchor_budget > 0) {
        if (const Impl::Anchor* a = I.find_anchor(ids, true)) {
            I.restore_bound(a->s);
            start = size_t(a->s.pos);
            I.anchor_hits++;
            I.anchor_saved_tokens += long(start);
        }
    }
    size_t tg[2] = {0, 0};
    int ntg = 0;
    if (fresh && I.anchor_budget > 0) I.anchor_targets(ids, start, tg, ntg);
    int32_t d[7] = {-1, -1, -1, -1, -1, -1, -1};
    int nd = 0;
    I.spec_pf_start = start;
    I.spec_pf_hook = [&](size_t end) { for (int k = 0; k < ntg; ++k) if (tg[k] == end) I.add_anchor(ids, end, true); };
    first = prefill_and_spec(ids, d, nd, 0, timing);
    I.spec_pf_start = 0;
    I.spec_pf_hook = nullptr;
    for (int k = 0; k < nd; ++k) drafts[k] = d[k];
    *num_drafts = nd;
    I.bind_slot(s);
    s.live = true;
    s.spec_sync = true;
    s.prefix_hit = int(start);
    if (fresh) I.remember_prompt(ids);
    return first;
}
int Engine::slot_prefill_some(int slot, const std::vector<int32_t>& ids, int max_tokens, int32_t* first, StepTiming* timing) {
    auto& I = *impl_;
    if (slot < 0 || slot >= int(I.seq_slots.size()) || ids.empty()) return -1;
    I.ensure_knobs(false);
    int32_t f = -1;
    const bool done = I.prefill_rows(I.seq_slots[size_t(slot)], ids, size_t(std::max(1, max_tokens)), f, timing);
    if (done && first) *first = f;
    return done ? 1 : 0;
}
void Engine::prefix_hint(const std::vector<int32_t>& ids) { impl_->remember_prompt(ids); }

int Engine::slot_spec_step(int slot, int32_t cur_tok, const int32_t* drafts, int num_drafts, int32_t out_toks[8],
                           int32_t out_next_drafts[7], int& out_next_num_drafts, int& out_accepted, StepTiming* timing) {
    auto& I = *impl_;
    out_next_num_drafts = 0;
    out_accepted = 0;
    if (slot < 0 || slot >= int(I.seq_slots.size())) return -1;
    Impl::SeqSlot& s = I.seq_slots[size_t(slot)];
    if (!s.live || !s.spec_sync || s.pos + 9 >= I.max_seq) return -1;
    I.bind_slot(s);
    const int n = step_spec_n(cur_tok, drafts, num_drafts, out_toks, out_next_drafts, out_next_num_drafts,
                              out_accepted, 0, timing);
    I.bind_slot(s);
    return n;
}
bool Engine::slot_spec_ready(int slot) const {
    if (slot < 0 || slot >= int(impl_->seq_slots.size())) return false;
    return impl_->seq_slots[size_t(slot)].spec_sync;
}
void Engine::slot_fork(int src, const int* dst, int n) {
    auto& I = *impl_;
    if (src < 0 || src >= int(I.seq_slots.size())) return;
    Impl::SeqSlot& a = I.seq_slots[size_t(src)];
    Impl::PrefixSnapshot snap;
    I.bind_slot(a);
    snap.tokens = I.tok_history;
    I.capture_bound(snap, a.spec_sync);
    I.bind_slot(a);
    for (int k = 0; k < n; ++k) {
        if (dst[k] < 0 || dst[k] >= int(I.seq_slots.size()) || dst[k] == src) continue;
        Impl::SeqSlot& b = I.seq_slots[size_t(dst[k])];
        if (b.released) I.release_pages(b, false);
        I.bind_slot(b);
        I.restore_bound(snap);
        I.bind_slot(b);
        b.live = a.live;
        b.spec_sync = a.spec_sync;
        b.prefix_hit = a.prefix_hit;
        b.logit_hash = a.logit_hash;
    }
}
void Engine::slot_release(int slot) {
    if (slot < 0 || slot >= int(impl_->seq_slots.size())) return;
    Impl::SeqSlot& s = impl_->seq_slots[size_t(slot)];
    s.live = false;
    s.pos = 0;
    s.mtp_pos = 0;
    s.spec_sync = false;
    s.pf_base = -1;
    s.tok_history.clear();
    impl_->release_pages(s, true);
}
int Engine::slot_prefix_hit(int slot) const {
    if (slot < 0 || slot >= int(impl_->seq_slots.size())) return 0;
    return impl_->seq_slots[size_t(slot)].prefix_hit;
}
void Engine::ssd_counters(uint64_t& bytes, uint64_t& reads, uint64_t& cold_reads) const {
    bytes = impl_->ssd_bytes.load(); reads = impl_->ssd_reads.load(); cold_reads = impl_->ssd_cold_reads.load();
}

const float* Engine::logits_row(int row) const {
    return static_cast<const float*>([impl_->b_logits contents]) + size_t(row) * size_t(impl_->cfg.vocab_size);
}
int Engine::vocab_size() const { return impl_->cfg.vocab_size; }
void Engine::set_prefix_store_mib(int mib) {
    impl_->anchor_budget = size_t(std::max(0, mib)) << 20;
    if (impl_->anchor_budget == 0) clear_prefix_store();
}
void Engine::clear_prefix_store() {
    impl_->anchors.clear();
    impl_->anchor_bytes = 0;
    impl_->recent_prompts.clear();
    malloc_zone_pressure_relief(nullptr, 0);   // hand the freed snapshot pages back to the OS now
}
int Engine::prefix_store_hits() const { return impl_->anchor_hits; }
int Engine::prefix_store_covered(const std::vector<int32_t>& ids) const {
    int best = 0;
    for (auto& a : impl_->anchors) {
        const auto& t = a->s.tokens;
        if (a->s.pos > best && t.size() <= ids.size() && std::equal(t.begin(), t.end(), ids.begin())) best = a->s.pos;
    }
    return best;
}
long Engine::prefix_store_saved_tokens() const { return impl_->anchor_saved_tokens; }
int Engine::prefix_store_entries() const { return int(impl_->anchors.size()); }
double Engine::prefix_store_mib() const { return impl_->anchor_bytes / 1048576.0; }

void Engine::decode_batch(const int* slots, const int32_t* toks, int B, int32_t* out, StepTiming* timing) {
    auto& I = *impl_;
    if (timing) *timing = StepTiming{};
    for (int b0 = 0; b0 < B; b0 += Impl::kMaxRows) {
        int sids[Impl::kMaxRows], idx[Impl::kMaxRows];
        int32_t tk[Impl::kMaxRows], am[Impl::kMaxRows];
        int n = 0;
        for (int b = b0; b < std::min(B, b0 + Impl::kMaxRows); ++b) {
            const int s = slots[b];
            if (s < 0 || s >= int(I.seq_slots.size()) || I.seq_slots[size_t(s)].pos + 1 >= I.max_seq) {
                out[b] = I.eos_id;
                continue;
            }
            sids[n] = s; tk[n] = toks[b]; idx[n] = b; ++n;
            I.seq_slots[size_t(s)].spec_sync = false;   // row decode does not advance the MTP head
        }
        if (n == 0) continue;
        I.forward_rows(sids, tk, n, timing, am);
        for (int k = 0; k < n; ++k) out[idx[k]] = am[k];
    }
}

bool Engine::has_mtp() const {
    return impl_->mtp.enabled;
}

int Engine::pos() const {
    return impl_->pos;
}

int Engine::max_seq() const {
    return impl_->max_seq;
}

double Engine::resident_gib() const {
    return double(impl_->resident_bytes) / (1024.0 * 1024.0 * 1024.0);
}

int Engine::cache_active_slots() const { return impl_->active_slots; }
bool Engine::dual_arena_enabled() const { return impl_->dual_arena; }
int Engine::cache_hot_slots() const { return impl_->active_hot_slots; }
int Engine::cache_cold_slots() const { return impl_->active_cold_slots; }
int Engine::draft_vocab_size() const { return impl_->draft_vocab_count; }
int Engine::governor_shrinks() const { return impl_->governor ? impl_->governor->shrinks() : 0; }
int Engine::governor_grows() const { return impl_->governor ? impl_->governor->grows() : 0; }

double Engine::kv_res_gib() const {
    size_t bytes = 0;
    for (auto b : impl_->k_caches) bytes += mincore_resident_bytes(b);
    for (auto b : impl_->v_caches) bytes += mincore_resident_bytes(b);
    for (auto b : impl_->k_scales) bytes += mincore_resident_bytes(b);
    for (auto b : impl_->v_scales) bytes += mincore_resident_bytes(b);
    bytes += mincore_resident_bytes(impl_->mtp_k_cache);
    bytes += mincore_resident_bytes(impl_->mtp_v_cache);
    bytes += mincore_resident_bytes(impl_->mtp_k_scale);
    bytes += mincore_resident_bytes(impl_->mtp_v_scale);
    return double(bytes) / (1024.0 * 1024.0 * 1024.0);
}

double Engine::pool_res_gib() const {
    return double(mincore_resident_bytes(impl_->b_exp_pool)) / (1024.0 * 1024.0 * 1024.0);
}

double Engine::footprint_gib() const {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.phys_footprint) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}
bool Engine::cache_lru() const { return impl_->lru_mode; }
int Engine::prefetch_k_now() const { return impl_->cur_prefk(); }
int Engine::mtp_drafts_now() const { return impl_->tuner.adopted(impl_->knob_drafts); }
int Engine::tuner_moves() const { return impl_->tuner.moves(); }
double Engine::cache_working_set() const { return impl_->ws_ema; }

int32_t Engine::eos_token_id() const { return impl_->eos_id; }
int32_t Engine::im_end_token_id() const { return impl_->cfg.im_end_id; }
int Engine::num_layers() const { return impl_->cfg.num_layers; }
int Engine::num_experts() const { return impl_->cfg.num_experts; }
int Engine::top_k() const { return impl_->cfg.top_k; }
int Engine::hidden_size() const { return impl_->cfg.hidden_size; }
std::string Engine::arch_name() const { return impl_->cfg.arch_name; }

}  // namespace q4mob
