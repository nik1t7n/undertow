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
#include <memory>
#include "memory_governor.h"
#include <unistd.h>
#include <unordered_map>

namespace q4mob {

namespace {

constexpr int kLayers = 40;
constexpr int kMtpLayerSlot = 40;
constexpr int kTotalLayerSlots = 41;
constexpr int kHidden = 2048;
constexpr int kHC = 4;
constexpr int kHCWidth = kHC * kHidden; // 8192
constexpr int kLowrank = 256;
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kMoeInter = 512;
constexpr int kSharedInter = 512;
constexpr int kGdnC = 8192;
constexpr int kGdnV = 4096;
constexpr int kGdnHV = 32;
constexpr int kAttnQHeads = 16;
constexpr int kAttnKVHeads = 2;
constexpr int kAttnHeadDim = 256;
constexpr int kVocab = 248320;
constexpr float kEps = 1e-6f;

constexpr int kMaxT = 4;

struct QMVParams {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t group_size;
    uint32_t bits;
    uint32_t batch_t;
};

struct MoeExpertParams {
    uint32_t slots[8];
    float weights[8];
    uint32_t fmt[8];
    uint32_t expert_stride;
    uint32_t gw_off, gs_off, gb_off;
    uint32_t uw_off, us_off, ub_off;
    uint32_t dw_off, ds_off, db_off;
    uint32_t c_gw_off, c_gs_off, c_gb_off;
    uint32_t c_uw_off, c_us_off, c_ub_off;
    uint32_t c_dw_off, c_ds_off, c_db_off;
};

struct MoeExpertParamsTN {
    uint32_t T;
    uint32_t num_unique;
    uint32_t uniq_slots[32];
    uint32_t uniq_tok_mask[32];
    float uniq_tok_w[128];
    uint32_t uniq_fmt[32];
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
};

struct TensorLoc {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint32_t bits = 0;
    uint32_t group_size = 0;
    std::vector<int> shape;
};

struct QProj {
    TensorLoc w, s, b;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t bits = 0;
    uint32_t group_size = 0;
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
};

struct MoeWeights {
    TensorLoc gate_bf16;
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
    bool is_linear = true;
    bool has_ple = false;
    HcWeights attn_hc, mlp_hc;
    GdnWeights gdn;
    AttnWeights attn;
    MoeWeights moe;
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

void router_top8(const float* rlog, int out_idx[kTopK], float out_w[kTopK]) {
    float rmax = rlog[0];
    for (int e = 1; e < kExperts; ++e) rmax = std::max(rmax, rlog[e]);
    float probs[kExperts];
    float psum = 0.0f;
    for (int e = 0; e < kExperts; ++e) {
        probs[e] = std::exp(rlog[e] - rmax);
        psum += probs[e];
    }
    int idx[kExperts];
    for (int e = 0; e < kExperts; ++e) {
        probs[e] /= psum;
        idx[e] = e;
    }
    std::partial_sort(idx, idx + kTopK, idx + kExperts,
                      [&](int a, int b) { return probs[a] > probs[b]; });
    float tw_sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        out_idx[k] = idx[k];
        out_w[k] = probs[idx[k]];
        tw_sum += out_w[k];
    }
    for (int k = 0; k < kTopK; ++k) out_w[k] /= tw_sum;
}

void router_top_k_union(const float* rlog, int T, int K, float min_prob, int* out_idx, int& out_n) {
    float best_p[kExperts];
    for (int e = 0; e < kExperts; ++e) best_p[e] = 0.0f;
    for (int b = 0; b < T; ++b) {
        const float* rl = rlog + b * kExperts;
        float rmax = rl[0];
        for (int e = 1; e < kExperts; ++e) rmax = std::max(rmax, rl[e]);
        float probs[kExperts];
        float psum = 0.0f;
        for (int e = 0; e < kExperts; ++e) {
            probs[e] = std::exp(rl[e] - rmax);
            psum += probs[e];
        }
        float inv = 1.0f / std::max(psum, 1e-12f);
        for (int e = 0; e < kExperts; ++e) {
            best_p[e] = std::max(best_p[e], probs[e] * inv);
        }
    }
    int idx[kExperts];
    for (int e = 0; e < kExperts; ++e) idx[e] = e;
    int k_clamped = std::max(0, std::min(K, kExperts));
    std::partial_sort(idx, idx + k_clamped, idx + kExperts,
                      [&](int a, int b) { return best_p[a] > best_p[b]; });
    int n = 0;
    for (int i = 0; i < k_clamped; ++i) {
        if (min_prob > 0.0f && best_p[idx[i]] < min_prob) break;
        out_idx[n++] = idx[i];
    }
    out_n = n;
}

// undertow stage0: routing replay (env UNDERTOW_REPLAY=trace.bin from the T=1 tracer).
// Overrides router top-8 with recorded real routing so timing/IO/LFU behave as on real text,
// independent of weight values. UNDERTOW_PREF_PREC=p emulates L->L+1 prefetch with precision p
// (each true next-layer expert kept with prob p, else replaced by a random expert).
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
    int predict_next(int K, int* out) {  // called after take(l): cur points at layer l+1 of the same token
        size_t c = cur < layer.size() ? cur : 0;
        int n = 0;
        for (int k = 0; k < 8 && n < K; ++k) {
            int e = ids[c * 8 + k];
            if (float(rnd() % 1000000) / 1e6f >= pref_prec) e = int(rnd() % 256);
            bool dup = false;
            for (int j = 0; j < n; ++j) dup |= (out[j] == e);
            if (!dup) out[n++] = e;
        }
        return n;
    }
};

int32_t argmax_logits(const float* lg, std::vector<std::pair<int32_t, float>>* top5 = nullptr) {
    if (!top5) {
        int32_t best = 0;
        float bv = lg[0];
        for (int32_t i = 1; i < kVocab; ++i) {
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        }
        return best;
    }
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(6);
    for (int32_t i = 0; i < kVocab; ++i) {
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
    static constexpr int kStagingSlots = 32;  // two staging banks of 16 for L/L+1 prefetches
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
    static constexpr size_t kRouteStride = 1024;  // per-layer MoE params slot (constant-buffer offsets: 256-aligned)
    id<MTLBuffer> b_route_params = nil;           // (kLayers + 1) * 2 x kRouteStride (phase 0 hits + phase 1 misses)
    id<MTLBuffer> b_route_indirect = nil;         // (kLayers + 1) * 2 x 16 B threadgroup counts for gate/up dispatch
    bool pipelined = true;                        // UNDERTOW_SYNC=1 selects the synchronous per-layer path
    bool split_moe = true;                        // UNDERTOW_NO_SPLIT_MOE=1 disables Phase 0/1 Hit+Miss overlap
    int tail_skip_rank = kTopK;                   // 8 = off (exact); 6 or 7 = Turbo skip missed tail experts (renorm=0)
    bool allow_draft_zero = true;                 // UNDERTOW_NO_SPEC_GOV=1 locks drafts >= 1
    std::atomic<uint64_t> io_lat_us{0};           // miss-IO latency (issue -> completion), overlaps GPU work
    int prefetch_mode = 0; // 0=chained waitForEvent (measured fastest: 29.09 tok/s on Studio!)
    float prefetch_tau = 0.0f;

    // Pipelines (T=1 & Stage 4C Speed-of-Light 16B/8B Coalesced T=2/T<=4)
    id<MTLComputePipelineState> p_qmv_q8 = nil;
    id<MTLComputePipelineState> p_qmv_q4 = nil;
    id<MTLComputePipelineState> p_qmv_q6 = nil;
    id<MTLComputePipelineState> p_mv_bf16 = nil;
    id<MTLComputePipelineState> p_qmv_q8_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q6_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q4_t2_fast = nil;
    id<MTLComputePipelineState> p_qmv_q8_tn = nil;
    id<MTLComputePipelineState> p_qmv_q6_tn = nil;
    id<MTLComputePipelineState> p_qmv_q4_tn = nil;
    id<MTLComputePipelineState> p_mv_bf16_tn = nil;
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
    id<MTLComputePipelineState> p_attn_sdpa = nil;
    id<MTLComputePipelineState> p_swiglu = nil;
    id<MTLComputePipelineState> p_argmax_conf = nil;

    // Resident buffer
    id<MTLBuffer> resident_buf = nil;
    uint64_t resident_bytes = 0;

    // Streaming files (F_NOCACHE)
    int embed_fd = -1;
    int ple_fd = -1;
    uint64_t embed_row_bytes = 0, embed_w_bytes = 0, embed_s_bytes = 0, embed_num_rows = 1;
    uint64_t ple_row_bytes = 0, ple_w_bytes = 0, ple_s_bytes = 0, ple_num_rows = 1;
    uint64_t expert_bytes = 0, experts_total_slots = 1;
    int expert_num = kExperts;
    ExpertField ef[9];
    ExpertField cf[9]; // Cold Hadamard-128 Q2/Q3 layout offsets (fmt==1)
    bool has_expert_index = false;
    std::vector<ExpertIndexEntry> expert_index;

    uint32_t expert_fmt(uint64_t file_slot) const {
        if (has_expert_index && file_slot < expert_index.size()) return expert_index[file_slot].fmt;
        return 0u;
    }

    void load_expert_io(id<MTLIOCommandBuffer> iocb, uint32_t dst_slot, uint64_t file_slot) const {
        uint64_t src_off = file_slot * expert_bytes;
        uint64_t len = expert_bytes;
        if (has_expert_index && file_slot < expert_index.size()) {
            src_off = expert_index[file_slot].offset;
            len = expert_index[file_slot].nbytes;
        }
        [iocb loadBuffer:b_exp_pool
                  offset:size_t(dst_slot) * expert_bytes
                    size:len
            sourceHandle:experts_handle
      sourceHandleOffset:src_off];
    }

    // Scan-Resistant Frequency-Admitted Zero-Copy Expert Cache
    // Slots [0 .. cache_slots-1]: persistent hot cache
    // Slots [cache_slots .. cache_slots+31]: 32 transient staging slots (double-buffered 2x16 for L->L+1 prefetch!)
    int cache_slots = 0;
    // L->L+1 prefetch depth K (candidates from the predicted router; up to K uncached ones are loaded).
    // prefetch_k < 0 (default): K is a knob of the online tuner (online_tuner.h), measured by ms per token;
    // 0 = off; > 0 = fixed K. MTP draft depth is the tuner's other knob when the caller asks for auto (<= 0).
    int prefetch_k = -1;
    static constexpr int kPrefMax = kStagingSlots / 2;  // a staging bank
    undertow::OnlineTuner tuner;
    int knob_prefk = -1, knob_drafts = -1;
    int cur_prefk() const { return prefetch_k >= 0 ? std::min(prefetch_k, int(kPrefMax)) : tuner.value(knob_prefk); }
    void ensure_knobs(bool auto_drafts) {
        if (prefetch_k < 0 && knob_prefk < 0) knob_prefk = tuner.add(1, kPrefMax, kTopK);
        if (auto_drafts && mtp.enabled && knob_drafts < 0) knob_drafts = tuner.add(allow_draft_zero ? 0 : 1, 3, 1);
    }
    id<MTLBuffer> b_exp_pool = nil;
    std::vector<int32_t> slot_key;
    std::array<int16_t, kTotalLayerSlots * kExperts> key_to_slot;
    std::array<uint16_t, kTotalLayerSlots * kExperts> key_freq;
    std::array<uint32_t, kTotalLayerSlots * kExperts> session_freq;
    std::array<uint32_t, kTotalLayerSlots * kExperts> key_last_tok;
    uint32_t total_steps_seen = 0;
    std::string profile_path;
    int warm_loaded_slots = 0;
    double warm_load_ms = 0.0;
    // Stage 1 cache policy. A decode step touches its working set of distinct (layer, expert) pairs in cyclic
    // order: kLayers*kTopK = 320 at T=1, ~700 with MTP verifying 4 tokens. Below the working set any recency policy
    // thrashes to 0% (Belady), so the pool must be frequency-admitted (LFU, the iPhone regime). At or above it
    // recency wins (Qwen4 traces: LRU beats LFU by 2-6 points at 512-4096 slots at T=1), so the pool is plain LRU
    // with always-admit. The working set is measured per step (EMA) rather than assumed, because MTP, batch size
    // and the model change it; measured on the M5 at 512 slots with MTP: LRU 0% hits 9.8 tok/s, LFU 36.5% 13.2 tok/s.
    bool lru_mode = false;
    double ws_ema = kLayers * kTopK + kTopK;  // distinct experts per decode step, smoothed
    int step_ws = 0;                          // distinct experts resolved since the last step started
    int active_slots = 0;                 // slots [0, active_slots) are usable; the rest are returned to the OS
    std::unique_ptr<undertow::MemoryGovernor> governor;
    uint8_t* pool_mem = nullptr;          // anonymous VM behind b_exp_pool, so slot pages can be given back

    void choose_policy() {
        const char* pol = getenv("UNDERTOW_CACHE_POLICY");
        if (pol) { lru_mode = strcmp(pol, "lru") == 0; return; }
        lru_mode = lru_mode ? active_slots >= ws_ema * 0.95 : active_slots >= ws_ema * 1.05;  // hysteresis
    }

    // Apply the governor's target between tokens: nothing reads or DMAs into the pool at this point.
    void apply_budget() {
        if (!governor) return;
        int t = std::min(governor->target(), cache_slots);
        if (t == active_slots) return;
        if (t < active_slots) {
            for (int s = t; s < active_slots; ++s) {
                if (slot_key[s] >= 0) { key_to_slot[slot_key[s]] = -1; slot_key[s] = -1; }
            }
            madvise(pool_mem + size_t(t) * expert_bytes, size_t(active_slots - t) * expert_bytes, MADV_FREE_REUSABLE);
        } else {
            madvise(pool_mem + size_t(active_slots) * expert_bytes, size_t(t - active_slots) * expert_bytes, MADV_FREE_REUSE);
        }
        active_slots = t;
        choose_policy();
    }
    std::vector<uint64_t> slot_stamp;   // LRU recency per cache slot
    uint64_t access_clock = 0;

    // Cache slot for `key` (layer*kExperts+expert), evicting per policy, or -1 if the policy refuses admission.
    // `busy`/`n_busy`: slots the GPU may still read in this step (only consulted in LFU mode; in LRU mode those
    // slots were stamped most recently and can never be the victim while the pool exceeds one layer's working set).
    int admit_to_cache(int key, const uint32_t* busy, int n_busy) {
        if (active_slots <= 0) return -1;
        int victim = -1;
        if (lru_mode) {
            uint64_t best = UINT64_MAX;
            for (int s = 0; s < active_slots; ++s) {
                if (slot_key[s] < 0) { victim = s; break; }
                if (slot_stamp[s] < best) { best = slot_stamp[s]; victim = s; }
            }
        } else {
            uint16_t best_freq = 65535;
            uint32_t best_last = 0xFFFFFFFFu;
            for (int s = 0; s < active_slots; ++s) {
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
        if (slot_key[victim] >= 0) key_to_slot[slot_key[victim]] = -1;
        slot_key[victim] = key;
        key_to_slot[key] = int16_t(victim);
        slot_stamp[victim] = ++access_clock;
        return victim;
    }

    // Model weights directory
    std::unordered_map<std::string, TensorLoc> locs;
    LayerWeights layers[kLayers];
    PleWeights ple;
    HcWeights final_mixer;
    QProj lm_head;
    MtpWeights mtp;
    int32_t eos_id = 248044;

    // Persistent inference state (Ping-Pong [2] banks + 2.9 MiB FP16 replay trace for ZERO-EXTRA-RAM T<=4 rollback!)
    int max_seq = 1024;
    int pos = 0;
    int mtp_pos = 0;
    int cur_bank = 0;
    std::vector<int64_t> ple_hist;
    std::vector<int32_t> tok_history; // for 0.001 ms Suffix / N-gram speculative lookup
    id<MTLBuffer> ple_conv_state[2] = {nil, nil};
    std::vector<id<MTLBuffer>> gdn_conv_states[2]; // 30 x [3, 8192] FP32
    std::vector<id<MTLBuffer>> gdn_states[2];      // 30 x [32, 128, 128] FP16 (30 MiB per bank = 60 MiB total!)
    id<MTLBuffer> b_ple_trace = nil;               // [3, 8192] FP32 (96 KiB)
    id<MTLBuffer> b_gdn_qkv_trace = nil;           // [30, 3, 8192] FP16 (1.44 MiB)
    id<MTLBuffer> b_gdn_conv_trace = nil;          // [30, 3, 8192] FP16 (1.44 MiB)
    id<MTLBuffer> b_gdn_ab_trace = nil;            // [30, 3, 64] FP32 (23 KiB)
    std::vector<id<MTLBuffer>> k_caches;           // 10 x [2, max_seq, 256] BF16
    std::vector<id<MTLBuffer>> v_caches;
    id<MTLBuffer> mtp_k_cache = nil;               // 1 x [2, max_seq, 256] BF16
    id<MTLBuffer> mtp_v_cache = nil;
    int gdn_idx[kLayers];
    int attn_idx[kLayers];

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
    id<MTLBuffer> b_saved_hyper = nil;// [4, 8192]

    ~Impl() {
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
        constexpr uint32_t kNumKeys = kTotalLayerSlots * kExperts;
        std::vector<float> scores(kNumKeys, 0.0f);
        uint32_t sessions = 0;
        if (FILE* fp = fopen(profile_path.c_str(), "rb")) {
            ProfileHeader hdr{};
            if (fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == kProfileMagic && hdr.num_keys == kNumKeys) {
                if (fread(scores.data(), sizeof(float), kNumKeys, fp) == kNumKeys) {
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
        session_freq.fill(0);
    }

    void warm_start_from_profile() {
        warm_loaded_slots = 0;
        warm_load_ms = 0.0;
        if (profile_path.empty() || active_slots <= 0 || !experts_handle || !io_queue || getenv("UNDERTOW_NO_WARMSTART")) return;
        constexpr uint32_t kNumKeys = kTotalLayerSlots * kExperts;
        std::vector<float> scores(kNumKeys, 0.0f);
        FILE* fp = fopen(profile_path.c_str(), "rb");
        if (!fp) return;
        ProfileHeader hdr{};
        bool ok = (fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == kProfileMagic && hdr.num_keys == kNumKeys &&
                   fread(scores.data(), sizeof(float), kNumKeys, fp) == kNumKeys);
        fclose(fp);
        if (!ok) return;

        std::vector<std::pair<float, int32_t>> ranked;
        ranked.reserve(kNumKeys);
        uint64_t limit = std::min<uint64_t>(kNumKeys, experts_total_slots);
        for (uint64_t k = 0; k < limit; ++k) {
            if (scores[k] > 0.0f) ranked.emplace_back(scores[k], int32_t(k));
        }
        if (ranked.empty()) return;
        int n = std::min<int>(active_slots, int(ranked.size()));
        std::partial_sort(ranked.begin(), ranked.begin() + n, ranked.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        double t0 = now_ms();
        // Batch async NVMe reads via MTLIOCommandQueue in 64-expert chunks
        constexpr int kChunk = 64;
        std::vector<id<MTLIOCommandBuffer>> pending;
        pending.reserve((n + kChunk - 1) / kChunk);
        for (int start = 0; start < n; start += kChunk) {
            int end = std::min(n, start + kChunk);
            id<MTLIOCommandBuffer> iocb = [io_queue commandBuffer];
            for (int s = start; s < end; ++s) {
                uint64_t key = uint64_t(ranked[s].second);
                load_expert_io(iocb, uint32_t(s), key);
            }
            [iocb commit];
            pending.push_back(iocb);
        }
        for (id<MTLIOCommandBuffer> iocb : pending) {
            [iocb waitUntilCompleted];
        }

        // Populate metadata: hottest experts get highest LRU stamp and gentle LFU prior [1..8]
        float max_s = ranked[0].first;
        for (int s = n - 1; s >= 0; --s) {
            int32_t key = ranked[s].second;
            slot_key[s] = key;
            key_to_slot[key] = int16_t(s);
            slot_stamp[s] = ++access_clock;
            float norm = (max_s > 0.0f) ? (ranked[s].first / max_s) : 0.0f;
            key_freq[key] = uint16_t(1 + int(norm * 7.0f));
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
        p.s = must_loc(prefix + ".scales");
        p.b = must_loc(prefix + ".biases");
        p.out_dim = out_dim;
        p.in_dim = in_dim;
        p.bits = p.w.bits;
        p.group_size = p.w.group_size;
        return p;
    }

    HcWeights load_hc(const std::string& prefix, bool has_inject) {
        HcWeights h;
        h.norm = must_loc(prefix + ".hc_norm.weight");
        h.down = load_qproj(prefix + ".input_mix_weight_down", kLowrank, kHCWidth);
        h.up = load_qproj(prefix + ".input_mix_weight_up", kHCWidth, kLowrank);
        h.has_inject = has_inject;
        if (has_inject) h.inject = load_qproj(prefix + ".block_inject_weight", kHC, kHCWidth);
        return h;
    }

    id<MTLBuffer> make_shared(size_t bytes) {
        return [device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    }

    void encode_qmv_off(id<MTLComputeCommandEncoder> enc, const QProj& p,
                        id<MTLBuffer> x, uint64_t x_off, id<MTLBuffer> y, uint64_t y_off, int T) {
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
        [enc setBuffer:resident_buf offset:p.w.offset atIndex:1];
        [enc setBuffer:resident_buf offset:p.s.offset atIndex:2];
        [enc setBuffer:resident_buf offset:p.b.offset atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        uint32_t tgs = (p.out_dim + rows_per_tg - 1) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_qmv(id<MTLComputeCommandEncoder> enc, const QProj& p, id<MTLBuffer> x, id<MTLBuffer> y, int T = 1) {
        encode_qmv_off(enc, p, x, 0, y, 0, T);
    }

    void encode_norm_grouped_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint64_t x_off, const TensorLoc& w,
                                 id<MTLBuffer> y, uint64_t y_off, uint32_t total_groups, uint32_t gs, uint32_t one_plus, uint32_t w_groups) {
        NormParams np{total_groups, gs, kEps, one_plus, w_groups};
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
        encode_norm_grouped_off(enc, hyper, hyper_off, hc.norm, b_normed, 0, uint32_t(T * kHC), kHidden, 1, kHC);
        encode_qmv(enc, hc.down, b_normed, b_mix_low, T);

        uint32_t n = uint32_t(T * kLowrank);
        float scale = 1.0f / 4.0f;
        [enc setComputePipelineState:p_silu_scale];
        [enc setBuffer:b_mix_low offset:0 atIndex:0];
        [enc setBytes:&n length:4 atIndex:1];
        [enc setBytes:&scale length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_qmv(enc, hc.up, b_mix_low, b_mix_up, T);

        uint32_t hid = kHidden;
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
        uint32_t hid = kHidden;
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

    // Works for both main layers (0..39) and MTP layer (pass custom hyper/kcache/vcache/cur_pos)
    // Optional pred_next_lw computes cross-layer speculative router logits for layer L+1 into b_pred_router!
    void encode_layer_partA(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw,
                            int gdn_i, id<MTLBuffer> kc, id<MTLBuffer> vc,
                            id<MTLBuffer> hyper_buf, int cur_pos, int T,
                            const LayerWeights* pred_next_lw = nullptr) {
        int alt_bank = 1 - cur_bank;
        if (lw.has_ple) {
            encode_qmv(enc, ple.key_proj, b_ple_emb, b_ple_k, T);
            encode_qmv(enc, ple.value_proj, b_ple_emb, b_ple_v, T);
            encode_norm_grouped(enc, b_ple_k, ple.norm_key, b_ple_k, uint32_t(T * kHC), kHidden, 1, kHC);
            encode_norm_grouped(enc, hyper_buf, ple.norm_query, b_ple_q, uint32_t(T * kHC), kHidden, 1, kHC);
            uint32_t hid = kHidden;
            [enc setComputePipelineState:p_ple_gate];
            [enc setBuffer:b_ple_k offset:0 atIndex:0];
            [enc setBuffer:b_ple_q offset:0 atIndex:1];
            [enc setBuffer:b_ple_v offset:0 atIndex:2];
            [enc setBuffer:b_ple_gv offset:0 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kHC, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_norm_grouped(enc, b_ple_gv, ple.norm_conv, b_ple_gn, uint32_t(T * kHC), kHidden, 1, kHC);
            uint32_t wid = kHCWidth;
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

        encode_hc(enc, lw.attn_hc, hyper_buf, b_mixed, b_inj, T);

        if (lw.is_linear) {
            encode_qmv(enc, lw.gdn.qkv, b_mixed, b_qkv, T);
            encode_qmv(enc, lw.gdn.z,   b_mixed, b_z, T);
            encode_qmv(enc, lw.gdn.b,   b_mixed, b_b, T);
            encode_qmv(enc, lw.gdn.a,   b_mixed, b_a, T);

            uint32_t C = kGdnC;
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
                [enc dispatchThreadgroups:MTLSizeMake(1, 128, kGdnHV) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                size_t qkv_off = size_t(gdn_i) * 3u * kGdnC * sizeof(uint16_t);
                size_t ab_off  = size_t(gdn_i) * 3u * 64u * sizeof(float);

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
                [enc dispatchThreadgroups:MTLSizeMake(1, 32, kGdnHV) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            float eps = kEps;
            [enc setComputePipelineState:p_gdn_norm];
            [enc setBuffer:b_gdn_y offset:0 atIndex:0];
            [enc setBuffer:b_z offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.gdn.norm_w.offset atIndex:2];
            [enc setBytes:&eps length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kGdnHV, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_qmv(enc, lw.gdn.out, b_gdn_y, b_branch, T);
        } else {
            encode_qmv(enc, lw.attn.q, b_mixed, b_q_proj, T);
            encode_qmv(enc, lw.attn.k, b_mixed, b_k, T);
            encode_qmv(enc, lw.attn.v, b_mixed, b_v, T);

            AttnPrepParams ap{uint32_t(cur_pos), uint32_t(max_seq), kEps};
            [enc setComputePipelineState:p_attn_q];
            [enc setBuffer:b_q_proj offset:0 atIndex:0];
            [enc setBuffer:resident_buf offset:lw.attn.q_norm.offset atIndex:1];
            [enc setBuffer:b_q offset:0 atIndex:2];
            [enc setBuffer:b_gate offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kAttnQHeads, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_attn_kv];
            [enc setBuffer:b_k offset:0 atIndex:0];
            [enc setBuffer:b_v offset:0 atIndex:1];
            [enc setBuffer:resident_buf offset:lw.attn.k_norm.offset atIndex:2];
            [enc setBuffer:kc offset:0 atIndex:3];
            [enc setBuffer:vc offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kAttnKVHeads, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_attn_sdpa];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_gate offset:0 atIndex:1];
            [enc setBuffer:kc offset:0 atIndex:2];
            [enc setBuffer:vc offset:0 atIndex:3];
            [enc setBuffer:b_attn_out offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kAttnQHeads, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_qmv(enc, lw.attn.o, b_attn_out, b_branch, T);
        }

        encode_hc_write(enc, hyper_buf, b_branch, b_inj, T);
        encode_hc(enc, lw.mlp_hc, hyper_buf, b_mixed, b_inj, T);

        uint32_t ne = kExperts, hid = kHidden, bt = uint32_t(T);
        if (T >= 2) {
            [enc setComputePipelineState:p_mv_bf16_tn];
            [enc setBuffer:b_mixed offset:0 atIndex:0];
            [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
            [enc setBuffer:b_router offset:0 atIndex:2];
            [enc setBytes:&ne length:4 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc setBytes:&bt length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((ne + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:p_mv_bf16];
            [enc setBuffer:b_mixed offset:0 atIndex:0];
            [enc setBuffer:resident_buf offset:lw.moe.gate_bf16.offset atIndex:1];
            [enc setBuffer:b_router offset:0 atIndex:2];
            [enc setBytes:&ne length:4 atIndex:3];
            [enc setBytes:&hid length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((ne + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (pred_next_lw != nullptr) {
            encode_hc(enc, pred_next_lw->mlp_hc, hyper_buf, b_pred_mixed, nil, T);
            if (T >= 2) {
                [enc setComputePipelineState:p_mv_bf16_tn];
                [enc setBuffer:b_pred_mixed offset:0 atIndex:0];
                [enc setBuffer:resident_buf offset:pred_next_lw->moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:b_pred_router offset:0 atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc setBytes:&bt length:4 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_mv_bf16];
                [enc setBuffer:b_pred_mixed offset:0 atIndex:0];
                [enc setBuffer:resident_buf offset:pred_next_lw->moe.gate_bf16.offset atIndex:1];
                [enc setBuffer:b_pred_router offset:0 atIndex:2];
                [enc setBytes:&ne length:4 atIndex:3];
                [enc setBytes:&hid length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((ne + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
    }

    struct PrefetchState {
        int layer = -1;
        int count = 0;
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
                                 bool allow_tail_skip = false) {
        if (out_pref_hits) *out_pref_hits = 0;
        // undertow stage0: routing trace hook (env UNDERTOW_TRACE=path). Record: u8 layer, u8 T, T*8 u8 ids, T*8 f32 weights.
        static FILE* sw_trace = []() -> FILE* { const char* p = getenv("UNDERTOW_TRACE"); return p ? fopen(p, "wb") : nullptr; }();
        if (sw_trace) {
            uint8_t hdr[2] = {uint8_t(layer_slot), uint8_t(T)};
            fwrite(hdr, 1, 2, sw_trace);
            for (int i = 0; i < T * kTopK; ++i) { uint8_t e = uint8_t(req_exp[i]); fwrite(&e, 1, 1, sw_trace); }
            fwrite(req_w, sizeof(float), T * kTopK, sw_trace);
        }
        if (out_need_wait_pref) *out_need_wait_pref = false;
        const int n_req = T * kTopK;
        int uniq_exp[32];
        int req_to_uniq[32];
        int uniq_min_rank[32];
        uint32_t uniq_mask[32] = {};
        float uniq_w[128] = {};
        unique_count = 0;

        for (int b = 0; b < T; ++b) {
            for (int k = 0; k < kTopK; ++k) {
                int i = b * kTopK + k;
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
                } else if (k < uniq_min_rank[found]) {
                    uniq_min_rank[found] = k;
                }
                req_to_uniq[i] = found;
                uniq_mask[found] |= (1u << b);
                uniq_w[found * 4 + b] = req_w[i];
            }
        }

        int keys[32];
        for (int u = 0; u < unique_count; ++u) {
            int key = layer_slot * kExperts + uniq_exp[u];
            keys[u] = key;
            if (key_freq[key] < 65000) key_freq[key] += 1;
            session_freq[key] += 1;
            key_last_tok[key] = total_steps_seen;
        }

        uint32_t uniq_slots[32] = {};
        bool pinned_u[32] = {};
        bool ready_now[32] = {};
        bool skipped_u[32] = {};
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
                    if (pref_done) {
                        ready_now[u] = true;
                    } else if (out_need_wait_pref) {
                        *out_need_wait_pref = true;
                    }
                } else {
                    hit_count++;
                    ready_now[u] = true;
                }
            } else if (has_pref) {
                for (int j = 0; j < pref->count; ++j) {
                    if (pref->exp_ids[j] == uniq_exp[u]) {
                        uniq_slots[u] = pref->slots[j];
                        pinned_u[u] = true;
                        pref_used[j] = true;
                        pref_hits++;
                        if (pref_done) {
                            ready_now[u] = true;
                        } else if (out_need_wait_pref) {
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
        if (allow_tail_skip && layer_slot < kLayers && tail_skip_rank < kTopK) {
            int min_keep = std::max(4, tail_skip_rank);
            for (int u = 0; u < unique_count; ++u) {
                if (!pinned_u[u] && uniq_min_rank[u] >= min_keep) {
                    skipped_u[u] = true;
                }
            }
        }

        // Build safe staging slot list for transient misses
        int bank_base = (double_buf_bank >= 0) ? (cache_slots + double_buf_bank * 16) : cache_slots;
        int bank_cap  = (double_buf_bank >= 0) ? 16 : kStagingSlots;
        int stage_pool[32];
        int stage_n = 0;
        int pref_tail_start = has_pref ? pref->count : 0;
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
                for (int u = 0; u < unique_count; ++u) if (pinned_u[u]) ready_now[u] = true;
            }
            for (int j = 0; j < pref->count; ++j) {
                // only staging-bank slots may be recycled; a prefetch admitted to the cache keeps its slot
                if (!pref_used[j] && pref->slots[j] >= uint32_t(cache_slots)) stage_pool[stage_n++] = int(pref->slots[j]);
            }
        }

        miss_count = 0;
        int stage_cursor = 0;
        for (int u = 0; u < unique_count; ++u) {
            if (pinned_u[u] || skipped_u[u]) continue;
            int key = keys[u];
            int chosen = -1;

            if (cache_slots > 0) {
                uint32_t busy[48];
                int n_busy = 0;
                for (int j = 0; j < unique_count; ++j)
                    if (!skipped_u[j] && (pinned_u[j] || j < u)) busy[n_busy++] = uniq_slots[j];
                if (has_pref) for (int j = 0; j < pref->count; ++j) busy[n_busy++] = pref->slots[j];  // DMA may be in flight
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
        if (out_mp) {
            std::memset(out_mp, 0, sizeof(MoeExpertParamsTN));
            out_mp->T = uint32_t(T);
            // Partition: immediately ready RAM hits FIRST [0..n_ready), in-flight misses/prefetches AFTER [n_ready..kept)
            for (int pass = 0; pass < 2; ++pass) {
                for (int u = 0; u < unique_count; ++u) {
                    if (skipped_u[u]) continue;
                    bool is_r = ready_now[u];
                    if ((pass == 0 && !is_r) || (pass == 1 && is_r)) continue;
                    out_mp->uniq_slots[kept] = uniq_slots[u];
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
            out_mp->expert_stride = uint32_t(expert_bytes);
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
        if (steps <= 0) return;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t st = uint32_t(steps);
            uint32_t wid = kHCWidth;
            [enc setComputePipelineState:p_ple_conv_replay];
            [enc setBuffer:ple_conv_state[cur_bank] offset:0 atIndex:0];
            [enc setBuffer:b_ple_trace offset:0 atIndex:1];
            [enc setBytes:&wid length:4 atIndex:2];
            [enc setBytes:&st length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(wid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            uint32_t C = kGdnC;
            for (int l = 0; l < kLayers; ++l) {
                int gi = gdn_idx[l];
                if (gi < 0) continue;
                const auto& lw = layers[l];
                size_t qkv_off = size_t(gi) * 3u * kGdnC * sizeof(uint16_t);
                size_t ab_off  = size_t(gi) * 3u * 64u * sizeof(float);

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
                [enc dispatchThreadgroups:MTLSizeMake(1, 128, kGdnHV) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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

    void load_embed_vec(int32_t token_id, float* out_2048) {
        uint8_t row[2176];
        uint64_t r = uint64_t(token_id < 0 ? 0 : token_id) % embed_num_rows;
        pread_all(embed_fd, row, embed_row_bytes, off_t(r * embed_row_bytes));
        const uint8_t* w = row;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(row + embed_w_bytes);
        const uint16_t* bi = reinterpret_cast<const uint16_t*>(row + embed_w_bytes + embed_s_bytes);
        for (int g = 0; g < kHidden / 64; ++g) {
            float s = bf16_to_f32_host(sc[g]);
            float b = bf16_to_f32_host(bi[g]);
            for (int j = 0; j < 64; ++j) {
                int idx = g * 64 + j;
                out_2048[idx] = float(w[idx]) * s + b;
            }
        }
    }

    void load_embed_into_hyper(int32_t token_id, int batch_idx) {
        float tmp[kHidden];
        load_embed_vec(token_id, tmp);
        float* h = static_cast<float*>([b_hyper contents]) + batch_idx * kHCWidth;
        for (int c = 0; c < kHC; ++c) {
            std::memcpy(h + c * kHidden, tmp, kHidden * sizeof(float));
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
                load_embed_vec(next_toks[b], ep + b * kHidden);
            }
            std::memcpy([b_mtp_hyper contents], hidden_src, size_t(T) * kHCWidth * sizeof(float));

            id<MTLCommandBuffer> cb1 = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];

            encode_norm_grouped(enc1, b_mtp_emb, mtp.pre_fc_norm_embedding, b_mtp_enorm, uint32_t(T), kHidden, 1, 1);
            encode_qmv(enc1, mtp.fc_embedding, b_mtp_enorm, b_mtp_eproj, T);

            encode_norm_grouped(enc1, b_mtp_hyper, mtp.pre_fc_norm_hidden, b_mtp_hnorm, uint32_t(T), kHCWidth, 1, 1);
            // 4 streams per token -> 1 single T=4 QMV call per token!
            for (int tok = 0; tok < T; ++tok) {
                uint64_t off = uint64_t(tok) * kHCWidth * sizeof(float);
                encode_qmv_off(enc1, mtp.fc_hidden, b_mtp_hnorm, off, b_mtp_hproj, off, 4);
            }

            uint32_t hid = kHidden;
            [enc1 setComputePipelineState:p_mtp_fuse];
            [enc1 setBuffer:b_mtp_eproj offset:0 atIndex:0];
            [enc1 setBuffer:b_mtp_hproj offset:0 atIndex:1];
            [enc1 setBuffer:b_mtp_hyper offset:0 atIndex:2];
            [enc1 setBytes:&hid length:4 atIndex:3];
            [enc1 dispatchThreads:MTLSizeMake(hid, uint32_t(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_layer_partA(enc1, mtp.layer, -1, mtp_k_cache, mtp_v_cache, b_mtp_hyper, cur_mtp_pos, T);
            [enc1 endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];

            // Stage 4C Dead-Code Elimination: MTP is a single self-attn+MoE layer whose ONLY persistent
            // state is mtp_k_cache/mtp_v_cache (already updated by PartA above!).
            // 1) During prefill (!compute_draft), MoE output is never read -> skip 100% of MTP NVMe + MoE!
            // 2) During decode (compute_draft && T>=2), ONLY the last token (T-1) feeds final_mixer -> lm_head!
            //    Running MoE only for token T-1 cuts MTP NVMe reads from ~13 -> <=8 experts with 100% bit-exact output!
            if (!compute_draft) {
                if (advance_pos) mtp_pos += T;
                out_mtp_ms += (now_ms() - tm0);
                return -1;
            }

            const int last_b = T - 1;
            const uint64_t last_mixed_off = uint64_t(last_b) * kHidden * sizeof(float);
            const uint64_t last_inj_off   = uint64_t(last_b) * kHC * sizeof(float);
            const uint64_t last_hyper_off = uint64_t(last_b) * kHCWidth * sizeof(float);

            int req_exp[kTopK];
            float req_w[kTopK];
            const float* rlog = static_cast<const float*>([b_router contents]) + last_b * kExperts;
            router_top8(rlog, req_exp, req_w);

            uint32_t slots[kTopK] = {};
            int miss_exp[kTopK] = {};
            uint32_t miss_slots[kTopK] = {};
            int miss_count = 0, hit_count = 0, uniq_count = 0;
            resolve_expert_slots_tn(kMtpLayerSlot, req_exp, req_w, 1, slots, nullptr,
                                    miss_exp, miss_slots, miss_count, hit_count, uniq_count);

            uint64_t wait_ev = 0;
            id<MTLIOCommandBuffer> iocb = nil;
            if (miss_count > 0) {
                iocb = [io_queue commandBuffer];
                for (int m = 0; m < miss_count; ++m) {
                    uint64_t file_slot = (uint64_t(kMtpLayerSlot) * expert_num + uint64_t(miss_exp[m])) % experts_total_slots;
                    load_expert_io(iocb, miss_slots[m], file_slot);
                }
                wait_ev = ++io_event_val;
                [iocb signalEvent:io_event value:wait_ev];
                [iocb commit];
            }

            id<MTLCommandBuffer> cb2 = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc_sh = [cb2 computeCommandEncoder];
            encode_qmv_off(enc_sh, mtp.layer.moe.shared_gate, b_mixed, last_mixed_off, b_sh_g, 0, 1);
            encode_qmv_off(enc_sh, mtp.layer.moe.shared_up,   b_mixed, last_mixed_off, b_sh_u, 0, 1);
            uint32_t sh_n = uint32_t(kSharedInter);
            [enc_sh setComputePipelineState:p_swiglu];
            [enc_sh setBuffer:b_sh_g offset:0 atIndex:0];
            [enc_sh setBuffer:b_sh_u offset:0 atIndex:1];
            [enc_sh setBuffer:b_sh_h offset:0 atIndex:2];
            [enc_sh setBytes:&sh_n length:4 atIndex:3];
            [enc_sh dispatchThreads:MTLSizeMake(sh_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_qmv(enc_sh, mtp.layer.moe.shared_down, b_sh_h, b_sh_y, 1);
            encode_qmv_off(enc_sh, mtp.layer.moe.shared_expert_gate, b_mixed, last_mixed_off, b_sh_gate, 0, 1);
            [enc_sh endEncoding];

            if (wait_ev > 0) [cb2 encodeWaitForEvent:io_event value:wait_ev];

            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            {
                MoeExpertParams mp{};
                for (int k = 0; k < kTopK; ++k) { mp.slots[k] = slots[k]; mp.weights[k] = req_w[k]; }
                mp.expert_stride = uint32_t(expert_bytes);
                mp.gw_off = uint32_t(ef[0].offset); mp.gs_off = uint32_t(ef[1].offset); mp.gb_off = uint32_t(ef[2].offset);
                mp.uw_off = uint32_t(ef[3].offset); mp.us_off = uint32_t(ef[4].offset); mp.ub_off = uint32_t(ef[5].offset);
                mp.dw_off = uint32_t(ef[6].offset); mp.ds_off = uint32_t(ef[7].offset); mp.db_off = uint32_t(ef[8].offset);

                [enc2 setComputePipelineState:p_moe_gu];
                [enc2 setBuffer:b_mixed offset:last_mixed_off atIndex:0];
                [enc2 setBuffer:b_exp_pool offset:0 atIndex:1];
                [enc2 setBuffer:b_ex_h_all offset:0 atIndex:2];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc2 setBuffer:b_mixed offset:last_mixed_off atIndex:4];
                [enc2 dispatchThreadgroups:MTLSizeMake(kMoeInter / 4, kTopK, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc2 setComputePipelineState:p_moe_down];
                [enc2 setBuffer:b_ex_h_all offset:0 atIndex:0];
                [enc2 setBuffer:b_exp_pool offset:0 atIndex:1];
                [enc2 setBuffer:b_sh_y offset:0 atIndex:2];
                [enc2 setBuffer:b_sh_gate offset:0 atIndex:3];
                [enc2 setBuffer:b_branch offset:0 atIndex:4];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake(kHidden / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_hc_write_off(enc2, b_mtp_hyper, last_hyper_off, b_branch, 0, b_inj, last_inj_off, 1);

            encode_hc_off(enc2, mtp.final_mixer, b_mtp_hyper, last_hyper_off, b_mixed, 0, nil, 1);
            encode_qmv(enc2, lm_head, b_mixed, b_logits, 1);
            uint32_t vocab = kVocab;
            [enc2 setComputePipelineState:p_argmax_conf];
            [enc2 setBuffer:b_logits offset:0 atIndex:0];
            [enc2 setBuffer:b_argmax_ids offset:0 atIndex:1];
            [enc2 setBuffer:b_argmax_probs offset:0 atIndex:2];
            [enc2 setBytes:&vocab length:4 atIndex:3];
            [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];

            if (advance_pos) mtp_pos += T;
            out_mtp_ms += (now_ms() - tm0);

            // Save last MTP hidden state for optional confidence-gated chaining
            const float* mh = static_cast<const float*>([b_mtp_hyper contents]) + size_t(last_b) * kHCWidth;
            std::memcpy([b_mtp_chain_h contents], mh, kHCWidth * sizeof(float));

            out_conf = static_cast<const float*>([b_argmax_probs contents])[0];
            return static_cast<const int32_t*>([b_argmax_ids contents])[0];
        }
    }

    // Build 1..max_drafts speculative tokens after MTP d0:
    //   max_drafts == 1: Strict T=2 (native MTP d0 only)
    //   max_drafts == 2: T=2 + Zero-Cost 3-gram Suffix Lookup up to T<=4 (0 ms MTP overhead, zero bad chaining!)
    //   max_drafts == 3: Suffix Lookup + Confidence-gated MTP chaining up to T<=4
    void extend_drafts(int32_t base_tok, int32_t d0, float conf0, int max_drafts,
                       int32_t out_drafts[3], int& out_num_drafts, double& mtp_ms) {
        out_drafts[0] = -1; out_drafts[1] = -1; out_drafts[2] = -1;
        out_num_drafts = 0;
        if (d0 < 0) return;
        out_drafts[0] = d0;
        out_num_drafts = 1;

        auto is_stop = [&](int32_t t) { return t < 0 || t == 248046 || t == eos_id; };
        if (max_drafts <= 1 || is_stop(d0) || pos + 3 >= max_seq || mtp_pos + 3 >= max_seq) return;

        // Fast Path 0: 0.001 ms 3-gram suffix match on (prev_tok, base_tok, d0) in tok_history
        const int hlen = int(tok_history.size());
        if (hlen >= 5) {
            int32_t prev_tok = tok_history[hlen - 1];
            for (int idx = hlen - 4; idx >= 0; --idx) {
                if (tok_history[idx] == prev_tok && tok_history[idx + 1] == base_tok && tok_history[idx + 2] == d0) {
                    int32_t s1 = tok_history[idx + 3];
                    if (!is_stop(s1)) {
                        out_drafts[1] = s1;
                        out_num_drafts = 2;
                        if (idx + 4 < hlen && pos + 4 < max_seq) {
                            int32_t s2 = tok_history[idx + 4];
                            if (!is_stop(s2)) {
                                out_drafts[2] = s2;
                                out_num_drafts = 3;
                            }
                        }
                        return;
                    }
                    break;
                }
            }
        }

        // Only chain self-MTP when explicitly requested (max_drafts == 3) and very high confidence!
        if (max_drafts < 3) return;
        if (conf0 >= 0.90f) {
            float conf1 = 0.0f;
            const float* ch = static_cast<const float*>([b_mtp_chain_h contents]);
            int32_t d1 = run_mtp(ch, &d0, 1, /*advance_pos=*/false, /*pos_offset=*/0, /*compute_draft=*/true, conf1, mtp_ms);
            if (d1 >= 0) {
                out_drafts[1] = d1;
                out_num_drafts = 2;
                if (conf1 >= 0.85f && !is_stop(d1) && pos + 4 < max_seq && mtp_pos + 4 < max_seq) {
                    float conf2 = 0.0f;
                    int32_t d2 = run_mtp(ch, &d1, 1, /*advance_pos=*/false, /*pos_offset=*/1, /*compute_draft=*/true, conf2, mtp_ms);
                    if (d2 >= 0) {
                        out_drafts[2] = d2;
                        out_num_drafts = 3;
                    }
                }
            }
        }
    }

    void begin_forward(int T) {
        apply_budget();
        if (step_ws > 0) {  // one decode step (forward + MTP head) since the previous forward started
            ws_ema = 0.8 * ws_ema + 0.2 * step_ws;
            step_ws = 0;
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
        if (T == 1) {
            MoeExpertParams mp{};
            for (int k = 0; k < kTopK; ++k) {
                mp.slots[k] = slots[k];
                mp.weights[k] = req_w[k];
                uint64_t fs = (uint64_t(l) * expert_num + uint64_t(req_exp[k])) % experts_total_slots;
                mp.fmt[k] = (req_w[k] == 0.0f) ? 0u : expert_fmt(fs);
            }
            mp.expert_stride = uint32_t(expert_bytes);
            mp.gw_off = uint32_t(ef[0].offset); mp.gs_off = uint32_t(ef[1].offset); mp.gb_off = uint32_t(ef[2].offset);
            mp.uw_off = uint32_t(ef[3].offset); mp.us_off = uint32_t(ef[4].offset); mp.ub_off = uint32_t(ef[5].offset);
            mp.dw_off = uint32_t(ef[6].offset); mp.ds_off = uint32_t(ef[7].offset); mp.db_off = uint32_t(ef[8].offset);
            mp.c_gw_off = uint32_t(cf[0].offset); mp.c_gs_off = uint32_t(cf[1].offset); mp.c_gb_off = uint32_t(cf[2].offset);
            mp.c_uw_off = uint32_t(cf[3].offset); mp.c_us_off = uint32_t(cf[4].offset); mp.c_ub_off = uint32_t(cf[5].offset);
            mp.c_dw_off = uint32_t(cf[6].offset); mp.c_ds_off = uint32_t(cf[7].offset); mp.c_db_off = uint32_t(cf[8].offset);
            std::memcpy(dst0, &mp, sizeof(mp));
            ind0[0] = kMoeInter / 4; ind0[1] = uint32_t(kTopK); ind0[2] = 1;
        } else if (!use_split) {
            std::memcpy(dst0, &mp_tn, sizeof(mp_tn));
            ind0[0] = kMoeInter / 4; ind0[1] = mp_tn.num_unique; ind0[2] = 1;
        } else {
            int kept = int(mp_tn.num_unique);
            MoeExpertParamsTN p0 = mp_tn;
            p0.u_begin = 0; p0.u_end = uint32_t(n_ready); p0.accum_mode = 0;
            std::memcpy(dst0, &p0, sizeof(p0));
            ind0[0] = kMoeInter / 4; ind0[1] = uint32_t(n_ready); ind0[2] = 1;

            uint8_t* dst1 = dst0 + kRouteStride;
            uint32_t* ind1 = ind0 + 4;
            MoeExpertParamsTN p1 = mp_tn;
            p1.u_begin = uint32_t(n_ready); p1.u_end = uint32_t(kept); p1.accum_mode = 1;
            std::memcpy(dst1, &p1, sizeof(p1));
            ind1[0] = kMoeInter / 4; ind1[1] = uint32_t(kept - n_ready); ind1[2] = 1;
        }
    }

    void encode_shared_expert(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, int T) {
        encode_qmv(enc, lw.moe.shared_gate, b_mixed, b_sh_g, T);
        encode_qmv(enc, lw.moe.shared_up,   b_mixed, b_sh_u, T);
        uint32_t sh_n = uint32_t(T * kSharedInter);
        [enc setComputePipelineState:p_swiglu];
        [enc setBuffer:b_sh_g offset:0 atIndex:0];
        [enc setBuffer:b_sh_u offset:0 atIndex:1];
        [enc setBuffer:b_sh_h offset:0 atIndex:2];
        [enc setBytes:&sh_n length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(sh_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        encode_qmv(enc, lw.moe.shared_down, b_sh_h, b_sh_y, T);
        encode_qmv(enc, lw.moe.shared_expert_gate, b_mixed, b_sh_gate, T);
    }

    void encode_routed_experts_phase(id<MTLComputeCommandEncoder> enc, int l, int T, int phase) {
        const size_t slot = size_t(2 * l + phase);
        const size_t off = slot * kRouteStride;
        if (has_expert_index && phase == 0) {
            [enc setComputePipelineState:p_had128];
            [enc setBuffer:b_mixed offset:0 atIndex:0];
            [enc setBuffer:b_mixed_had offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(uint32_t(T * (kHidden / 128)), 1, 1)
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
                [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 128, kTopK, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_had128_h_tn];
                [enc setBuffer:b_ex_h_all offset:0 atIndex:0];
                [enc setBuffer:b_route_params offset:off atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 128, 32, uint32_t(T))
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc setComputePipelineState:dn];
        [enc setBuffer:b_ex_h_all offset:0 atIndex:0];
        [enc setBuffer:b_exp_pool offset:0 atIndex:1];
        [enc setBuffer:b_sh_y offset:0 atIndex:2];
        [enc setBuffer:b_sh_gate offset:0 atIndex:3];
        [enc setBuffer:b_branch offset:0 atIndex:4];
        [enc setBuffer:b_route_params offset:off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T <= 2 ? kHidden / 8 : kHidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_lm_argmax(id<MTLComputeCommandEncoder> enc, int T) {
        encode_hc(enc, final_mixer, b_hyper, b_mixed, nil, T);
        encode_qmv(enc, lm_head, b_mixed, b_logits, T);
        uint32_t vocab = kVocab;
        [enc setComputePipelineState:p_argmax_conf];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_argmax_ids offset:0 atIndex:1];
        [enc setBuffer:b_argmax_probs offset:0 atIndex:2];
        [enc setBytes:&vocab length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(uint32_t(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Stage 2 pipelined forward (no checkpoints). Per layer l the command buffer is:
    //   [partA(l) + signal router(l) unless fused into l-1] shared expert(l) | wait ready(l) | routed experts(l)
    //   hc write [partA(l+1) + signal router(l+1) | lm head + argmax]
    // and it is encoded and committed while the GPU still runs layer l-1. The CPU spins on router(l), resolves
    // slots, writes the params, then either signals ready(l) itself (all hits) or lets the miss IO signal it.
    void forward_40_pipe(const int32_t* toks, int T, bool compute_logits, StepTiming* timing, int32_t* out_argmax) {
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, sw_route = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0, total_pref_hits = 0, total_pref_issued = 0;
            const bool use_prefetch = (cur_prefk() > 0 && T <= 2);
            PrefetchState pref;
            id<MTLIOCommandBuffer> bank_pref_iocb[2] = {nil, nil};  // last prefetch into each staging bank
            begin_forward(T);
            io_lat_us.store(0);


            double t0 = now_ms();
            for (int b = 0; b < T; ++b) load_embed_into_hyper(toks[b], b);
            t_embed = now_ms() - t0;

            const uint64_t base = route_seq;
            route_seq += kLayers + 1;
            auto fused = [&](int l) { return l + 1 < kLayers && !layers[l + 1].has_ple; };
            auto partA = [&](id<MTLComputeCommandEncoder> enc, int nl) {
                int ai = attn_idx[nl];
                const LayerWeights* pred_after =
                    (use_prefetch && nl >= 1 && nl + 1 < kLayers && !layers[nl + 1].has_ple) ? &layers[nl + 1] : nullptr;
                encode_layer_partA(enc, layers[nl], gdn_idx[nl], ai >= 0 ? k_caches[ai] : nil, ai >= 0 ? v_caches[ai] : nil,
                                   b_hyper, pos, T, pred_after);
            };
            const bool use_split = split_moe && (T >= 2);
            std::vector<id<MTLCommandBuffer>> cbs;
            cbs.reserve(kLayers);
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
                [enc endEncoding];
                if (use_split) {
                    // Phase 0: immediately compute all RAM-hit experts WHILE NVMe streams misses in parallel!
                    [cb encodeWaitForEvent:hits_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 0);
                    [enc endEncoding];
                    // Phase 1: wait for miss IO, then accumulate remaining miss/prefetch experts into branch
                    [cb encodeWaitForEvent:ready_event value:base + l + 1];
                    enc = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc, l, T, 1);
                } else {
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
                    if (l == kLayers - 1 && compute_logits) encode_lm_argmax(enc, T);
                    [enc endEncoding];
                }
                [cb commit];
                cbs.push_back(cb);
            };
            // Wait for router(l). While the previous layer waits on disk IO the router is >0.5 ms away, so poll with
            // 10 us sleeps (a spinning P-core cost 3-7% decode speed in IO-bound runs: it competes with the GPU and
            // SSD for the laptop's power budget); when only GPU work is in front, spin for the lowest wake latency
            // (all-hit 30-33 ms/token spinning vs 34 ms polling vs 37 ms synchronous).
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
            for (int l = 0; l < kLayers; ++l) {
                @autoreleasepool {
                    wait_router(l, prev_io);
                    double sw_r0 = now_ms();

                    int req_exp[32];
                    float req_w[32];
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    for (int b = 0; b < T; ++b) router_top8(rlog + b * kExperts, req_exp + b * kTopK, req_w + b * kTopK);
                    SwReplay* swr = (T == 1) ? SwReplay::get() : nullptr;
                    if (swr) swr->take(l, req_exp, req_w);
                    int pred_cand_exp[16] = {};
                    int pred_cand_n = 0;
                    const bool want_next_pref = use_prefetch && (l >= 1) && (l + 1 < kLayers) && !layers[l + 1].has_ple;
                    if (want_next_pref) {
                        const float* prlog = static_cast<const float*>([b_pred_router contents]);
                        router_top_k_union(prlog, T, cur_prefk(), prefetch_tau, pred_cand_exp, pred_cand_n);
                    }
                    if (want_next_pref && swr && swr->pref_prec >= 0.0f) pred_cand_n = swr->predict_next(cur_prefk(), pred_cand_exp);

                    uint32_t slots[32] = {};
                    MoeExpertParamsTN mp_tn{};
                    int miss_exp[32] = {};
                    uint32_t miss_slots[32] = {};
                    int miss_count = 0, hit_count = 0, uniq_count = 0, pref_hits_l = 0, n_ready = 0;
                    bool need_wait_pref = false;
                    resolve_expert_slots_tn(l, req_exp, req_w, T, slots, (T >= 2 ? &mp_tn : nullptr),
                                            miss_exp, miss_slots, miss_count, hit_count, uniq_count,
                                            use_prefetch ? (l & 1) : -1, use_prefetch ? &pref : nullptr,
                                            &pref_hits_l, &need_wait_pref, &n_ready, (T == 1 ? req_w : nullptr),
                                            /*allow_tail_skip=*/(compute_logits && T <= 2));
                    write_route(l, T, req_exp, slots, req_w, mp_tn, uniq_count, n_ready, use_split);
                    sw_route += now_ms() - sw_r0;
                    total_hits += hit_count; total_lookups += uniq_count; total_uniq += uniq_count;
                    total_pref_hits += pref_hits_l;

                    const uint64_t rv = base + l + 1;
                    const bool wait_pref = need_wait_pref && pref.event_val > 0;
                    uint64_t miss_ev = 0;  // misses done (the next prefetch chains on this, as in the sync path)
                    if (miss_count > 0 || wait_pref) {
                        // Misses load first; the wait for this layer's prefetch comes after them, so miss IO never
                        // queues behind the prefetch (commands inside one IO command buffer run in order).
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
                        if (use_split) hits_event.signaledValue = rv;  // GPU starts Hit experts IMMEDIATELY while NVMe streams misses!
                        prev_io = true;
                    } else {
                        if (use_split) hits_event.signaledValue = rv;
                        ready_event.signaledValue = rv;
                        prev_io = false;
                    }

                    // Cross-layer prefetch for l+1, admitted into the cache (D2); chained after this layer's misses.
                    PrefetchState next_pref;
                    if (want_next_pref && pred_cand_n > 0) {
                        int nl = l + 1;
                        int next_bank_base = cache_slots + (nl & 1) * 16;
                        int np = 0, n_stage = 0;
                        for (int i = 0; i < pred_cand_n && np < cur_prefk(); ++i) {
                            int e = pred_cand_exp[i];
                            int key = nl * kExperts + e;
                            if (key_to_slot[key] >= 0) continue;
                            uint32_t busy[48];
                            int n_busy = 0;
                            for (int j = 0; j < T * kTopK; ++j) busy[n_busy++] = slots[j];
                            if (pref.layer == l) for (int j = 0; j < pref.count; ++j) busy[n_busy++] = pref.slots[j];
                            int cs = admit_to_cache(key, busy, n_busy);
                            next_pref.exp_ids[np] = e;
                            next_pref.slots[np] = cs >= 0 ? uint32_t(cs) : uint32_t(next_bank_base + n_stage++);
                            np++;
                        }
                        if (np > 0) {
                            // Waited here, after ready(l) is signalled, not at the end of the previous layer: the CPU
                            // must not be late for router(l+1) because of a (possibly unneeded) older prefetch.
                            id<MTLIOCommandBuffer> __strong& prev_in_bank = bank_pref_iocb[nl & 1];
                            if (prev_in_bank != nil) { [prev_in_bank waitUntilCompleted]; prev_in_bank = nil; }
                            id<MTLIOCommandBuffer> iocb_p = [io_queue commandBuffer];
                            if (prefetch_mode == 0 && miss_ev > 0) [iocb_p waitForEvent:io_event value:miss_ev];
                            for (int j = 0; j < np; ++j) {
                                uint64_t file_slot = (uint64_t(nl) * expert_num + uint64_t(next_pref.exp_ids[j])) % experts_total_slots;
                                load_expert_io(iocb_p, next_pref.slots[j], file_slot);
                            }
                            next_pref.event_val = ++pref_event_val;
                            [iocb_p signalEvent:pref_event value:next_pref.event_val];
                            [iocb_p commit];
                            next_pref.layer = nl; next_pref.count = np; next_pref.bank_base = next_bank_base;
                            next_pref.iocb = iocb_p;
                            bank_pref_iocb[nl & 1] = iocb_p;
                            total_pref_issued += np;
                        }
                    }

                    if (l == 0) {  // PLE rows for layer 1, before layer 1's command buffer is encoded
                        double tp0 = now_ms();
                        float* ple_out = static_cast<float*>([b_ple_emb contents]);
                        int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                        for (int b = 0; b < T; ++b) {
                            load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * kHidden);
                            h0 = h1; h1 = int64_t(toks[b]);
                        }
                        t_ple = now_ms() - tp0;
                    }

                    if (l + 1 < kLayers) encode_layer(l + 1);
                    pref = next_pref;
                }
            }
            [cbs.back() waitUntilCompleted];
            for (id<MTLIOCommandBuffer> b : bank_pref_iocb) if (b != nil) [b waitUntilCompleted];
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

    // Core 40-layer forward pass supporting T in {1, 2, 3, 4}!
    // For T>=2: cur_bank is READ-ONLY (S_before_t0), alt_bank gets S_after_t_{T-1}, replay trace holds 0..T-2!
    void forward_40(const int32_t* toks, int T, bool compute_logits,
                    StepCheckpoints* ckpts, StepTiming* timing,
                    int32_t* out_argmax) {
        if (pipelined && ckpts == nullptr) { forward_40_pipe(toks, T, compute_logits, timing, out_argmax); return; }
        @autoreleasepool {
            double t_start = now_ms();
            double t_embed = 0, t_ple = 0, t_io = 0, t_lm = 0;
            double sw_gpu_busy = 0, sw_route = 0; int sw_syncs = 0;
            int total_hits = 0, total_lookups = 0, total_uniq = 0;
            int total_pref_hits = 0, total_pref_issued = 0;
            const bool use_prefetch = (cur_prefk() > 0 && T <= 2 && ckpts == nullptr);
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

            // Pre-run layer 0 Part A
            {
                id<MTLCommandBuffer> cb0 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];
                encode_layer_partA(enc0, layers[0], gdn_idx[0], nil, nil, b_hyper, pos, T);
                [enc0 endEncoding];
                [cb0 commit];
                [cb0 waitUntilCompleted];
                sw_gpu_busy += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e3; sw_syncs++;
            }

            bool logits_already_computed = false;
            bool gpu_argmax_computed = false;

            // 2. 40 Decoder layers
            for (int l = 0; l < kLayers; ++l) {
                @autoreleasepool {
                    const auto& lw = layers[l];

                    double sw_r0 = now_ms();
                    int req_exp[32];
                    float req_w[32];
                    const float* rlog = static_cast<const float*>([b_router contents]);
                    for (int b = 0; b < T; ++b) {
                        router_top8(rlog + b * kExperts, req_exp + b * kTopK, req_w + b * kTopK);
                    }
                    SwReplay* swr = (T == 1) ? SwReplay::get() : nullptr;
                    if (swr) swr->take(l, req_exp, req_w);

                    // Read predicted router logits for layer l+1 BEFORE committing cb (which writes l+2!)
                    int pred_cand_exp[16] = {};
                    int pred_cand_n = 0;
                    const bool want_next_pref = use_prefetch && (l >= 1) && (l + 1 < kLayers) && !layers[l + 1].has_ple;
                    if (want_next_pref) {
                        const float* prlog = static_cast<const float*>([b_pred_router contents]);
                        router_top_k_union(prlog, T, cur_prefk(), prefetch_tau, pred_cand_exp, pred_cand_n);
                    }
                    if (want_next_pref && swr && swr->pref_prec >= 0.0f) pred_cand_n = swr->predict_next(cur_prefk(), pred_cand_exp);

                    uint32_t slots[32] = {};
                    MoeExpertParamsTN mp_tn{};
                    int miss_exp[32] = {};
                    uint32_t miss_slots[32] = {};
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
                    id<MTLComputeCommandEncoder> enc_sh = [cb computeCommandEncoder];
                    encode_shared_expert(enc_sh, lw, T);
                    [enc_sh endEncoding];

                    if (need_wait_pref && pref.event_val > 0) [cb encodeWaitForEvent:pref_event value:pref.event_val];
                    if (wait_ev > 0) [cb encodeWaitForEvent:io_event value:wait_ev];

                    id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
                    encode_routed_experts_phase(enc2, l, T, 0);

                    encode_hc_write(enc2, b_hyper, b_branch, b_inj, T);

                    bool fuse_next = (l + 1 < kLayers) && !layers[l + 1].has_ple && (ckpts == nullptr);
                    bool fuse_lm = (l == kLayers - 1) && compute_logits && (ckpts == nullptr);
                    if (fuse_next) {
                        int nl = l + 1;
                        int ai = attn_idx[nl];
                        const LayerWeights* pred_after_nl =
                            (use_prefetch && nl >= 1 && nl + 1 < kLayers && !layers[nl + 1].has_ple) ? &layers[nl + 1] : nullptr;
                        encode_layer_partA(enc2, layers[nl], gdn_idx[nl],
                                           ai >= 0 ? k_caches[ai] : nil,
                                           ai >= 0 ? v_caches[ai] : nil,
                                           b_hyper, pos, T, pred_after_nl);
                    } else if (fuse_lm) {
                        encode_lm_argmax(enc2, T);
                        logits_already_computed = true;
                        gpu_argmax_computed = true;
                    }
                    [enc2 endEncoding];
                    [cb commit];

                    // Launch cross-layer speculative prefetch for layer l+1 into disjoint bank (l+1)&1
                    // Hardware-chained right after wait_ev so urgent layer-l misses never contend on NVMe!
                    PrefetchState next_pref;
                    if (want_next_pref && pred_cand_n > 0) {
                        int nl = l + 1;
                        int next_bank_base = cache_slots + (nl & 1) * 16;
                        int np = 0;
                        int n_stage = 0;
                        for (int i = 0; i < pred_cand_n && np < cur_prefk(); ++i) {
                            int e = pred_cand_exp[i];
                            int key = nl * kExperts + e;
                            if (key_to_slot[key] >= 0) continue; // already cached
                            // Stage 1: prefetch goes through the same admission as a miss, zero-copy into the
                            // cache slot (Stage 0 found staged prefetches never entered the pool).
                            uint32_t busy[48];
                            int n_busy = 0;
                            for (int j = 0; j < T * kTopK; ++j) busy[n_busy++] = slots[j];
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
                            next_pref.bank_base = next_bank_base;
                            next_pref.iocb = iocb_p;
                            total_pref_issued += np;
                        }
                    }

                    // While GPU runs layer 0, load PLE rows for layer 1 (supports T=1..4!)
                    if (l == 0) {
                        double tp0 = now_ms();
                        float* ple_out = static_cast<float*>([b_ple_emb contents]);
                        int64_t h0 = ple_hist[0], h1 = ple_hist[1];
                        for (int b = 0; b < T; ++b) {
                            load_ple_one(h0, h1, toks[b], ple_out + size_t(b) * kHidden);
                            h0 = h1;
                            h1 = int64_t(toks[b]);
                        }
                        t_ple = now_ms() - tp0;
                    }

                    // Honest IO accounting: wait for BOTH needed prefetch IO and miss IO so prefetch stalls
                    // are attributed to t_io instead of inflating gpu_ms!
                    if (need_wait_pref && pref.iocb != nil) {
                        [pref.iocb waitUntilCompleted];
                        pref.iocb = nil;
                    }
                    if (iocb != nil) {
                        [iocb waitUntilCompleted];
                    }
                    if (iocb != nil || need_wait_pref) {
                        t_io += now_ms() - tio0;
                    }
                    [cb waitUntilCompleted];
                    sw_gpu_busy += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; sw_syncs++;
                    // Ensure previous layer's prefetch buffer is 100% idle before its bank is reused on l+2
                    if (pref.iocb != nil) {
                        [pref.iocb waitUntilCompleted];
                        pref.iocb = nil;
                    }
                    pref = next_pref;

                    if (ckpts && (l == 0 || l == 1 || l == 2 || l == 3 || l == 39)) {
                        float* hp = static_cast<float*>([b_hyper contents]);
                        std::vector<float> v(hp, hp + 8);
                        if (l == 0) ckpts->layer0 = v;
                        else if (l == 1) ckpts->layer1 = v;
                        else if (l == 2) ckpts->layer2 = v;
                        else if (l == 3) ckpts->layer3 = v;
                        else if (l == 39) ckpts->layer39 = v;
                    }

                    if (l + 1 < kLayers && !fuse_next) {
                        int nl = l + 1;
                        int ai = attn_idx[nl];
                        const LayerWeights* pred_after_nl =
                            (use_prefetch && nl >= 1 && nl + 1 < kLayers && !layers[nl + 1].has_ple) ? &layers[nl + 1] : nullptr;
                        id<MTLCommandBuffer> cba = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enca = [cba computeCommandEncoder];
                        encode_layer_partA(enca, layers[nl], gdn_idx[nl],
                                           ai >= 0 ? k_caches[ai] : nil,
                                           ai >= 0 ? v_caches[ai] : nil,
                                           b_hyper, pos, T, pred_after_nl);
                        [enca endEncoding];
                        [cba commit];
                        [cba waitUntilCompleted];
                        sw_gpu_busy += (cba.GPUEndTime - cba.GPUStartTime) * 1e3; sw_syncs++;
                    }
                }
            }

            if (compute_logits) {
                if (!logits_already_computed) {
                    double tlm0 = now_ms();
                    id<MTLCommandBuffer> cbf = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> encf = [cbf computeCommandEncoder];
                    encode_hc(encf, final_mixer, b_hyper, b_mixed, nil, T);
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
                        out_argmax[b] = argmax_logits(lg + b * kVocab, (b == 0 && ckpts) ? &ckpts->top5 : nullptr);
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
            impl_->b_route_params = impl_->make_shared((kLayers + 1) * 2 * Impl::kRouteStride);
            impl_->b_route_indirect = impl_->make_shared((kLayers + 1) * 2 * 16);
            impl_->pipelined = getenv("UNDERTOW_SYNC") == nullptr;
            impl_->split_moe = getenv("UNDERTOW_SPLIT_MOE") != nullptr; // opt-in: measured -4.7% on M5 due to extra event/launch overhead
            impl_->allow_draft_zero = getenv("UNDERTOW_NO_SPEC_GOV") == nullptr;
            if (const char* tsr = getenv("UNDERTOW_TAIL_SKIP_RANK")) {
                impl_->tail_skip_rank = std::max(4, std::min(kTopK, atoi(tsr)));
            }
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
            impl_->p_attn_sdpa       = make_pipe("attn_sdpa_gate");
            impl_->p_swiglu          = make_pipe("swiglu_mul");
            impl_->p_argmax_conf     = make_pipe("argmax_conf_tn");

            // Parse manifest.json
            NSString* mpath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"manifest.json"];
            NSData* mdata = [NSData dataWithContentsOfFile:mpath options:0 error:&err];
            if (!mdata) { error_out = "Cannot read manifest.json"; return false; }
            NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
            if (![manifest isKindOfClass:[NSDictionary class]]) { error_out = "Invalid manifest.json"; return false; }

            NSDictionary* tcfg = manifest[@"text_config"];
            impl_->eos_id = [tcfg[@"eos_token_id"] intValue];

            NSDictionary* res_meta = manifest[@"resident"];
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
            NSDictionary* em = manifest[@"embed"];
            impl_->embed_row_bytes = [em[@"row_bytes"] unsignedLongLongValue];
            impl_->embed_w_bytes = [em[@"weight_bytes"] unsignedLongLongValue];
            impl_->embed_s_bytes = [em[@"scales_bytes"] unsignedLongLongValue];
            NSString* epath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"embed.bin"];
            impl_->embed_fd = open(epath.UTF8String, O_RDONLY);
            if (impl_->embed_fd < 0) { error_out = "Cannot open embed.bin"; return false; }
            fcntl(impl_->embed_fd, F_NOCACHE, 1);
            { struct stat st{}; fstat(impl_->embed_fd, &st); impl_->embed_num_rows = std::max<uint64_t>(1, uint64_t(st.st_size) / impl_->embed_row_bytes); }

            NSDictionary* pm = manifest[@"ple"];
            impl_->ple_row_bytes = [pm[@"row_bytes"] unsignedLongLongValue];
            impl_->ple_w_bytes = [pm[@"weight_bytes"] unsignedLongLongValue];
            impl_->ple_s_bytes = [pm[@"scales_bytes"] unsignedLongLongValue];
            NSString* ppath = [@(bundle_dir.c_str()) stringByAppendingPathComponent:@"ple.bin"];
            impl_->ple_fd = open(ppath.UTF8String, O_RDONLY);
            if (impl_->ple_fd < 0) { error_out = "Cannot open ple.bin"; return false; }
            fcntl(impl_->ple_fd, F_NOCACHE, 1);
            { struct stat st{}; fstat(impl_->ple_fd, &st); impl_->ple_num_rows = std::max<uint64_t>(1, uint64_t(st.st_size) / impl_->ple_row_bytes); }

            NSDictionary* xm = manifest[@"experts"];
            impl_->expert_bytes = [xm[@"expert_bytes"] unsignedLongLongValue];
            impl_->expert_num = [xm[@"num_experts"] intValue];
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
                    NSArray* cfields = cf_dict[@"fields"];
                    for (int i = 0; i < 9 && i < (int)[cfields count]; ++i) {
                        impl_->cf[i].offset = [cfields[i][@"offset"] unsignedLongLongValue];
                        impl_->cf[i].nbytes = [cfields[i][@"nbytes"] unsignedLongLongValue];
                    }
                }
            }
            // undertow stage0: on macOS MTLIO reads fill the unified buffer cache unless the file is marked
            // F_GLOBAL_NOCACHE (measured: +2.1 GiB page cache per 60 GB read without it, 0 with it, same GB/s).
            if (!getenv("UNDERTOW_PAGECACHE")) { int gfd = open(xpath.UTF8String, O_RDONLY); if (gfd >= 0) fcntl(gfd, F_GLOBAL_NOCACHE, 1); }
            impl_->experts_handle = [impl_->device newIOFileHandleWithURL:[NSURL fileURLWithPath:xpath] error:&err];
            if (!impl_->experts_handle) { error_out = "newIOFileHandle failed"; return false; }
            MTLIOCommandQueueDescriptor* iod = [MTLIOCommandQueueDescriptor new];
            iod.type = MTLIOCommandQueueTypeConcurrent;
            iod.priority = MTLIOPriorityHigh;
            iod.maxCommandBufferCount = 8;
            impl_->io_queue = [impl_->device newIOCommandQueueWithDescriptor:iod error:&err];
            if (!impl_->io_queue) { error_out = "newIOCommandQueue failed"; return false; }
            if (const char* pm = getenv("Q4MOB_PREF_MODE")) impl_->prefetch_mode = atoi(pm);
            if (const char* pt = getenv("Q4MOB_PREF_TAU"))  impl_->prefetch_tau = float(atof(pt));

            // Bind layers 0..39
            NSArray* ltypes = tcfg[@"layer_types"];
            int g_count = 0, a_count = 0;
            for (int l = 0; l < kLayers; ++l) {
                auto& lw = impl_->layers[l];
                std::string lp = "language_model.model.layers." + std::to_string(l);
                lw.is_linear = [ltypes[l] isEqualToString:@"linear_attention"];
                lw.has_ple = (l == 1);
                lw.attn_hc = impl_->load_hc(lp + ".attn_hyper_connection", true);
                lw.mlp_hc = impl_->load_hc(lp + ".mlp_hyper_connection", true);
                if (lw.is_linear) {
                    impl_->gdn_idx[l] = g_count++;
                    impl_->attn_idx[l] = -1;
                    std::string gp = lp + ".linear_attn";
                    lw.gdn.qkv = impl_->load_qproj(gp + ".in_proj_qkv", kGdnC, kHidden);
                    lw.gdn.z   = impl_->load_qproj(gp + ".in_proj_z", kGdnV, kHidden);
                    lw.gdn.b   = impl_->load_qproj(gp + ".in_proj_b", kGdnHV, kHidden);
                    lw.gdn.a   = impl_->load_qproj(gp + ".in_proj_a", kGdnHV, kHidden);
                    lw.gdn.out = impl_->load_qproj(gp + ".out_proj", kHidden, kGdnV);
                    lw.gdn.conv_w  = impl_->must_loc(gp + ".conv1d.weight");
                    lw.gdn.A_log   = impl_->must_loc(gp + ".A_log");
                    lw.gdn.dt_bias = impl_->must_loc(gp + ".dt_bias");
                    lw.gdn.norm_w  = impl_->must_loc(gp + ".norm.weight");
                } else {
                    impl_->attn_idx[l] = a_count++;
                    impl_->gdn_idx[l] = -1;
                    std::string ap = lp + ".self_attn";
                    lw.attn.q = impl_->load_qproj(ap + ".q_proj", kAttnQHeads * kAttnHeadDim * 2, kHidden);
                    lw.attn.k = impl_->load_qproj(ap + ".k_proj", kAttnKVHeads * kAttnHeadDim, kHidden);
                    lw.attn.v = impl_->load_qproj(ap + ".v_proj", kAttnKVHeads * kAttnHeadDim, kHidden);
                    lw.attn.o = impl_->load_qproj(ap + ".o_proj", kHidden, kAttnQHeads * kAttnHeadDim);
                    lw.attn.q_norm = impl_->must_loc(ap + ".q_norm.weight");
                    lw.attn.k_norm = impl_->must_loc(ap + ".k_norm.weight");
                }
                std::string mp = lp + ".mlp";
                lw.moe.gate_bf16 = impl_->must_loc(mp + ".gate.weight");
                lw.moe.shared_gate = impl_->load_qproj(mp + ".shared_expert.gate_proj", kSharedInter, kHidden);
                lw.moe.shared_up   = impl_->load_qproj(mp + ".shared_expert.up_proj", kSharedInter, kHidden);
                lw.moe.shared_down = impl_->load_qproj(mp + ".shared_expert.down_proj", kHidden, kSharedInter);
                lw.moe.shared_expert_gate = impl_->load_qproj(mp + ".shared_expert_gate", 1, kHidden);
            }

            // PLE metadata
            {
                std::string pp = "language_model.model.layers.1.ple";
                impl_->ple.key_proj   = impl_->load_qproj(pp + ".key_proj", kHCWidth, kHidden);
                impl_->ple.value_proj = impl_->load_qproj(pp + ".value_proj", kHidden, kHidden);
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

            impl_->final_mixer = impl_->load_hc("language_model.model.hyper_connection_mixer", false);
            impl_->lm_head = impl_->load_qproj("language_model.lm_head", kVocab, kHidden);

            // Bind MTP module if enabled
            impl_->mtp.enabled = use_mtp;
            if (use_mtp) {
                impl_->mtp.pre_fc_norm_embedding = impl_->must_loc("mtp.pre_fc_norm_embedding.weight");
                impl_->mtp.pre_fc_norm_hidden    = impl_->must_loc("mtp.pre_fc_norm_hidden.weight");
                impl_->mtp.fc_embedding          = impl_->load_qproj("mtp.fc_embedding", kHidden, kHidden);
                impl_->mtp.fc_hidden             = impl_->load_qproj("mtp.fc_hidden", kHidden, kHidden);
                impl_->mtp.final_mixer           = impl_->load_hc("mtp.hyper_connection_mixer", false);

                auto& ml = impl_->mtp.layer;
                ml.is_linear = false;
                ml.has_ple = false;
                ml.attn_hc = impl_->load_hc("mtp.layers.0.attn_hyper_connection", true);
                ml.mlp_hc  = impl_->load_hc("mtp.layers.0.mlp_hyper_connection", true);
                ml.attn.q  = impl_->load_qproj("mtp.layers.0.self_attn.q_proj", kAttnQHeads * kAttnHeadDim * 2, kHidden);
                ml.attn.k  = impl_->load_qproj("mtp.layers.0.self_attn.k_proj", kAttnKVHeads * kAttnHeadDim, kHidden);
                ml.attn.v  = impl_->load_qproj("mtp.layers.0.self_attn.v_proj", kAttnKVHeads * kAttnHeadDim, kHidden);
                ml.attn.o  = impl_->load_qproj("mtp.layers.0.self_attn.o_proj", kHidden, kAttnQHeads * kAttnHeadDim);
                ml.attn.q_norm = impl_->must_loc("mtp.layers.0.self_attn.q_norm.weight");
                ml.attn.k_norm = impl_->must_loc("mtp.layers.0.self_attn.k_norm.weight");
                ml.moe.gate_bf16 = impl_->must_loc("mtp.layers.0.mlp.gate.weight");
                ml.moe.shared_gate = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.gate_proj", kSharedInter, kHidden);
                ml.moe.shared_up   = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.up_proj", kSharedInter, kHidden);
                ml.moe.shared_down = impl_->load_qproj("mtp.layers.0.mlp.shared_expert.down_proj", kHidden, kSharedInter);
                ml.moe.shared_expert_gate = impl_->load_qproj("mtp.layers.0.mlp.shared_expert_gate", 1, kHidden);
            }

            // Allocate ping-pong state buffers (FP16 GDN states: 30 MiB x 2 banks = 60 MiB total!)
            for (int bank = 0; bank < 2; ++bank) {
                impl_->ple_conv_state[bank] = impl_->make_shared(9 * kHCWidth * sizeof(float));
                for (int i = 0; i < g_count; ++i) {
                    impl_->gdn_conv_states[bank].push_back(impl_->make_shared(3 * kGdnC * sizeof(float)));
                    impl_->gdn_states[bank].push_back(impl_->make_shared(size_t(kGdnHV) * 128 * 128 * sizeof(uint16_t)));
                }
            }
            // Zero-Extra-RAM T<=4 replay trace buffers (2.9 MiB total vs +60 MiB for extra GDN banks!)
            impl_->b_ple_trace      = impl_->make_shared(3 * kHCWidth * sizeof(float));
            impl_->b_gdn_qkv_trace  = impl_->make_shared(size_t(g_count) * 3 * kGdnC * sizeof(uint16_t));
            impl_->b_gdn_conv_trace = impl_->make_shared(size_t(g_count) * 3 * kGdnC * sizeof(uint16_t));
            impl_->b_gdn_ab_trace   = impl_->make_shared(size_t(g_count) * 3 * 64 * sizeof(float));

            size_t kv_bytes = size_t(kAttnKVHeads) * max_seq_len * kAttnHeadDim * sizeof(uint16_t);
            for (int i = 0; i < a_count; ++i) {
                impl_->k_caches.push_back(impl_->make_shared(kv_bytes));
                impl_->v_caches.push_back(impl_->make_shared(kv_bytes));
            }
            if (use_mtp) {
                impl_->mtp_k_cache = impl_->make_shared(kv_bytes);
                impl_->mtp_v_cache = impl_->make_shared(kv_bytes);
            }

            // Scratch buffers (sized for kMaxT = 4!)
            impl_->b_hyper = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_normed = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_mix_low = impl_->make_shared(kMaxT * kLowrank * 4);
            impl_->b_mix_up = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_inj = impl_->make_shared(kMaxT * kHC * 4);
            impl_->b_mixed = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_mixed_had = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_branch = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_ple_emb = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_ple_k = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_ple_q = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_ple_v = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_ple_gv = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_ple_gn = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_qkv = impl_->make_shared(kMaxT * kGdnC * 4);
            impl_->b_conv_out = impl_->make_shared(kMaxT * kGdnC * 4);
            impl_->b_z = impl_->make_shared(kMaxT * kGdnV * 4);
            impl_->b_a = impl_->make_shared(kMaxT * kGdnHV * 4);
            impl_->b_b = impl_->make_shared(kMaxT * kGdnHV * 4);
            impl_->b_gdn_y = impl_->make_shared(kMaxT * kGdnV * 4);
            impl_->b_q_proj = impl_->make_shared(kMaxT * kAttnQHeads * kAttnHeadDim * 2 * 4);
            impl_->b_q = impl_->make_shared(kMaxT * kAttnQHeads * kAttnHeadDim * 4);
            impl_->b_gate = impl_->make_shared(kMaxT * kAttnQHeads * kAttnHeadDim * 4);
            impl_->b_k = impl_->make_shared(kMaxT * kAttnKVHeads * kAttnHeadDim * 4);
            impl_->b_v = impl_->make_shared(kMaxT * kAttnKVHeads * kAttnHeadDim * 4);
            impl_->b_attn_out = impl_->make_shared(kMaxT * kAttnQHeads * kAttnHeadDim * 4);
            impl_->b_router = impl_->make_shared(kMaxT * kExperts * 4);
            impl_->b_pred_mixed = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_pred_router = impl_->make_shared(kMaxT * kExperts * 4);
            impl_->b_sh_g = impl_->make_shared(kMaxT * kSharedInter * 4);
            impl_->b_sh_u = impl_->make_shared(kMaxT * kSharedInter * 4);
            impl_->b_sh_h = impl_->make_shared(kMaxT * kSharedInter * 4);
            impl_->b_sh_y = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_sh_gate = impl_->make_shared(64);
            impl_->b_ex_h_all = impl_->make_shared(32 * kMaxT * kMoeInter * 4);
            impl_->b_logits = impl_->make_shared(kMaxT * kVocab * 4);
            impl_->b_argmax_ids = impl_->make_shared(kMaxT * sizeof(int32_t));
            impl_->b_argmax_probs = impl_->make_shared(kMaxT * sizeof(float));
            impl_->b_mtp_emb = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_mtp_enorm = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_mtp_eproj = impl_->make_shared(kMaxT * kHidden * 4);
            impl_->b_mtp_hnorm = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_mtp_hproj = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_mtp_hyper = impl_->make_shared(kMaxT * kHCWidth * 4);
            impl_->b_mtp_chain_h = impl_->make_shared(kHCWidth * 4);
            impl_->b_saved_hyper = impl_->make_shared(kMaxT * kHCWidth * 4);

            // Expert cache pool (cache_slots persistent + 16 transient staging slots for T=2)
            size_t total_pool_slots = size_t(impl_->cache_slots + Impl::kStagingSlots);
            {
                // Pool on our own anonymous VM wrapped zero-copy as a Metal buffer: slot pages can then be
                // released to the OS (madvise) when the governor shrinks the cache. Slot size is a 16 KiB multiple.
                size_t pg = size_t(getpagesize());
                size_t bytes = (total_pool_slots * impl_->expert_bytes + pg - 1) / pg * pg;
                void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
                if (mem == MAP_FAILED) { error_out = "mmap expert pool failed"; return false; }
                impl_->pool_mem = static_cast<uint8_t*>(mem);
                impl_->b_exp_pool = [impl_->device newBufferWithBytesNoCopy:mem length:bytes
                                                                    options:MTLResourceStorageModeShared
                                                                deallocator:^(void* p, NSUInteger n) { munmap(p, n); }];
            }
            if (!impl_->b_exp_pool) { error_out = "Failed to allocate expert pool MTLBuffer"; return false; }
            impl_->slot_key.assign(impl_->cache_slots, -1);
            impl_->slot_stamp.assign(impl_->cache_slots, 0);
            impl_->active_slots = impl_->cache_slots;
            if (getenv("UNDERTOW_RAM_GOVERNOR") && impl_->cache_slots > 0) {
                undertow::MemoryGovernor::Config gc;
                gc.cap_slots = impl_->cache_slots;
                gc.min_slots = std::min(128, impl_->cache_slots);
                gc.slot_gib = double(impl_->expert_bytes) / 1073741824.0;
                int init = undertow::MemoryGovernor::initial_slots(gc);
                impl_->governor = std::make_unique<undertow::MemoryGovernor>(gc, init);
                impl_->active_slots = init;
                if (init < impl_->cache_slots)
                    madvise(impl_->pool_mem + size_t(init) * impl_->expert_bytes,
                            size_t(impl_->cache_slots - init) * impl_->expert_bytes, MADV_FREE_REUSABLE);
                impl_->governor->start();
            }
            impl_->choose_policy();
            impl_->key_to_slot.fill(-1);
            impl_->key_freq.fill(0);
            impl_->session_freq.fill(0);
            impl_->key_last_tok.fill(0);
            impl_->total_steps_seen = 0;
            if (const char* ep = getenv("UNDERTOW_PROFILE_PATH")) {
                impl_->profile_path = ep;
            } else {
                impl_->profile_path = bundle_dir + "/expert_profile.bin";
            }
            impl_->warm_start_from_profile();

            reset_state();
            return true;
        } catch (const std::exception& e) {
            error_out = e.what();
            return false;
        }
    }
}

void Engine::reset_state() {
    impl_->pos = 0;
    impl_->mtp_pos = 0;
    impl_->cur_bank = 0;
    impl_->ple_hist = {int64_t(impl_->eos_id), int64_t(impl_->eos_id)};
    impl_->tok_history.clear();
    for (int bank = 0; bank < 2; ++bank) {
        std::memset([impl_->ple_conv_state[bank] contents], 0, [impl_->ple_conv_state[bank] length]);
        for (auto b : impl_->gdn_conv_states[bank]) std::memset([b contents], 0, [b length]);
        for (auto b : impl_->gdn_states[bank]) std::memset([b contents], 0, [b length]);
    }
    for (auto b : impl_->k_caches) std::memset([b contents], 0, [b length]);
    for (auto b : impl_->v_caches) std::memset([b contents], 0, [b length]);
    if (impl_->mtp_k_cache) std::memset([impl_->mtp_k_cache contents], 0, [impl_->mtp_k_cache length]);
    if (impl_->mtp_v_cache) std::memset([impl_->mtp_v_cache contents], 0, [impl_->mtp_v_cache length]);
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

int32_t Engine::prefill_and_draft_n(const std::vector<int32_t>& prompt_ids,
                                    int32_t out_drafts[3],
                                    int& out_num_drafts,
                                    int max_drafts,
                                    StepTiming* timing) {
    out_drafts[0] = -1; out_drafts[1] = -1; out_drafts[2] = -1;
    out_num_drafts = 0;
    if (max_drafts <= 0) { impl_->ensure_knobs(true); max_drafts = impl_->tuner.value(impl_->knob_drafts); }
    if (prompt_ids.empty()) return -1;
    if (timing) *timing = StepTiming{};
    const size_t N = prompt_ids.size();
    int32_t first_tok = -1;
    double mtp_ms = 0.0;

    // Stage 4A: Prefill in T=4 chunks (~2x faster TTFT!) while priming MTP KV cache cleanly!
    size_t i = 0;
    while (i < N) {
        int C = int(std::min<size_t>(kMaxT, N - i));
        int avail = impl_->max_seq - impl_->pos - 1;
        if (avail <= 0) break;
        if (C > avail) C = avail;
        bool last_chunk = (i + size_t(C) == N);

        int32_t chunk[4] = {};
        for (int b = 0; b < C; ++b) chunk[b] = prompt_ids[i + size_t(b)];
        int32_t am[4] = {-1, -1, -1, -1};
        impl_->forward_40(chunk, C, last_chunk, nullptr, timing, am);
        impl_->commit_state_tn(C, C, chunk);

        if (last_chunk) first_tok = am[C - 1];

        if (impl_->mtp.enabled) {
            std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], size_t(C) * kHCWidth * sizeof(float));
            const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
            int32_t mtp_next[4] = {};
            for (int b = 0; b < C - 1; ++b) mtp_next[b] = prompt_ids[i + size_t(b) + 1];
            mtp_next[C - 1] = last_chunk ? first_tok : prompt_ids[i + size_t(C)];
            float conf0 = 0.0f;
            int32_t d0 = impl_->run_mtp(sh, mtp_next, C, /*advance_pos=*/true, /*pos_offset=*/0, last_chunk, conf0, mtp_ms);
            if (last_chunk && d0 >= 0) {
                impl_->extend_drafts(first_tok, d0, conf0, max_drafts, out_drafts, out_num_drafts, mtp_ms);
            }
        }
        i += size_t(C);
    }
    if (timing) {
        timing->mtp_ms += mtp_ms;
        timing->total_ms += mtp_ms;
    }
    return first_tok;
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

int Engine::step_mtp_n(int32_t cur_tok,
                       const int32_t* drafts,
                       int num_drafts,
                       int32_t out_toks[4],
                       int32_t out_next_drafts[3],
                       int& out_next_num_drafts,
                       int& out_accepted_drafts,
                       int max_drafts,
                       StepTiming* timing) {
    if (timing) *timing = StepTiming{};
    const bool auto_drafts = max_drafts <= 0;  // draft depth chosen by the online tuner
    impl_->ensure_knobs(auto_drafts);
    if (auto_drafts) max_drafts = impl_->tuner.value(impl_->knob_drafts);
    const double t_step0 = now_ms();
    for (int i = 0; i < 4; ++i) out_toks[i] = -1;
    for (int i = 0; i < 3; ++i) out_next_drafts[i] = -1;
    out_next_num_drafts = 0;
    out_accepted_drafts = 0;

    int clamped_d = std::max(0, std::min(std::min(num_drafts, 3), max_drafts));
    while (clamped_d > 0 && impl_->pos + 1 + clamped_d >= impl_->max_seq) clamped_d--;

    if (!impl_->mtp.enabled || !drafts || clamped_d <= 0) {
        out_toks[0] = step(cur_tok, true, nullptr, timing);
        if (impl_->mtp.enabled && out_toks[0] >= 0) {
            // Keep MTP KV cache synced via MoE-free PartA pass; if tuner wants drafts>=1 next step, also draft now!
            std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], kHCWidth * sizeof(float));
            const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);
            double mtp_ms = 0.0;
            float conf0 = 0.0f;
            bool is_end = (out_toks[0] == 248046 || out_toks[0] == impl_->eos_id);
            bool want_draft = !is_end && (max_drafts > 0) && (impl_->pos + 2 < impl_->max_seq);
            int32_t d0 = impl_->run_mtp(sh, out_toks, 1, /*advance_pos=*/true, /*pos_offset=*/0, want_draft, conf0, mtp_ms);
            if (want_draft && d0 >= 0) {
                impl_->extend_drafts(out_toks[0], d0, conf0, max_drafts, out_next_drafts, out_next_num_drafts, mtp_ms);
            }
            if (timing) { timing->mtp_ms += mtp_ms; timing->total_ms += mtp_ms; }
        }
        impl_->tuner.record(1, now_ms() - t_step0);
        return 1;
    }

    int T = 1 + clamped_d; // 2..4
    int32_t in_toks[4] = {cur_tok, -1, -1, -1};
    for (int k = 0; k < clamped_d; ++k) in_toks[1 + k] = drafts[k];

    int32_t am[4] = {-1, -1, -1, -1};
    impl_->forward_40(in_toks, T, true, nullptr, timing, am);

    std::memcpy([impl_->b_saved_hyper contents], [impl_->b_hyper contents], size_t(T) * kHCWidth * sizeof(float));
    const float* sh = static_cast<const float*>([impl_->b_saved_hyper contents]);

    auto is_stop = [&](int32_t t) { return t == 248046 || t == impl_->eos_id; };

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

    // Advance real MTP KV cache by `emitted` tokens & produce next 1..max_drafts drafts
    double mtp_ms = 0.0;
    float conf0 = 0.0f;
    bool want_draft = !hit_stop && (impl_->pos + 2 < impl_->max_seq);
    int32_t d0 = impl_->run_mtp(sh, out_toks, emitted, /*advance_pos=*/true, /*pos_offset=*/0, want_draft, conf0, mtp_ms);
    if (want_draft && d0 >= 0) {
        impl_->extend_drafts(out_toks[emitted - 1], d0, conf0, max_drafts, out_next_drafts, out_next_num_drafts, mtp_ms);
    }

    if (timing) {
        timing->mtp_ms += mtp_ms;
        timing->total_ms += mtp_ms;
    }
    impl_->tuner.record(emitted, now_ms() - t_step0);
    return emitted;
}

void Engine::set_prefetch_k(int k) {
    impl_->prefetch_k = std::max(-1, std::min(k, int(Impl::kPrefMax)));
}

int Engine::prefetch_k() const {
    return impl_->prefetch_k;
}

void Engine::set_tail_skip_rank(int rank) {
    impl_->tail_skip_rank = std::max(4, std::min(kTopK, rank));
}

int Engine::tail_skip_rank() const {
    return impl_->tail_skip_rank;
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
int Engine::governor_shrinks() const { return impl_->governor ? impl_->governor->shrinks() : 0; }
int Engine::governor_grows() const { return impl_->governor ? impl_->governor->grows() : 0; }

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

int32_t Engine::eos_token_id() const {
    return impl_->eos_id;
}

}  // namespace q4mob
