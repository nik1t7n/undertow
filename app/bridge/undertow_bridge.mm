#import <Foundation/Foundation.h>
#include "undertow_bridge.h"
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct UtowEngineHandle {
    q4mob::Engine engine;
    int cap_slots = 1024;
};

struct UtowTokenizerHandle {
    q4mob::Tokenizer tok;
};

static void fill_stats(const q4mob::StepTiming& tm, UtowStepStats* out) {
    if (!out) return;
    out->total_ms        = tm.total_ms;
    out->expert_io_ms    = tm.expert_io_ms;
    out->gpu_ms          = tm.gpu_ms;
    out->gpu_busy_ms     = tm.gpu_busy_ms;
    out->mtp_ms          = tm.mtp_ms;
    out->cache_hits      = tm.cache_hits;
    out->cache_total     = tm.cache_total;
    out->prefetch_hits   = tm.prefetch_hits;
    out->prefetch_issued = tm.prefetch_issued;
    out->unique_experts  = tm.unique_experts;
}

int utow_thermal_state(void) {
    switch ([NSProcessInfo processInfo].thermalState) {
        case NSProcessInfoThermalStateNominal: return 0;
        case NSProcessInfoThermalStateFair:    return 1;
        case NSProcessInfoThermalStateSerious: return 2;
        default:                               return 3;
    }
}

UtowEngineHandle* utow_create(void) {
    return new UtowEngineHandle();
}

void utow_destroy(UtowEngineHandle* h) {
    delete h;
}

int utow_load(UtowEngineHandle* h,
              const char* bundle_dir,
              const char* metal_path,
              int max_seq,
              int cache_cap_slots,
              int enable_mtp,
              int enable_governor,
              char* err_buf,
              int err_cap) {
    if (!h || !bundle_dir || !metal_path) return 0;
    if (enable_governor) {
        setenv("UNDERTOW_RAM_GOVERNOR", "1", 1);
    } else {
        unsetenv("UNDERTOW_RAM_GOVERNOR");
    }
    h->cap_slots = cache_cap_slots;
    std::string err;
    bool ok = h->engine.load(bundle_dir, metal_path, max_seq, err, cache_cap_slots, enable_mtp != 0);
    if (!ok && err_buf && err_cap > 0) {
        std::snprintf(err_buf, size_t(err_cap), "%s", err.c_str());
    }
    return ok ? 1 : 0;
}

void utow_reset(UtowEngineHandle* h) {
    if (h) h->engine.reset_state();
}

void utow_set_prefetch_k(UtowEngineHandle* h, int k) {
    if (h) h->engine.set_prefetch_k(k);
}

void utow_set_tail_skip_rank(UtowEngineHandle* h, int rank) {
    if (h) h->engine.set_tail_skip_rank(rank);
}

void utow_save_expert_profile(UtowEngineHandle* h) {
    if (h) h->engine.save_expert_profile();
}

int32_t utow_step(UtowEngineHandle* h,
                  int32_t token_id,
                  int compute_logits,
                  UtowStepStats* out_stats) {
    if (!h) return -1;
    q4mob::StepTiming tm;
    int32_t tok = h->engine.step(token_id, compute_logits != 0, nullptr, &tm);
    fill_stats(tm, out_stats);
    return tok;
}

int32_t utow_prefill_and_draft_n(UtowEngineHandle* h,
                                 const int32_t* prompt_ids,
                                 int prompt_len,
                                 int max_drafts,
                                 int32_t* out_drafts,
                                 int* out_num_drafts,
                                 UtowStepStats* out_stats) {
    if (!h || !prompt_ids || prompt_len <= 0) return -1;
    std::vector<int32_t> ids(prompt_ids, prompt_ids + prompt_len);
    int32_t drafts[3] = {-1, -1, -1};
    int nd = 0;
    q4mob::StepTiming tm;
    int32_t first = h->engine.prefill_and_draft_n(ids, drafts, nd, max_drafts, &tm);
    if (out_drafts) {
        for (int i = 0; i < 3; ++i) out_drafts[i] = drafts[i];
    }
    if (out_num_drafts) *out_num_drafts = nd;
    fill_stats(tm, out_stats);
    return first;
}

int utow_step_mtp_n(UtowEngineHandle* h,
                    int32_t cur_tok,
                    const int32_t* drafts,
                    int num_drafts,
                    int max_drafts,
                    int32_t* out_toks,
                    int32_t* out_next_drafts,
                    int* out_next_num_drafts,
                    int* out_accepted_drafts,
                    UtowStepStats* out_stats) {
    if (!h) return 0;
    int32_t toks[4] = {-1, -1, -1, -1};
    int32_t next_d[3] = {-1, -1, -1};
    int next_nd = 0;
    int acc = 0;
    q4mob::StepTiming tm;
    int emitted = h->engine.step_mtp_n(cur_tok, drafts, num_drafts, toks, next_d, next_nd, acc, max_drafts, &tm);
    if (out_toks) {
        for (int i = 0; i < 4; ++i) out_toks[i] = toks[i];
    }
    if (out_next_drafts) {
        for (int i = 0; i < 3; ++i) out_next_drafts[i] = next_d[i];
    }
    if (out_next_num_drafts) *out_next_num_drafts = next_nd;
    if (out_accepted_drafts) *out_accepted_drafts = acc;
    fill_stats(tm, out_stats);
    return emitted;
}

void utow_get_state(UtowEngineHandle* h, UtowEngineState* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->thermal_state = utow_thermal_state();
    if (!h) return;
    out->resident_gib   = h->engine.resident_gib();
    out->footprint_gib  = h->engine.footprint_gib();
    out->working_set    = h->engine.cache_working_set();
    out->active_slots   = h->engine.cache_active_slots();
    out->cap_slots      = h->cap_slots;
    out->gov_shrinks    = h->engine.governor_shrinks();
    out->gov_grows      = h->engine.governor_grows();
    out->cache_lru      = h->engine.cache_lru() ? 1 : 0;
    out->prefetch_k_now = h->engine.prefetch_k_now();
    out->mtp_drafts_now = h->engine.mtp_drafts_now();
    out->tuner_moves    = h->engine.tuner_moves();
    out->pos            = h->engine.pos();
    out->max_seq        = h->engine.max_seq();
    out->has_mtp        = h->engine.has_mtp() ? 1 : 0;
    out->eos_id         = h->engine.eos_token_id();
}

// --- Tokenizer ---

UtowTokenizerHandle* utow_tok_create(void) {
    return new UtowTokenizerHandle();
}

void utow_tok_destroy(UtowTokenizerHandle* t) {
    delete t;
}

int utow_tok_load(UtowTokenizerHandle* t, const char* tiktoken_path, char* err_buf, int err_cap) {
    if (!t || !tiktoken_path) return 0;
    std::string err;
    bool ok = t->tok.load(tiktoken_path, err);
    if (!ok && err_buf && err_cap > 0) {
        std::snprintf(err_buf, size_t(err_cap), "%s", err.c_str());
    }
    return ok ? 1 : 0;
}

static int copy_ids(const std::vector<int32_t>& ids, int32_t* out_ids, int max_ids) {
    if (!out_ids || max_ids <= 0) return 0;
    int n = int(std::min<size_t>(ids.size(), size_t(max_ids)));
    for (int i = 0; i < n; ++i) out_ids[i] = ids[i];
    return n;
}

// Qwen4 special tokens:
// 248045 = <|im_start|>, 248046 = <|im_end|>, 8678 = system, 846 = user,
// 74455 = assistant, 198 = \n, 248068 = <think>, 248069 = </think>
int utow_tok_encode_first_turn(UtowTokenizerHandle* t,
                               const char* system_utf8,
                               const char* user_utf8,
                               int enable_thinking,
                               int32_t* out_ids,
                               int max_ids) {
    if (!t || !user_utf8) return 0;
    std::vector<int32_t> out;

    // System turn
    std::string sys_text = enable_thinking ? "Reasoning effort is set to medium." : "Reasoning effort is set to off.";
    if (system_utf8 && system_utf8[0] != '\0') {
        sys_text += "\n";
        sys_text += system_utf8;
    }
    out.push_back(248045); out.push_back(8678); out.push_back(198);
    auto sys_ids = t->tok.encode(sys_text);
    out.insert(out.end(), sys_ids.begin(), sys_ids.end());
    out.push_back(248046); out.push_back(198);

    // User turn
    out.push_back(248045); out.push_back(846); out.push_back(198);
    auto u_ids = t->tok.encode(std::string(user_utf8));
    out.insert(out.end(), u_ids.begin(), u_ids.end());
    out.push_back(248046); out.push_back(198);

    // Assistant open
    out.push_back(248045); out.push_back(74455); out.push_back(198);
    out.push_back(248068); // <think>
    if (!enable_thinking) {
        out.push_back(248069); // </think>
    }
    return copy_ids(out, out_ids, max_ids);
}

int utow_tok_encode_followup(UtowTokenizerHandle* t,
                             const char* user_utf8,
                             int32_t pending_tok,
                             int enable_thinking,
                             int32_t* out_ids,
                             int max_ids) {
    if (!t || !user_utf8) return 0;
    std::vector<int32_t> out;
    if (pending_tok >= 0 && pending_tok != 248046 && pending_tok != 248044) {
        out.push_back(pending_tok);
    }
    out.push_back(248046); out.push_back(198);
    out.push_back(248045); out.push_back(846); out.push_back(198);
    auto u_ids = t->tok.encode(std::string(user_utf8));
    out.insert(out.end(), u_ids.begin(), u_ids.end());
    out.push_back(248046); out.push_back(198);
    out.push_back(248045); out.push_back(74455); out.push_back(198);
    out.push_back(248068);
    if (!enable_thinking) {
        out.push_back(248069);
    }
    return copy_ids(out, out_ids, max_ids);
}

int utow_tok_encode_assistant_turn(UtowTokenizerHandle* t,
                                   const char* assistant_utf8,
                                   int32_t* out_ids,
                                   int max_ids) {
    if (!t || !assistant_utf8) return 0;
    auto a_ids = t->tok.encode(std::string(assistant_utf8));
    return copy_ids(a_ids, out_ids, max_ids);
}

int utow_tok_decode(UtowTokenizerHandle* t,
                    const int32_t* ids,
                    int count,
                    char* out_utf8,
                    int max_bytes) {
    if (!t || !ids || count <= 0 || !out_utf8 || max_bytes <= 1) return 0;
    std::string acc;
    for (int i = 0; i < count; ++i) {
        int32_t id = ids[i];
        if (id == 248068) { acc += "<think>"; continue; }
        if (id == 248069) { acc += "</think>"; continue; }
        if (id >= 248044) continue;
        acc += t->tok.decode_token(id);
    }
    int n = int(std::min<size_t>(acc.size(), size_t(max_bytes - 1)));
    if (n > 0) std::memcpy(out_utf8, acc.data(), size_t(n));
    out_utf8[n] = '\0';
    return n;
}
