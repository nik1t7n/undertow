#import <Foundation/Foundation.h>
#include "undertow_bridge.h"
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
#include "uloop_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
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
    if (!getenv("UNDERTOW_NO_PREFIX_CACHE")) {
        h->engine.set_prefix_cache_enabled(true);
    }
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

void utow_set_kv_q8(UtowEngineHandle* h, int enable) {
    if (h) h->engine.set_kv_q8(enable != 0);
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

int utow_load_lora(UtowEngineHandle* h, const char* lora_path, float scale_override, char* err_buf, int err_cap) {
    if (!h || !lora_path) return -1;
    std::string err;
    int merged = h->engine.load_lora(lora_path, err, scale_override);
    if (merged < 0 && err_buf && err_cap > 0) {
        std::snprintf(err_buf, size_t(err_cap), "%s", err.c_str());
    }
    return merged;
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
    out->kv_res_gib     = h->engine.kv_res_gib();
    out->pool_res_gib   = h->engine.pool_res_gib();
    out->working_set    = h->engine.cache_working_set();
    out->active_slots   = h->engine.cache_active_slots();
    out->cap_slots      = h->cap_slots;
    out->dual_arena     = h->engine.dual_arena_enabled() ? 1 : 0;
    out->hot_slots      = h->engine.cache_hot_slots();
    out->cold_slots     = h->engine.cache_cold_slots();
    out->kv_q8          = h->engine.kv_q8() ? 1 : 0;
    out->draft_vocab_size = h->engine.draft_vocab_size();
    out->prefix_cache_hits  = h->engine.prefix_cache_hits();
    out->prefix_cache_saved = h->engine.prefix_cache_saved_tokens();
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
    // D32: bundles packed from Hugging Face / MLX checkpoints carry tokenizer.json (+ chat_format.json) instead
    std::string tp(tiktoken_path);
    bool ok;
    if (access(tp.c_str(), R_OK) != 0) {
        size_t slash = tp.find_last_of('/');
        ok = t->tok.load_hf_json((slash == std::string::npos ? std::string() : tp.substr(0, slash + 1)) + "tokenizer.json", err);
    } else {
        ok = t->tok.load(tp, err);
    }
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
    if (t->tok.has_chat_format()) {  // D32: bundles that carry the model's own chat template (chat_format.json)
        return copy_ids(t->tok.encode_chat({{"user", std::string(user_utf8)}}, system_utf8 ? std::string(system_utf8) : std::string()),
                        out_ids, max_ids);
    }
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
    if (t->tok.has_chat_format()) return copy_ids(t->tok.encode_chat_followup(std::string(user_utf8), pending_tok), out_ids, max_ids);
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

// =============================================================================
// Undertow-Loop
// =============================================================================
struct UtowLoopHandle {
    UloopEngine engine;
};

static void put_err(char* buf, int cap, const std::string& msg) {
    if (buf && cap > 0) snprintf(buf, (size_t)cap, "%s", msg.c_str());
}

static UloopGenParams loop_params(const char* system_utf8, const char* const* roles, const char* const* contents,
                                  int n_turns, const char* prompt_utf8, int enable_thinking) {
    UloopGenParams p;
    p.system_prompt = system_utf8 ? system_utf8 : "";
    p.prompt = prompt_utf8 ? prompt_utf8 : "";
    for (int i = 0; i < n_turns; ++i)
        p.history.push_back({roles[i] ? roles[i] : "user", contents[i] ? contents[i] : ""});
    p.enable_thinking = enable_thinking != 0;
    p.verbose = false;
    return p;
}

UtowLoopHandle* utow_loop_create(void) { return new UtowLoopHandle(); }
void utow_loop_destroy(UtowLoopHandle* h) { delete h; }

int utow_loop_load(UtowLoopHandle* h, const char* bundle_dir, const char* metal_path, int max_seq,
                   char* err_buf, int err_cap) {
    if (!h || !bundle_dir || !metal_path) { put_err(err_buf, err_cap, "bad arguments"); return 0; }
    if (!h->engine.load_bundle(bundle_dir, metal_path, max_seq > 0 ? max_seq : 4096)) {
        put_err(err_buf, err_cap, std::string("cannot load ") + bundle_dir);
        return 0;
    }
    return 1;
}

void utow_loop_reset(UtowLoopHandle* h) { if (h) h->engine.reset(); }
int utow_loop_context_tokens(UtowLoopHandle* h) { return h ? h->engine.context_tokens() : 0; }
int utow_loop_max_seq(UtowLoopHandle* h) { return h ? h->engine.max_seq() : 0; }

int utow_loop_count_tokens(UtowLoopHandle* h, const char* system_utf8, const char* const* roles,
                           const char* const* contents, int n_turns, const char* prompt_utf8, int enable_thinking) {
    if (!h) return 0;
    return h->engine.count_tokens(loop_params(system_utf8, roles, contents, n_turns, prompt_utf8, enable_thinking));
}

int utow_loop_generate(UtowLoopHandle* h, const char* system_utf8, const char* const* roles,
                       const char* const* contents, int n_turns, const char* prompt_utf8, int enable_thinking,
                       int max_tokens, UtowLoopTokenFn fn, void* ctx, UtowLoopStats* out_stats,
                       char* err_buf, int err_cap) {
    if (!h) { put_err(err_buf, err_cap, "no engine"); return 0; }
    UloopGenParams p = loop_params(system_utf8, roles, contents, n_turns, prompt_utf8, enable_thinking);
    p.max_tokens = max_tokens > 0 ? max_tokens : 1024;
    // A chat that outgrows the window drops its oldest turns. It trims down to half the window at once, so the
    // cached conversation is re-read only when that happens, not on every following turn.
    const int max_seq = h->engine.max_seq();
    const int reserve = std::min(p.max_tokens, max_seq / 4);
    if (h->engine.count_tokens(p) + reserve >= max_seq) {
        while (!p.history.empty() && h->engine.count_tokens(p) + reserve >= max_seq / 2) {
            p.history.erase(p.history.begin());
            while (!p.history.empty() && p.history.front().role != "user") p.history.erase(p.history.begin());
        }
    }
    const int need = h->engine.count_tokens(p);
    if (need + 1 >= max_seq) {
        put_err(err_buf, err_cap, "The message is " + std::to_string(need) + " tokens, the context window is " +
                std::to_string(max_seq) + ". Shorten it or raise the context limit.");
        return 0;
    }
    UloopGenStats st;
    bool ok = h->engine.generate(p, [&](const std::string& piece, int tok, int) {
        return fn ? fn(ctx, piece.data(), (int32_t)piece.size(), tok) != 0 : true;
    }, &st);
    if (!ok) { put_err(err_buf, err_cap, "generation failed"); return 0; }
    if (out_stats) {
        out_stats->prompt_tokens = st.prompt_tokens;
        out_stats->reused_tokens = st.reused_tokens;
        out_stats->generated_tokens = st.generated_tokens;
        out_stats->prefill_tok_s = st.prefill_tok_s;
        out_stats->decode_tok_s = st.decode_tok_s;
        out_stats->tok_per_step = st.avg_toks_per_step;
        out_stats->accept_rate = st.spec_accept_rate;
        out_stats->peak_footprint_gib = st.peak_footprint_gib;
        out_stats->context_tokens = h->engine.context_tokens();
        out_stats->max_seq = h->engine.max_seq();
    }
    return 1;
}
