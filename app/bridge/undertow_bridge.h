#ifndef UNDERTOW_BRIDGE_H
#define UNDERTOW_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UtowEngineHandle UtowEngineHandle;
typedef struct UtowTokenizerHandle UtowTokenizerHandle;

typedef struct UtowStepStats {
    double total_ms;
    double expert_io_ms;
    double gpu_ms;
    double gpu_busy_ms;
    double mtp_ms;
    int32_t cache_hits;
    int32_t cache_total;
    int32_t prefetch_hits;
    int32_t prefetch_issued;
    int32_t unique_experts;
} UtowStepStats;

typedef struct UtowEngineState {
    double resident_gib;
    double footprint_gib;
    double kv_res_gib;
    double pool_res_gib;
    double working_set;
    int32_t active_slots;
    int32_t cap_slots;
    int32_t dual_arena;
    int32_t hot_slots;
    int32_t cold_slots;
    int32_t kv_q8;
    int32_t draft_vocab_size;
    int32_t prefix_cache_hits;
    int32_t prefix_cache_saved;
    int32_t gov_shrinks;
    int32_t gov_grows;
    int32_t cache_lru;
    int32_t prefetch_k_now;
    int32_t mtp_drafts_now;
    int32_t tuner_moves;
    int32_t pos;
    int32_t max_seq;
    int32_t has_mtp;
    int32_t eos_id;
    int32_t thermal_state; // 0=nominal, 1=fair, 2=serious, 3=critical
} UtowEngineState;

UtowEngineHandle* utow_create(void);
void utow_destroy(UtowEngineHandle* h);

int utow_load(UtowEngineHandle* h,
              const char* bundle_dir,
              const char* metal_path,
              int max_seq,
              int cache_cap_slots,
              int enable_mtp,
              int enable_governor,
              char* err_buf,
              int err_cap);

void utow_reset(UtowEngineHandle* h);
void utow_set_kv_q8(UtowEngineHandle* h, int enable);
void utow_set_prefetch_k(UtowEngineHandle* h, int k);
void utow_set_tail_skip_rank(UtowEngineHandle* h, int rank);
void utow_save_expert_profile(UtowEngineHandle* h);
int utow_load_lora(UtowEngineHandle* h, const char* lora_path, float scale_override, char* err_buf, int err_cap);

int32_t utow_step(UtowEngineHandle* h,
                  int32_t token_id,
                  int compute_logits,
                  UtowStepStats* out_stats);

int32_t utow_prefill_and_draft_n(UtowEngineHandle* h,
                                 const int32_t* prompt_ids,
                                 int prompt_len,
                                 int max_drafts,
                                 int32_t* out_drafts,
                                 int* out_num_drafts,
                                 UtowStepStats* out_stats);

int utow_step_mtp_n(UtowEngineHandle* h,
                    int32_t cur_tok,
                    const int32_t* drafts,
                    int num_drafts,
                    int max_drafts,
                    int32_t* out_toks,
                    int32_t* out_next_drafts,
                    int* out_next_num_drafts,
                    int* out_accepted_drafts,
                    UtowStepStats* out_stats);

void utow_get_state(UtowEngineHandle* h, UtowEngineState* out_state);
int utow_thermal_state(void);

// Undertow-Loop engine (looped transformers: Ouro, Nanbeige). The engine runs the whole decode loop with its own
// tokenizer and chat template and keeps the conversation's KV cache: the next turn of the same chat prefills only
// the new message.
typedef struct UtowLoopHandle UtowLoopHandle;

typedef struct UtowLoopStats {
    int32_t prompt_tokens;
    int32_t reused_tokens;      // prompt tokens kept from the previous turn's KV cache
    int32_t generated_tokens;
    double prefill_tok_s;       // over the newly prefilled tokens
    double decode_tok_s;
    double tok_per_step;        // tokens emitted per weight pass (self-speculative drafting)
    double accept_rate;         // share of drafted tokens accepted, 0..1
    double peak_footprint_gib;
    int32_t context_tokens;     // positions with valid KV after this call
    int32_t max_seq;
} UtowLoopStats;

// Called for every emitted token with its UTF-8 bytes (a piece can end inside a multi-byte character).
// Return 0 to stop generation.
typedef int (*UtowLoopTokenFn)(void* ctx, const char* piece, int32_t piece_len, int32_t token_id);

UtowLoopHandle* utow_loop_create(void);
void utow_loop_destroy(UtowLoopHandle* h);
int utow_loop_load(UtowLoopHandle* h, const char* bundle_dir, const char* metal_path, int max_seq,
                   char* err_buf, int err_cap);
void utow_loop_reset(UtowLoopHandle* h);
int utow_loop_context_tokens(UtowLoopHandle* h);
int utow_loop_max_seq(UtowLoopHandle* h);
// Earlier turns as parallel arrays of roles ("user" / "assistant") and contents, oldest first.
int utow_loop_count_tokens(UtowLoopHandle* h, const char* system_utf8, const char* const* roles,
                           const char* const* contents, int n_turns, const char* prompt_utf8, int enable_thinking);
// Returns 1 on success, 0 on error (message in err_buf, e.g. the conversation no longer fits the context window).
int utow_loop_generate(UtowLoopHandle* h, const char* system_utf8, const char* const* roles,
                       const char* const* contents, int n_turns, const char* prompt_utf8, int enable_thinking,
                       int max_tokens, UtowLoopTokenFn fn, void* ctx, UtowLoopStats* out_stats,
                       char* err_buf, int err_cap);

// Tokenizer
UtowTokenizerHandle* utow_tok_create(void);
void utow_tok_destroy(UtowTokenizerHandle* t);
int utow_tok_load(UtowTokenizerHandle* t, const char* tiktoken_path, char* err_buf, int err_cap);

int utow_tok_encode_first_turn(UtowTokenizerHandle* t,
                               const char* system_utf8,
                               const char* user_utf8,
                               int enable_thinking,
                               int32_t* out_ids,
                               int max_ids);

int utow_tok_encode_followup(UtowTokenizerHandle* t,
                             const char* user_utf8,
                             int32_t pending_tok,
                             int enable_thinking,
                             int32_t* out_ids,
                             int max_ids);

int utow_tok_encode_assistant_turn(UtowTokenizerHandle* t,
                                   const char* assistant_utf8,
                                   int32_t* out_ids,
                                   int max_ids);

int utow_tok_decode(UtowTokenizerHandle* t,
                    const int32_t* ids,
                    int count,
                    char* out_utf8,
                    int max_bytes);

#ifdef __cplusplus
}
#endif

#endif // UNDERTOW_BRIDGE_H
