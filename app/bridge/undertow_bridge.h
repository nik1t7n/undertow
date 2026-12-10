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
    double working_set;
    int32_t active_slots;
    int32_t cap_slots;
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
void utow_set_prefetch_k(UtowEngineHandle* h, int k);
void utow_set_tail_skip_rank(UtowEngineHandle* h, int rank);
void utow_save_expert_profile(UtowEngineHandle* h);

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
