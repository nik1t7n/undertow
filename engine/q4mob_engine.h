#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4mob {

struct StepCheckpoints {
    std::vector<float> embed;
    std::vector<float> layer0;
    std::vector<float> layer1;
    std::vector<float> layer2;
    std::vector<float> layer3;
    std::vector<float> layer39;
    std::vector<float> mixed;
    std::vector<std::pair<int32_t, float>> top5;
};

struct StepTiming {
    double total_ms = 0;
    double embed_ms = 0;
    double ple_ms = 0;
    double expert_io_ms = 0;
    double gpu_ms = 0;
    double lm_head_ms = 0;
    double mtp_ms = 0;
    double draft_ms = 0;    // D29: DFlash2 drafter wall time (context append + block + selector)
    int cache_hits = 0;
    int cache_total = 0;
    int unique_experts = 0; // for T=2..4 telemetry
    int prefetch_hits = 0;
    int prefetch_issued = 0;
    // Stage 1 GPU breakdown: GPU execution time summed over command buffers (from GPUStartTime/GPUEndTime),
    // CPU time spent on routing + cache resolution, and CPU<->GPU round trips per step.
    double gpu_busy_ms = 0;
    double route_ms = 0;
    int syncs = 0;
};

class Engine {
public:
    Engine();
    ~Engine();

    bool load(const std::string& bundle_dir,
              const std::string& metal_source_path,
              int max_seq_len,
              std::string& error_out,
              int expert_cache_slots = 96,
              bool enable_mtp = true);

    // Load and merge a standard MLX or HuggingFace PEFT LoRA adapter (directory or .safetensors)
    // directly into quantized resident weights in-place (zero extra RAM, zero runtime latency).
    // Returns number of merged tensors (>= 0), or -1 on error.
    int load_lora(const std::string& lora_path, std::string& error_out, float scale_override = 0.0f);

    // D29: load a DFlash2 block drafter packed by tools/pack_dflash2.py (dflash2.bin + dflash2_manifest.json).
    // Once loaded, prefill_and_spec / step_spec_n draft with it (up to block_size - 1 drafts per step) instead
    // of MTP / n-gram; output stays exactly greedy because every draft is verified.
    bool load_dflash(const std::string& dir, std::string& error_out);
    bool has_dflash() const;
    int dflash_block_size() const;
    double dflash_resident_mib() const;

    void reset_state();

    // Standard T=1 single-token forward pass.
    int32_t step(int32_t token_id,
                 bool compute_logits = true,
                 StepCheckpoints* ckpts = nullptr,
                 StepTiming* timing = nullptr);

    // Stage 3B: Batched T=2 prompt prefill + MTP cache priming + first draft token.
    // Returns first generated token (out_first_tok) and sets out_draft (-1 if MTP disabled).
    int32_t prefill_and_draft(const std::vector<int32_t>& prompt_ids,
                              int32_t& out_draft,
                              StepTiming* timing = nullptr);

    // Stage 4A: Batched T=4 prompt prefill + MTP priming + up to 3 adaptive drafts (T<=4).
    int32_t prefill_and_draft_n(const std::vector<int32_t>& prompt_ids,
                                int32_t out_drafts[3],
                                int& out_num_drafts,
                                int max_drafts = 3,
                                StepTiming* timing = nullptr);

    // Stage 3B: Batched T=2 speculative verification of (cur_tok, draft_tok) + next MTP draft.
    // Returns number of exact greedy tokens emitted: 2 if draft_tok accepted (out_tok0=draft_tok, out_tok1=bonus),
    // or 1 if rejected (out_tok0=corrected). Zero-copy rollback on rejection!
    int step_mtp(int32_t cur_tok,
                 int32_t draft_tok,
                 int32_t& out_tok0,
                 int32_t& out_tok1,
                 int32_t& out_next_draft,
                 bool& out_accepted,
                 StepTiming* timing = nullptr);

    // Stage 4A: Adaptive T<=4 speculative verification (1..3 drafts) + zero-RAM GDN replay rollback
    // + Suffix/N-gram lookup + confidence-gated MTP chaining!
    // Returns exact number of greedy tokens emitted (1..4) into out_toks[0..emitted-1].
    int step_mtp_n(int32_t cur_tok,
                   const int32_t* drafts,
                   int num_drafts,
                   int32_t out_toks[4],
                   int32_t out_next_drafts[3],
                   int& out_next_num_drafts,
                   int& out_accepted_drafts,
                   int max_drafts = 3,
                   StepTiming* timing = nullptr);

    // Sprint 3B-3: Generalized T<=8 speculative prefill & verification (1..7 drafts).
    // Works on EVERY q4mob model: combines Zero-RAM Prompt/History N-Gram matching with
    // optional MTP chaining (when the model has an MTP head), using 32x32 MMA + Expert-Grouped
    // MoE for T in 5..8 with exact zero-copy/replay rollback.
    int32_t prefill_and_spec(const std::vector<int32_t>& prompt_ids,
                             int32_t out_drafts[7],
                             int& out_num_drafts,
                             int max_drafts = 7,
                             StepTiming* timing = nullptr);

    int step_spec_n(int32_t cur_tok,
                    const int32_t* drafts,
                    int num_drafts,
                    int32_t out_toks[8],
                    int32_t out_next_drafts[7],
                    int& out_next_num_drafts,
                    int& out_accepted_drafts,
                    int max_drafts = 7,
                    StepTiming* timing = nullptr);

    // D30 multi-slot serving: independent sequences in one process that share weights, the expert cache and the
    // GPU. Each slot owns its position, recurrent (PLE / GDN) state and KV cache, sized like the engine's own
    // state (max_seq_len from load). decode_batch runs one token for each listed slot in a single batched forward
    // (distinct slots per call); a row's result does not depend on which or how many other rows share the batch.
    int slots_init(int n, std::string& error_out);   // (re)allocates n slots, all empty; returns n
    int num_slots() const;
    int max_batch_rows() const;                      // rows per forward; larger batches run in groups
    double slots_state_mib() const;                  // RAM held by all slot states
    int slot_pos(int slot) const;
    uint64_t slot_logit_hash(int slot) const;        // diagnostic: FNV-1a of every logits row (UNDERTOW_ROWS_HASH=1)
    void slot_reset(int slot);
    // Prefill appends ids to the slot and returns the first generated token (greedy). On an empty slot it first
    // restores the longest matching prefix-store anchor (D31) and may store new anchors; the result is bitwise the
    // same as without the store. With drafts/num_drafts it also primes the MTP head (models with MTP) and returns
    // the first drafts, so the slot can decode with slot_spec_step while it is alone.
    int32_t slot_prefill(int slot, const std::vector<int32_t>& ids, StepTiming* timing = nullptr,
                         int32_t* drafts = nullptr, int* num_drafts = nullptr);
    // D31 chunked prefill for servers: prefills at most max_tokens more prompt tokens (whole prefill chunks) and
    // returns 1 once the prompt is complete (*first = greedy next token), 0 while more remains, -1 on bad input.
    // Call again with the same ids; decode steps of other slots may run in between. Same result as slot_prefill.
    int slot_prefill_some(int slot, const std::vector<int32_t>& ids, int max_tokens, int32_t* first,
                          StepTiming* timing = nullptr);
    void prefix_hint(const std::vector<int32_t>& ids);   // a queued prompt: lets an earlier prefill anchor the shared part
    void decode_batch(const int* slots, const int32_t* toks, int B, int32_t* out, StepTiming* timing = nullptr);
    // D31: speculative step of one slot (exact greedy, like step_spec_n). Returns tokens emitted, or -1 when the
    // slot's MTP state is not in sync (it was decoded by decode_batch, which does not run the MTP head).
    int slot_spec_step(int slot, int32_t cur_tok, const int32_t* drafts, int num_drafts, int32_t out_toks[8],
                       int32_t out_next_drafts[7], int& out_next_num_drafts, int& out_accepted,
                       StepTiming* timing = nullptr);
    bool slot_spec_ready(int slot) const;
    void slot_fork(int src, const int* dst, int n);  // copy src's whole state into each dst (parallel branches)
    void slot_release(int slot);                     // empty the slot and hand its pages back (MADV_FREE_REUSABLE)
    int slot_prefix_hit(int slot) const;             // prompt tokens the last prefill restored from the store
    const float* logits_row(int row) const;
    // D33: cumulative expert bytes / reads issued to the SSD (misses + prefetch + warm start), and how many of the
    // reads were of a compressed (fmt != 0) expert.
    void ssd_counters(uint64_t& bytes, uint64_t& reads, uint64_t& cold_reads) const;          // logits of row `row` of the last forward (prefill: row 0)
    int vocab_size() const;
    void set_prefix_store_mib(int mib);              // prefix store budget, 0 = off (default 1024 MiB)
    void clear_prefix_store();
    int prefix_store_hits() const;
    int prefix_store_covered(const std::vector<int32_t>& ids) const;   // D34: longest stored prefix of ids (tokens)
    long prefix_store_saved_tokens() const;
    int prefix_store_entries() const;
    double prefix_store_mib() const;

    void set_prefetch_k(int k);
    int prefetch_k() const;
    void set_tail_skip_rank(int rank); // 8 = off (exact), 6 or 7 = Turbo (skip missed tail experts, renorm=0)
    int tail_skip_rank() const;
    void set_kv_q8(bool enable);       // call before load(); default true (Q8 per-pos/head KV + Split-KV FlashAttention)
    bool kv_q8() const;
    void set_prefix_cache_enabled(bool enable);
    void clear_prefix_cache();
    int prefix_cache_hits() const;
    int prefix_cache_saved_tokens() const;
    void save_expert_profile();
    int warm_loaded_slots() const;
    double warm_load_ms() const;

    bool has_mtp() const;
    int pos() const;
    int max_seq() const;
    double resident_gib() const;
    double footprint_gib() const;
    double kv_res_gib() const;         // honest mincore-measured resident KV cache GiB
    double pool_res_gib() const;       // honest mincore-measured resident expert pool GiB
    int cache_active_slots() const;    // current expert-cache size under the memory governor (hot + cold)
    bool dual_arena_enabled() const;
    int cache_hot_slots() const;
    int cache_cold_slots() const;
    int draft_vocab_size() const;      // active FlashHead row count for MTP (0 = full vocab)
    int governor_shrinks() const;
    int governor_grows() const;
    bool cache_lru() const;            // current policy: true = LRU, false = LFU admission
    int prefetch_k_now() const;        // L->L+1 prefetch depth in effect (online-tuned unless fixed)
    int mtp_drafts_now() const;        // MTP draft depth adopted by the online tuner (auto mode)
    int tuner_moves() const;           // how many times the online tuner changed a knob
    double cache_working_set() const;  // measured distinct experts per decode step (EMA)
    int32_t eos_token_id() const;
    int32_t im_end_token_id() const;
    int num_layers() const;
    int num_experts() const;
    int top_k() const;
    int hidden_size() const;
    std::string arch_name() const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace q4mob
