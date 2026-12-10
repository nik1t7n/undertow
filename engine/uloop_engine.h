#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct UloopTurn {
    std::string role;                // "user" or "assistant"
    std::string content;
};

struct UloopGenParams {
    std::string prompt;              // the new user message
    std::string system_prompt;
    std::vector<UloopTurn> history;  // earlier turns of the conversation, oldest first
    int max_tokens = 256;
    int max_seq = 4096;
    int override_loops = 0;          // 0 = use manifest default (2 for Nanbeige, 4 for Ouro)
    float early_exit_threshold = -1.0f; // <0 = use manifest default; e.g. 0.5-0.9 for adaptive exit
    bool exit_kv_fill = true;        // early exit: fill skipped loops' KV slots with the last loop's K/V
    float temperature = 0.0f;        // 0.0 = deterministic greedy
    float top_p = 0.95f;
    int top_k = 20;
    uint64_t seed = 42;
    bool enable_thinking = true;
    bool raw_prompt = false;         // skip chat template wrapping
    int spec_k = -1;                 // Self-Speculative Loop width (-1=auto physics, 0=off, 2..8=fixed)
    bool enable_burst_edit = true;   // Context n-gram BurstEdit drafting
    bool exact_batch = false;        // batched passes bit-identical to T=1 decode (slower GEMM)
    bool verbose = true;
    bool json_events = false;
};

struct UloopGenStats {
    int prompt_tokens = 0;
    int reused_tokens = 0;           // prompt tokens whose KV was kept from the previous call
    int generated_tokens = 0;
    double prefill_sec = 0.0;
    double decode_sec = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double avg_loops_per_tok = 0.0;
    double spec_accept_rate = 0.0;
    double avg_toks_per_step = 1.0;
    int burst_steps = 0;
    double peak_footprint_gib = 0.0;
    double kv_resident_gib = 0.0;    // resident KV pages (not part of phys_footprint, see resident_gib)
    uint64_t swapouts_delta = 0;
    std::string thermal_end;
};

class UloopEngine {
public:
    UloopEngine();
    ~UloopEngine();

    bool load_bundle(const std::string& bundle_dir,
                     const std::string& metal_shader_path,
                     int max_seq = 4096,
                     const std::string& kv_quant = "q8h");   // KV cache rows: fp16 | q8 | q4 | q8h | q4h (h = Hadamard-rotated), D21

    // on_token returns false to stop. The KV cache of the conversation stays in the engine: a later call whose
    // prompt starts with the same tokens (the next turn of the same chat) prefills only the new part.
    bool generate(const UloopGenParams& params,
                  std::function<bool(const std::string& piece, int token_id, int loops_used)> on_token = nullptr,
                  UloopGenStats* stats_out = nullptr);

    void reset();                      // forget the cached conversation
    int context_tokens() const;        // positions with valid KV
    int max_seq() const;
    std::string model_type() const;
    int count_tokens(const UloopGenParams& params) const;   // prompt tokens the params would render to

private:
    struct Impl;
    Impl* impl_;
};
