#pragma once
// uomni: bare-metal Metal 3 speech-to-speech engine for Qwen3-Omni-30B-A3B (.uomni bundle, tools/pack_uomni.py).
//
//   16 kHz wav -> Whisper-128 mel (Accelerate) -> AuT 32L encoder -> Thinker 48L MoE (text + hidden of
//   accept_hidden_layer) -> Talker 20L MoE (codec c0, 12.5 Hz) + CodePredictor 5L (c1..c15) -> Code2Wav -> 24 kHz wav
//
// Thinker and Talker experts stream from NVMe through MTLIOCommandQueue into an LRU slot pool; everything else
// is resident. Plain C++ interface (no Objective-C types) so the core can build for iOS as well.

#include <cstdint>
#include <string>
#include <vector>

namespace uomni {

struct Options {
    std::string kernels = "engine/uomni_kernels.metal";  // Metal source, compiled at load
    std::string system_prompt = "You are Qwen, a helpful voice assistant. Answer clearly and concisely.";
    uint32_t thinker_slots = 1024;  // expert cache slots, 2.53 MiB each
    uint32_t talker_slots = 512;    // expert cache slots, 0.63 MiB each
    uint32_t max_seq = 2048;        // KV capacity of Thinker and Talker (positions)
    uint32_t c2w_chunk = 50;        // Code2Wav frames per decode call (80 ms each)
    uint32_t c2w_left_context = 25; // frames of left context re-decoded per call
    // Talker / CodePredictor decoding. Greedy reproduces the MLX reference bit for bit in the text and is used for
    // parity checks, but a greedy Talker loops into silence and never emits codec EOS (measured, D17). Sampling
    // follows the official Qwen3-Omni generate(): Talker values come from the bundle's generation_config.json
    // (temperature 0.9, top-k 50, top-p 1.0, repetition penalty 1.05, the last 1024 codec ids suppressed except EOS);
    // the CodePredictor draws with top-k 50, top-p 0.8 at temperature 1.0 (hard-coded in the HF talker).
    bool greedy = false;
    uint64_t seed = 1;
    float talker_temperature = 0.9f, talker_top_p = 1.0f, talker_repetition_penalty = 1.05f;
    uint32_t talker_top_k = 50;
    float cp_temperature = 1.0f, cp_top_p = 0.8f;
    uint32_t cp_top_k = 50;
    bool verbose = true;
};

struct Stats {
    double mel_ms = 0, aut_ms = 0;
    double thinker_prefill_ms = 0, thinker_decode_ms = 0;
    uint32_t prompt_tokens = 0, gen_tokens = 0;
    double talker_prefill_ms = 0, talker_ms = 0, cp_ms = 0;
    uint32_t frames = 0;
    double code2wav_ms = 0;
    uint64_t thinker_hits = 0, thinker_misses = 0, talker_hits = 0, talker_misses = 0;
    double peak_footprint_mib = 0;
};

struct Reply {
    std::vector<int32_t> ids;           // prompt + generated Thinker tokens (EOS included)
    uint32_t prompt_len = 0;
    std::string text;                   // generated text
    std::vector<float> thinker_hidden;  // [ids, 2048] hidden after accept_hidden_layer
    std::vector<float> thinker_embeds;  // [ids, 2048] Thinker input embeddings (audio rows = AuT output)
    std::vector<float> talker_in;       // [L, 1024] Talker prefill embeddings
    std::vector<float> trailing;        // [R, 1024] trailing text embeddings
    std::vector<int32_t> codes;         // [frames, 16]
    std::vector<float> wav;             // 24 kHz mono
};

class Engine {
public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool load(const std::string& bundle_dir, const Options& opt, std::string& err);

    // Whole pipeline. speaker: "ethan" | "chelsie" | "aiden". Greedy decoding everywhere (temperature 0).
    bool speech_to_speech(const std::vector<float>& wav16k, const std::string& speaker, uint32_t max_tokens,
                          uint32_t max_frames, Reply& out, std::string& err);

    // ---- Node-level API (used by the parity harness and by streaming front-ends) ----
    std::vector<float> mel(const std::vector<float>& wav16k, uint32_t& T_mel);              // [128, T_mel]
    std::vector<float> encode_audio(const std::vector<float>& mel, uint32_t T_mel, uint32_t& n_audio);  // [n, 2048]
    std::vector<int32_t> build_prompt(uint32_t n_audio) const;
    std::vector<float> thinker_embed(int32_t id);                                           // [2048]

    // Thinker: reset KV, then one position at a time. logits [vocab] and hidden [2048] are optional outputs.
    void thinker_reset();
    void thinker_step(const float* emb, float* logits, float* accept_hidden);
    uint32_t thinker_vocab() const;
    uint32_t talker_vocab() const;
    int32_t audio_token_id() const;
    int32_t codec_eos_id() const;

    // Builds Talker prefill + trailing text + tts_pad from the Thinker results (generate_stream contract).
    bool talker_inputs(const std::vector<int32_t>& ids, uint32_t prompt_len, const std::vector<float>& hidden,
                       const std::vector<float>& embeds, const std::string& speaker, std::vector<float>& talker_in,
                       std::vector<float>& trailing, std::vector<float>& tts_pad, std::string& err);
    void talker_reset();
    void talker_step(const float* emb, float* logits /*[3072]*/, float* hidden /*[1024] after final norm*/);
    std::vector<float> codec_embed(int32_t c0);                                             // [1024]
    // c1..c15 from past_hidden + c0; codes[0] = c0; sum_emb = sum of all 16 codebook embeddings.
    void code_predict(const float* past_hidden, int32_t c0, int32_t codes[16], float* sum_emb);
    // Sum of the 16 codebook embeddings of given codes (the next Talker input before the text track is added).
    void codes_embed_sum(const int32_t codes[16], float* sum_emb);
    // Codes [frames, 16] -> 24 kHz samples. chunk = new frames per decode call, left_context frames re-decoded.
    std::vector<float> code2wav(const std::vector<int32_t>& codes, uint32_t chunk, uint32_t left_context);

    std::string decode_text(const std::vector<int32_t>& ids) const;
    const Stats& stats() const;
    void release_aut();  // frees the 1.2 GiB audio encoder slab (phased mode)

private:
    struct Impl;
    Impl* impl_;
};

double footprint_mib();
double now_ms();

}  // namespace uomni
