#pragma once
// uomni: bare-metal Metal 3 speech-to-speech engine for Qwen3-Omni-30B-A3B (.uomni bundle, tools/pack_uomni.py).
//
//   16 kHz wav -> Whisper-128 mel (Accelerate) -> AuT 32L encoder -> Thinker 48L MoE (text + hidden of
//   accept_hidden_layer) -> Talker 20L MoE (codec c0, 12.5 Hz) + CodePredictor 5L (c1..c15) -> Code2Wav -> 24 kHz wav
//
// Thinker and Talker experts stream from NVMe through MTLIOCommandQueue into an LRU slot pool; everything else
// is resident. Plain C++ interface (no Objective-C types) so the core can build for iOS as well.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace uomni {

struct Options {
    std::string kernels = "engine/uomni_kernels.metal";  // Metal source, compiled at load
    // The parity references were dumped with this short prompt; live voice chat (serve mode) uses kVoiceSystemPrompt.
    std::string system_prompt = "You are Qwen, a helpful voice assistant. Answer clearly and concisely.";
    uint32_t thinker_slots = 1024;  // expert cache slots, 2.53 MiB each
    uint32_t talker_slots = 512;    // expert cache slots, 0.63 MiB each
    uint32_t max_seq = 2048;        // KV capacity of Thinker and Talker (positions)
    uint32_t c2w_first = 6;         // Code2Wav frames in the first streamed chunk (80 ms each): time to first audio
    uint32_t c2w_chunk = 25;        // Code2Wav frames per later streamed chunk
    uint32_t c2w_left_context = 25; // frames of left context re-decoded per call
    // Talker / CodePredictor decoding. Greedy reproduces the MLX reference bit for bit in the text and is used for
    // parity checks, but a greedy Talker loops into silence and never emits codec EOS (measured, D17). Sampling
    // follows the official Qwen3-Omni generate(): Talker values come from the bundle's generation_config.json
    // (temperature 0.9, top-k 50, top-p 1.0, repetition penalty 1.05, the last 1024 codec ids suppressed except EOS);
    // the CodePredictor draws with top-k 50, top-p 0.8 at temperature 1.0 (hard-coded in the HF talker).
    bool greedy = false;
    uint64_t seed = 1;
    float talker_temperature = 0.9f, talker_top_p = 1.0f, talker_repetition_penalty = 1.05f;
    float talker_temperature_override = -1.0f;  // > 0: replaces the bundle's generation_config value (A/B only)
    uint32_t talker_top_k = 50;
    // Thinker text: the model card's sampling (temperature 0.6, top-p 0.95, top-k 20). Greedy text loops on unclear
    // audio (a 2.7 s mic question looped "відтворити аудіо, відтворити відео" for 400 tokens, 2026-12-10).
    float thinker_temperature = 0.6f, thinker_top_p = 0.95f;
    uint32_t thinker_top_k = 20;
    float cp_temperature = 1.0f, cp_top_p = 0.8f;
    uint32_t cp_top_k = 50;
    uint32_t tail_skip = 0;  // decode: drop missed experts of router rank >= this (Thinker top-8 scale; 0 = off), D19
    bool map_cold = true;  // audio encoder and Talker/CodePredictor slab as file-backed mmap, not private copies (D19)
    bool cp_q8 = true;  // CodePredictor weights as Q8 (packed at load from BF16); false keeps BF16 (D19)
    bool verbose = true;
    // Conversation memory (serve mode): every speech_to_speech call continues the dialogue, its question and answer
    // stay in the Thinker KV and the next question is prefilled after them; the oldest turns are dropped when the
    // next one would not fit in max_seq. Off: each call is a fresh single-turn dialogue (CLI, parity, benchmarks).
    bool conversation = false;
    uint32_t talker_reserve = 750;  // frames (60 s of speech) kept free in the Talker KV when dropping old turns
};

// The model card's system prompt for spoken interaction (Qwen3-Omni-30B-A3B-Instruct README, audio-visual chat):
// short spoken replies, no symbols, and "the same language strictly as the user". Without it the model answered a
// Russian question in Ukrainian and rambled (2026-12-10).
extern const char* kVoiceSystemPrompt;

struct Stats {
    double mel_ms = 0, aut_ms = 0;
    double thinker_prefill_ms = 0, thinker_decode_ms = 0;
    uint32_t prompt_tokens = 0, gen_tokens = 0;
    uint32_t prefix_reused = 0;  // rows (system turn, earlier dialogue) whose KV was reused instead of prefilled
    uint32_t turns = 0, dropped_turns = 0;  // earlier dialogue turns in this prompt, and turns dropped to fit max_seq
    bool cancelled = false;
    double talker_prefill_ms = 0, frame_ms = 0;  // frame_ms: Talker + CodePredictor, one GPU command buffer per frame
    double first_audio_ms = 0;                    // call start (question received) -> first audio chunk ready
    // milestones on the way to the first audio, ms from call start: audio encoded, Thinker prefill done, Talker
    // prefill done, first chunk's frames done (Code2Wav starts); first_c2w_ms is that chunk's Code2Wav time
    double at_audio_ms = 0, at_prefill_ms = 0, at_talker_ms = 0, at_frames_ms = 0, first_c2w_ms = 0;
    uint32_t frames = 0;
    bool thinker_eos = false, talker_eos = false;  // each stopped by itself (EOS), not at max_tokens / max_frames
    double code2wav_ms = 0;
    uint64_t thinker_hits = 0, thinker_misses = 0, talker_hits = 0, talker_misses = 0, thinker_skipped = 0;
    double peak_footprint_mib = 0;
    double mapped_resident_mib = 0;  // file-backed weight pages in RAM at the end of the call (not in the footprint)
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

    // Whole pipeline, streamed: the Talker starts after the first answer token and runs interleaved with the
    // Thinker; 24 kHz audio goes to `sink` chunk by chunk as Code2Wav finishes it (and into out.wav).
    // speaker: "ethan" | "chelsie" | "aiden".
    // text_sink gets the whole answer text once, as soon as the Thinker finishes (long before the audio ends).
    using AudioSink = std::function<void(const float* pcm, size_t n)>;
    using TextSink = std::function<void(const std::string& text)>;
    bool speech_to_speech(const std::vector<float>& wav16k, const std::string& speaker, uint32_t max_tokens,
                          uint32_t max_frames, Reply& out, std::string& err, const AudioSink& sink = {},
                          const TextSink& text_sink = {});

    // ---- Node-level API (used by the parity harness and by streaming front-ends) ----
    std::vector<float> mel(const std::vector<float>& wav16k, uint32_t& T_mel);              // [128, T_mel]
    std::vector<float> encode_audio(const std::vector<float>& mel, uint32_t T_mel, uint32_t& n_audio);  // [n, 2048]
    std::vector<int32_t> build_prompt(uint32_t n_audio) const;
    std::vector<float> thinker_embed(int32_t id);                                           // [2048]

    // Thinker: reset KV, then one position at a time. logits [vocab] and hidden [2048] are optional outputs.
    void thinker_reset();
    void thinker_step(const float* emb, float* logits, float* accept_hidden);
    // n positions at once (layer-major prefill); accept_hidden_rows [n, 2048], logits of the last row.
    void thinker_prefill(const float* emb, uint32_t n, float* logits, float* accept_hidden_rows);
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

    // Conversation memory (Options::conversation): forget the dialogue; the system turn's KV stays reusable.
    void reset_conversation();
    // Thread-safe: stops the running speech_to_speech at the next token or frame. The answer so far stays in the
    // dialogue (the user heard part of it), closed with im_end by the next question.
    void cancel(bool on = true);  // false clears a pending cancel (the front end does it between requests)
    // A small GPU job (the audio encoder on 0.5 s of silence): the first GPU job after ~10 s of quiet costs 350-500 ms
    // more (D19), so a front end runs this while the user is still talking. Returns its wall time in ms.
    double warm();

    std::string decode_text(const std::vector<int32_t>& ids) const;
    const Stats& stats() const;
    void release_aut();  // frees the 1.2 GiB audio encoder slab (phased mode)

private:
    struct Impl;
    Impl* impl_;
    bool talker_prefix(const std::vector<int32_t>& ids, uint32_t prompt_len, const std::vector<float>& hidden,
                       const std::vector<float>& embeds, const std::string& speaker, std::vector<float>& talker_in,
                       uint32_t& asst_start, std::string& err);
};

double footprint_mib();
double now_ms();

}  // namespace uomni
