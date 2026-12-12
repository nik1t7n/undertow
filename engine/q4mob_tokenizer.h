#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q4mob {

class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();

    // Loads tiktoken.model (~5 MiB total RAM, <15 ms).
    bool load(const std::string& tiktoken_path, std::string& error_out);

    // Loads a Hugging Face byte-level BPE tokenizer.json (Qwen2/Qwen3 family): vocab ranks, added (special)
    // tokens and the pre-tokenizer Split regex are all read from the file.
    bool load_hf_json(const std::string& tokenizer_json_path, std::string& error_out);

    // Id of a special token by its text (e.g. "<|im_start|>"), -1 if unknown.
    int32_t special_id(const std::string& text) const;
    bool is_loaded() const;

    // Exact Qwen4 tiktoken BPE encoding for arbitrary UTF-8 text (EN/RU/code/emoji).
    std::vector<int32_t> encode(const std::string& text) const;

    // Wraps a first-turn user message in exact Qwen4 non-thinking chat template.
    std::vector<int32_t> encode_chat_user(const std::string& user_text) const;

    // Encodes a follow-up user turn continuing an active conversation (preserves KV/GDN state!).
    // pending_tok: if >= 0 (e.g. 248046 <|im_end|> or last token before Stop), prepended before closing the assistant turn.
    std::vector<int32_t> encode_chat_followup(const std::string& user_text, int32_t pending_tok = 248046) const;

    // D32: chat template as data. A bundle packed by tools/pack_universal_moe.py carries chat_format.json next to
    // tokenizer.json: the pieces of the model's own chat_template.jinja rendered around sentinel messages. When it
    // is present, encode_chat_user / encode_chat_followup / encode_chat follow it; otherwise the Qwen4 template.
    bool has_chat_format() const;
    // Text that may contain special tokens written out (e.g. "<|im_start|>user\n"), encoded with them as ids.
    std::vector<int32_t> encode_with_specials(const std::string& text) const;
    // Whole conversation (user / assistant turns, optional system text) up to the assistant's generation prompt.
    std::vector<int32_t> encode_chat(const std::vector<std::pair<std::string, std::string>>& msgs,
                                     const std::string& system) const;

    // O(1) streaming decode of token IDs into raw UTF-8 bytes.
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace q4mob
