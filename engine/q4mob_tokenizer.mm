#import <Foundation/Foundation.h>

#include "q4mob_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <vector>

namespace q4mob {

namespace {

constexpr uint32_t kHashSize = 1u << 19; // 524,288 slots (~50% load factor for 248,044 entries -> 2 MiB)
constexpr uint32_t kHashMask = kHashSize - 1;
constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;

inline uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

size_t decode_b64(const char* src, size_t len, uint8_t* dst) {
    size_t out = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == '=') break;
        int v = b64_val(c);
        if (v < 0) continue;
        buf = (buf << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out++] = uint8_t((buf >> bits) & 0xFFu);
        }
    }
    return out;
}

}  // namespace

struct Tokenizer::Impl {
    bool loaded = false;
    std::vector<uint8_t> arena;
    std::vector<uint32_t> tok_off;
    std::vector<uint16_t> tok_len;
    std::vector<uint32_t> ht;
    NSRegularExpression* pat = nil;
    int32_t first_special = 248044;  // ids at or above this are control tokens, skipped by decode()
    std::unordered_map<std::string, int32_t> specials;
    // D32 chat_format.json pieces (empty has_chat = Qwen4 hardcoded template)
    bool has_chat = false;
    std::string cf_first_user_prefix, cf_gen_suffix, cf_followup_prefix, cf_system_prefix, cf_system_to_user;

    void reset_tables(size_t n_ids) {
        arena.clear();
        tok_off.assign(n_ids, 0);
        tok_len.assign(n_ids, 0);
        ht.assign(kHashSize, kEmptySlot);
    }

    void insert(uint32_t rank, const uint8_t* bytes, size_t n) {
        if (rank >= tok_off.size()) {
            tok_off.resize(rank + 1, 0);
            tok_len.resize(rank + 1, 0);
        }
        tok_off[rank] = uint32_t(arena.size());
        tok_len[rank] = uint16_t(n);
        arena.insert(arena.end(), bytes, bytes + n);
        uint32_t slot = uint32_t(fnv1a64(bytes, n)) & kHashMask;
        while (ht[slot] != kEmptySlot) slot = (slot + 1) & kHashMask;
        ht[slot] = rank;
    }

    int32_t lookup(const uint8_t* p, size_t n) const {
        uint64_t h = fnv1a64(p, n);
        uint32_t slot = uint32_t(h) & kHashMask;
        while (true) {
            uint32_t rank = ht[slot];
            if (rank == kEmptySlot) return -1;
            if (tok_len[rank] == n && std::memcmp(arena.data() + tok_off[rank], p, n) == 0) {
                return int32_t(rank);
            }
            slot = (slot + 1) & kHashMask;
        }
    }

    void bpe_merge(const uint8_t* piece, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        int32_t direct = lookup(piece, len);
        if (direct >= 0) {
            out.push_back(direct);
            return;
        }
        // Standard tiktoken byte-pair merge algorithm
        std::vector<std::pair<size_t, int32_t>> parts;
        parts.reserve(len + 1);
        for (size_t i = 0; i < len; ++i) {
            parts.push_back({i, std::numeric_limits<int32_t>::max()});
        }
        parts.push_back({len, std::numeric_limits<int32_t>::max()});

        auto get_rank = [&](size_t idx) -> int32_t {
            if (idx + 2 >= parts.size()) return std::numeric_limits<int32_t>::max();
            size_t s = parts[idx].first;
            size_t e = parts[idx + 2].first;
            int32_t r = lookup(piece + s, e - s);
            return r >= 0 ? r : std::numeric_limits<int32_t>::max();
        };

        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            parts[i].second = get_rank(i);
        }

        while (parts.size() > 2) {
            int32_t min_rank = std::numeric_limits<int32_t>::max();
            size_t min_i = 0;
            for (size_t i = 0; i + 2 < parts.size(); ++i) {
                if (parts[i].second < min_rank) {
                    min_rank = parts[i].second;
                    min_i = i;
                }
            }
            if (min_rank == std::numeric_limits<int32_t>::max()) break;
            parts.erase(parts.begin() + ptrdiff_t(min_i + 1));
            parts[min_i].second = get_rank(min_i);
            if (min_i > 0) parts[min_i - 1].second = get_rank(min_i - 1);
        }

        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            size_t s = parts[i].first;
            size_t e = parts[i + 1].first;
            int32_t r = lookup(piece + s, e - s);
            if (r >= 0) out.push_back(r);
        }
    }
};

Tokenizer::Tokenizer() : impl_(new Impl()) {}
Tokenizer::~Tokenizer() { delete impl_; }

bool Tokenizer::load(const std::string& tiktoken_path, std::string& error_out) {
    @autoreleasepool {
        std::ifstream f(tiktoken_path, std::ios::binary);
        if (!f) {
            error_out = "Cannot open tiktoken.model";
            return false;
        }
        impl_->arena.clear();
        impl_->arena.reserve(2400000);
        impl_->tok_off.assign(248320, 0);
        impl_->tok_len.assign(248320, 0);
        impl_->ht.assign(kHashSize, kEmptySlot);

        uint8_t tmp[512];
        std::string line;
        uint32_t max_rank = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            uint32_t rank = uint32_t(std::strtoul(line.c_str() + sp + 1, nullptr, 10));
            if (rank >= impl_->tok_off.size()) {
                impl_->tok_off.resize(rank + 1, 0);
                impl_->tok_len.resize(rank + 1, 0);
            }
            size_t n = decode_b64(line.c_str(), sp, tmp);
            uint32_t off = uint32_t(impl_->arena.size());
            impl_->arena.insert(impl_->arena.end(), tmp, tmp + n);
            impl_->tok_off[rank] = off;
            impl_->tok_len[rank] = uint16_t(n);
            if (rank > max_rank) max_rank = rank;

            uint64_t h = fnv1a64(tmp, n);
            uint32_t slot = uint32_t(h) & kHashMask;
            while (impl_->ht[slot] != kEmptySlot) {
                slot = (slot + 1) & kHashMask;
            }
            impl_->ht[slot] = rank;
        }

        // Exact Qwen4 tiktoken pre-tokenization pattern (ICU regex via NSRegularExpression)
        NSString* patStr = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        NSError* err = nil;
        impl_->pat = [NSRegularExpression regularExpressionWithPattern:patStr options:0 error:&err];
        if (!impl_->pat) {
            error_out = std::string("Regex compile failed: ") + (err ? err.localizedDescription.UTF8String : "");
            return false;
        }
        impl_->loaded = true;
        return true;
    }
}

bool Tokenizer::load_hf_json(const std::string& path, std::string& error_out) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:@(path.c_str())];
        if (!data) { error_out = "Cannot open " + path; return false; }
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        NSDictionary* vocab = root[@"model"][@"vocab"];
        if (![vocab isKindOfClass:[NSDictionary class]]) { error_out = "tokenizer.json has no model.vocab"; return false; }

        // GPT-2 byte-level alphabet: printable bytes map to themselves, the rest to U+0100 + k.
        uint8_t unicode_to_byte[512];
        std::memset(unicode_to_byte, 0, sizeof(unicode_to_byte));
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            int cp = printable ? b : 256 + extra++;
            unicode_to_byte[cp] = uint8_t(b);
        }

        impl_->reset_tables(vocab.count + 512);
        impl_->arena.reserve(vocab.count * 8);
        std::vector<uint8_t> bytes;
        for (NSString* key in vocab) {
            uint32_t rank = [vocab[key] unsignedIntValue];
            bytes.clear();
            NSUInteger n = key.length;
            for (NSUInteger i = 0; i < n; ++i) {
                unichar c = [key characterAtIndex:i];
                if (c >= 512) { bytes.clear(); break; }
                bytes.push_back(unicode_to_byte[c]);
            }
            if (!bytes.empty()) impl_->insert(rank, bytes.data(), bytes.size());
        }

        impl_->specials.clear();
        impl_->first_special = std::numeric_limits<int32_t>::max();
        for (NSDictionary* t in root[@"added_tokens"]) {
            NSString* content = t[@"content"];
            int32_t id = [t[@"id"] intValue];
            const char* c = content.UTF8String;
            impl_->specials[c] = id;
            impl_->insert(uint32_t(id), reinterpret_cast<const uint8_t*>(c), std::strlen(c));
            // decode() skips the control tokens; they sit in one contiguous block after the BPE vocab
            if ([t[@"special"] boolValue] && id < impl_->first_special) impl_->first_special = id;
        }

        NSString* patStr = nil;
        NSDictionary* pre = root[@"pre_tokenizer"];
        NSArray* steps = [pre[@"type"] isEqualToString:@"Sequence"] ? pre[@"pretokenizers"] : @[ pre ];
        for (NSDictionary* st in steps) {
            if ([st[@"type"] isEqualToString:@"Split"]) patStr = st[@"pattern"][@"Regex"];
        }
        if (!patStr) { error_out = "tokenizer.json has no Split pre-tokenizer regex"; return false; }
        impl_->pat = [NSRegularExpression regularExpressionWithPattern:patStr options:0 error:&err];
        if (!impl_->pat) {
            error_out = std::string("Regex compile failed: ") + (err ? err.localizedDescription.UTF8String : "");
            return false;
        }
        impl_->has_chat = false;
        NSString* cf_path = [[@(path.c_str()) stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"chat_format.json"];
        if (NSData* cfd = [NSData dataWithContentsOfFile:cf_path]) {
            NSDictionary* cf = [NSJSONSerialization JSONObjectWithData:cfd options:0 error:nil];
            auto get = [&](NSString* k) -> std::string {
                id v = cf[k];
                return [v isKindOfClass:[NSString class]] ? std::string([(NSString*)v UTF8String]) : std::string();
            };
            if ([cf isKindOfClass:[NSDictionary class]] && cf[@"gen_suffix"]) {
                impl_->cf_first_user_prefix = get(@"first_user_prefix");
                impl_->cf_gen_suffix = get(@"gen_suffix");
                impl_->cf_followup_prefix = get(@"followup_prefix");
                impl_->cf_system_prefix = get(@"system_prefix");
                impl_->cf_system_to_user = get(@"system_to_user");
                impl_->has_chat = true;
            }
        }
        impl_->loaded = true;
        return true;
    }
}

int32_t Tokenizer::special_id(const std::string& text) const {
    auto it = impl_->specials.find(text);
    return it == impl_->specials.end() ? -1 : it->second;
}

bool Tokenizer::is_loaded() const {
    return impl_->loaded;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    if (!impl_->loaded || text.empty()) return ids;
    @autoreleasepool {
        NSString* ns = [[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding];
        if (!ns) return ids;
        NSArray<NSTextCheckingResult*>* matches = [impl_->pat matchesInString:ns options:0 range:NSMakeRange(0, ns.length)];
        for (NSTextCheckingResult* m in matches) {
            NSString* sub = [ns substringWithRange:m.range];
            NSData* utf8 = [sub dataUsingEncoding:NSUTF8StringEncoding];
            if (utf8.length > 0) {
                impl_->bpe_merge(static_cast<const uint8_t*>(utf8.bytes), utf8.length, ids);
            }
        }
    }
    return ids;
}

bool Tokenizer::has_chat_format() const { return impl_->has_chat; }

std::vector<int32_t> Tokenizer::encode_with_specials(const std::string& text) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best = std::string::npos, best_len = 0;
        int32_t best_id = -1;
        for (const auto& kv : impl_->specials) {
            size_t f = text.find(kv.first, pos);
            if (f == std::string::npos) continue;
            if (f < best || (f == best && kv.first.size() > best_len)) { best = f; best_len = kv.first.size(); best_id = kv.second; }
        }
        if (best == std::string::npos) best = text.size();
        if (best > pos) {
            auto seg = encode(text.substr(pos, best - pos));
            out.insert(out.end(), seg.begin(), seg.end());
        }
        if (best_id >= 0) out.push_back(best_id);
        pos = best + best_len;
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode_chat(const std::vector<std::pair<std::string, std::string>>& msgs,
                                            const std::string& system) const {
    std::vector<int32_t> out;
    auto add = [&](const std::vector<int32_t>& v) { out.insert(out.end(), v.begin(), v.end()); };
    if (!impl_->has_chat) {
        // Qwen4 path: the first user turn carries the fixed template; later turns continue it.
        std::string first;
        for (auto& m : msgs) if (m.first == "user") { first = m.second; break; }
        return encode_chat_user(first);
    }
    // Merge consecutive turns of one role; the conversation alternates user / assistant from a user turn.
    std::vector<std::pair<std::string, std::string>> turns;
    for (auto& m : msgs) {
        const std::string role = (m.first == "assistant") ? "assistant" : "user";
        if (turns.empty() && role == "assistant") continue;
        if (!turns.empty() && turns.back().first == role) turns.back().second += "\n\n" + m.second;
        else turns.push_back({role, m.second});
    }
    if (system.empty()) add(encode_with_specials(impl_->cf_first_user_prefix));
    else { add(encode_with_specials(impl_->cf_system_prefix)); add(encode(system)); add(encode_with_specials(impl_->cf_system_to_user)); }
    for (size_t i = 0; i < turns.size(); ++i) {
        if (turns[i].first == "user") {
            if (i > 0) add(encode_with_specials(impl_->cf_followup_prefix));
            add(encode(turns[i].second));
        } else {
            add(encode_with_specials(impl_->cf_gen_suffix));
            add(encode(turns[i].second));
        }
    }
    if (turns.empty() || turns.back().first == "user") add(encode_with_specials(impl_->cf_gen_suffix));
    return out;
}

std::vector<int32_t> Tokenizer::encode_chat_user(const std::string& user_text) const {
    if (impl_->has_chat) {
        std::vector<int32_t> out = encode_with_specials(impl_->cf_first_user_prefix);
        auto body = encode(user_text);
        out.insert(out.end(), body.begin(), body.end());
        auto suf = encode_with_specials(impl_->cf_gen_suffix);
        out.insert(out.end(), suf.begin(), suf.end());
        return out;
    }
    // Exact Qwen4 chat template (non-thinking mode):
    // <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>
    static const int32_t kPrefix[] = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
        248045, 846, 198
    };
    static const int32_t kSuffix[] = {
        248046, 198, 248045, 74455, 198, 248068, 248069
    };
    std::vector<int32_t> out;
    out.insert(out.end(), std::begin(kPrefix), std::end(kPrefix));
    auto body = encode(user_text);
    out.insert(out.end(), body.begin(), body.end());
    out.insert(out.end(), std::begin(kSuffix), std::end(kSuffix));
    return out;
}

std::vector<int32_t> Tokenizer::encode_chat_followup(const std::string& user_text, int32_t pending_tok) const {
    // Continues existing KV/GDN/PLE state:
    // [optional pending_tok if not <|im_end|>] <|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>
    if (impl_->has_chat) {
        std::vector<int32_t> out;
        auto open = encode_with_specials(impl_->cf_followup_prefix);
        // The model's last token is kept unless it is already the turn end the prefix starts with, or a control token.
        if (pending_tok >= 0 && pending_tok < impl_->first_special && (open.empty() || pending_tok != open[0])) {
            out.push_back(pending_tok);
        }
        out.insert(out.end(), open.begin(), open.end());
        auto body = encode(user_text);
        out.insert(out.end(), body.begin(), body.end());
        auto suf = encode_with_specials(impl_->cf_gen_suffix);
        out.insert(out.end(), suf.begin(), suf.end());
        return out;
    }
    static const int32_t kTurnOpen[] = { 248046, 198, 248045, 846, 198 };
    static const int32_t kSuffix[]   = { 248046, 198, 248045, 74455, 198, 248068, 248069 };
    std::vector<int32_t> out;
    if (pending_tok >= 0 && pending_tok != 248046 && pending_tok != 248044) {
        out.push_back(pending_tok);
    }
    out.insert(out.end(), std::begin(kTurnOpen), std::end(kTurnOpen));
    auto body = encode(user_text);
    out.insert(out.end(), body.begin(), body.end());
    out.insert(out.end(), std::begin(kSuffix), std::end(kSuffix));
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (!impl_->loaded || id < 0 || size_t(id) >= impl_->tok_off.size()) return "";
    uint16_t n = impl_->tok_len[id];
    if (n == 0) return "";
    return std::string(reinterpret_cast<const char*>(impl_->arena.data() + impl_->tok_off[id]), n);
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id >= impl_->first_special) continue; // skip control tokens like <|im_end|>
        out += decode_token(id);
    }
    return out;
}

}  // namespace q4mob
