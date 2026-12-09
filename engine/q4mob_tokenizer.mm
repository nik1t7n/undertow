#import <Foundation/Foundation.h>

#include "q4mob_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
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

std::vector<int32_t> Tokenizer::encode_chat_user(const std::string& user_text) const {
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
        if (id >= 248044) continue; // skip special tokens like <|im_end|>
        out += decode_token(id);
    }
    return out;
}

}  // namespace q4mob
