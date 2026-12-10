#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach.h>
#import <fcntl.h>
#import <unistd.h>
#import <sys/stat.h>

#include "uloop_engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>

// =============================================================================
// Utilities
// =============================================================================
static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double get_footprint_gib() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.phys_footprint / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

static uint64_t get_swapouts() {
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS) {
        return vm.swapouts;
    }
    return 0;
}

static std::string thermal_str() {
    switch ([[NSProcessInfo processInfo] thermalState]) {
        case NSProcessInfoThermalStateNominal:  return "nominal";
        case NSProcessInfoThermalStateFair:     return "fair";
        case NSProcessInfoThermalStateSerious:  return "serious";
        case NSProcessInfoThermalStateCritical: return "critical";
    }
    return "unknown";
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static id<MTLBuffer> load_file_nocache(id<MTLDevice> dev, const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return nil;
    fcntl(fd, F_GLOBAL_NOCACHE, 1);
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return nil; }
    size_t sz = (size_t)st.st_size;
    id<MTLBuffer> buf = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) { close(fd); return nil; }
    uint8_t* dst = (uint8_t*)buf.contents;
    size_t off = 0;
    while (off < sz) {
        size_t chunk = std::min<size_t>(sz - off, 64ULL * 1024 * 1024);
        ssize_t n = read(fd, dst + off, chunk);
        if (n <= 0) { close(fd); return nil; }
        off += (size_t)n;
    }
    close(fd);
    return buf;
}

// =============================================================================
// Universal Zero-Dependency HuggingFace BPE Tokenizer (ByteLevel & Metaspace+ByteFallback)
// =============================================================================
struct UloopTokenizer {
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> special_tokens;
    std::vector<std::string> special_list;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    bool is_byte_level = true;
    bool metaspace_split = false;
    bool prepend_first = false;
    NSRegularExpression* pre_regex = nil;

    void init_byte_table() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        bool in_bs[256] = {};
        for (int b : bs) in_bs[b] = true;
        int cs[256] = {};
        for (int b : bs) cs[b] = b;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!in_bs[b]) { cs[b] = 256 + n; ++n; }
            int cp = cs[b];
            char buf[8];
            if (cp < 0x80) {
                buf[0] = (char)cp; buf[1] = 0;
            } else {
                buf[0] = (char)(0xC0 | (cp >> 6));
                buf[1] = (char)(0x80 | (cp & 0x3F));
                buf[2] = 0;
            }
            byte_to_utf8[b] = buf;
            utf8_to_byte[buf] = (uint8_t)b;
        }
    }

    bool load(const std::string& json_path) {
        init_byte_table();
        NSData* data = [NSData dataWithContentsOfFile:@(json_path.c_str())];
        if (!data) return false;
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root || err) return false;

        // Detect ByteLevel vs SentencePiece Metaspace + ByteFallback
        NSDictionary* pt = root[@"pre_tokenizer"];
        if ([pt isKindOfClass:[NSDictionary class]]) {
            if ([pt[@"type"] isEqualToString:@"Metaspace"]) {
                is_byte_level = false;
                metaspace_split = [pt[@"split"] boolValue];
                NSString* ps = pt[@"prepend_scheme"];
                prepend_first = [ps isEqualToString:@"first"] || [ps isEqualToString:@"always"];
            }
        }
        NSDictionary* dec = root[@"decoder"];
        if ([dec isKindOfClass:[NSDictionary class]]) {
            NSString* dt = dec[@"type"];
            if ([dt isEqualToString:@"Metaspace"]) is_byte_level = false;
            if ([dt isEqualToString:@"Sequence"]) {
                for (NSDictionary* sub in dec[@"decoders"]) {
                    if ([sub[@"type"] isEqualToString:@"ByteFallback"]) is_byte_level = false;
                }
            }
        }

        NSDictionary* model = root[@"model"];
        NSDictionary* vdict = model[@"vocab"];
        int32_t max_id = 0;
        vocab.reserve(vdict.count + 256);
        for (NSString* k in vdict) {
            int32_t id = [vdict[k] intValue];
            vocab[k.UTF8String] = id;
            if (id > max_id) max_id = id;
        }
        NSArray* added = root[@"added_tokens"];
        for (NSDictionary* a in added) {
            std::string s = [a[@"content"] UTF8String];
            int32_t id = [a[@"id"] intValue];
            vocab[s] = id;
            special_tokens[s] = id;
            special_list.push_back(s);
            if (id > max_id) max_id = id;
        }
        id_to_token.assign((size_t)max_id + 1, "");
        for (const auto& kv : vocab) {
            if (kv.second >= 0 && (size_t)kv.second < id_to_token.size()) {
                id_to_token[kv.second] = kv.first;
            }
        }
        std::sort(special_list.begin(), special_list.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

        NSArray* merges = model[@"merges"];
        merge_ranks.reserve(merges.count);
        for (NSUInteger i = 0; i < merges.count; ++i) {
            id entry = merges[i];
            std::string key;
            if ([entry isKindOfClass:[NSArray class]]) {
                NSArray* pair = (NSArray*)entry;
                key = std::string([pair[0] UTF8String]) + " " + std::string([pair[1] UTF8String]);
            } else if ([entry isKindOfClass:[NSString class]]) {
                key = [(NSString*)entry UTF8String];
            }
            merge_ranks[key] = (int32_t)i;
        }

        NSString* pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        if ([pt isKindOfClass:[NSDictionary class]]) {
            if ([pt[@"type"] isEqualToString:@"Sequence"]) {
                for (NSDictionary* sub in pt[@"pretokenizers"]) {
                    if ([sub[@"type"] isEqualToString:@"Split"] && [sub[@"pattern"] isKindOfClass:[NSDictionary class]] && sub[@"pattern"][@"Regex"]) {
                        pattern = sub[@"pattern"][@"Regex"];
                        break;
                    }
                }
            } else if ([pt[@"type"] isEqualToString:@"Split"] && [pt[@"pattern"] isKindOfClass:[NSDictionary class]] && pt[@"pattern"][@"Regex"]) {
                pattern = pt[@"pattern"][@"Regex"];
            }
        }
        pre_regex = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
        if (!pre_regex) {
            pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
            pre_regex = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
        }
        return pre_regex != nil;
    }

    void bpe_encode_chunk(const std::string& utf8_chunk, std::vector<int32_t>& out) const {
        if (utf8_chunk.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(utf8_chunk.size());
        if (is_byte_level) {
            for (unsigned char c : utf8_chunk) syms.push_back(byte_to_utf8[c]);
        } else {
            // SentencePiece Metaspace + ByteFallback (<0xXX>)
            size_t i = 0;
            while (i < utf8_chunk.size()) {
                unsigned char c = (unsigned char)utf8_chunk[i];
                size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
                if (i + len > utf8_chunk.size()) len = 1;
                std::string ch = utf8_chunk.substr(i, len);
                if (vocab.count(ch)) {
                    syms.push_back(ch);
                } else {
                    for (size_t k = 0; k < len; ++k) {
                        char hex[8];
                        snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)utf8_chunk[i + k]);
                        syms.push_back(hex);
                    }
                }
                i += len;
            }
        }
        while (syms.size() >= 2) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_ranks.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string a = syms[best_idx], b = syms[best_idx + 1];
            std::string merged = a + b;
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(syms[i]);
                    i += 1;
                }
            }
            syms.swap(next);
        }
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        size_t pos = 0;
        bool is_first_seg = true;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            std::string best_sp;
            for (const auto& sp : special_list) {
                size_t p = text.find(sp, pos);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_sp = sp;
                }
            }
            std::string seg = (best_pos == std::string::npos) ? text.substr(pos) : text.substr(pos, best_pos - pos);
            if (!seg.empty()) {
                if (is_byte_level) {
                    NSString* ns = [NSString stringWithUTF8String:seg.c_str()];
                    NSArray<NSTextCheckingResult*>* matches = [pre_regex matchesInString:ns options:0 range:NSMakeRange(0, ns.length)];
                    for (NSTextCheckingResult* m in matches) {
                        NSString* sub = [ns substringWithRange:m.range];
                        bpe_encode_chunk(sub.UTF8String, ids);
                    }
                } else {
                    // Metaspace: replace ASCII space with U+2581 (\xE2\x96\x81)
                    std::string mseg;
                    mseg.reserve(seg.size() * 2);
                    if (is_first_seg && prepend_first && seg[0] != ' ') {
                        mseg.append("\xE2\x96\x81");
                    }
                    for (char c : seg) {
                        if (c == ' ') mseg.append("\xE2\x96\x81");
                        else mseg.push_back(c);
                    }
                    bpe_encode_chunk(mseg, ids);
                }
                is_first_seg = false;
            }
            if (best_pos == std::string::npos) break;
            ids.push_back(special_tokens.at(best_sp));
            pos = best_pos + best_sp.size();
            is_first_seg = false;
        }
        return ids;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_token.size()) return "";
        const std::string& tok = id_to_token[id];
        if (special_tokens.count(tok)) return tok;
        if (!is_byte_level) {
            if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
                unsigned int v = 0;
                if (sscanf(tok.c_str() + 3, "%02X", &v) == 1) {
                    return std::string(1, (char)(v & 0xFFu));
                }
            }
            std::string out;
            size_t i = 0;
            while (i < tok.size()) {
                if (i + 2 < tok.size() && (uint8_t)tok[i] == 0xE2 && (uint8_t)tok[i+1] == 0x96 && (uint8_t)tok[i+2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(tok[i++]);
                }
            }
            return out;
        }
        std::string raw;
        raw.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
            if (i + len > tok.size()) len = 1;
            std::string ch = tok.substr(i, len);
            auto it = utf8_to_byte.find(ch);
            if (it != utf8_to_byte.end()) raw.push_back((char)it->second);
            else raw.append(ch);
            i += len;
        }
        return raw;
    }
};

// =============================================================================
// Weight Metadata Structures
// =============================================================================
struct Q4Ref {
    uint32_t out_dim = 0;
    uint32_t in_dim  = 0;
    size_t q_off = 0, s_off = 0, b_off = 0;
};

struct F32Ref {
    size_t off = 0;
    size_t bytes = 0;
};

struct UloopLayerRef {
    F32Ref input_ln;
    F32Ref input_ln_2;
    F32Ref post_attn_ln;
    F32Ref post_attn_ln_2;
    Q4Ref q_proj, k_proj, v_proj, o_proj;
    Q4Ref gate_proj, up_proj, down_proj;
};

static Q4Ref parse_q4(NSDictionary* d) {
    Q4Ref r;
    NSArray* sh = d[@"shape"];
    r.out_dim = [sh[0] unsignedIntValue];
    r.in_dim  = [sh[1] unsignedIntValue];
    r.q_off = [d[@"q_offset"] unsignedLongLongValue];
    r.s_off = [d[@"s_offset"] unsignedLongLongValue];
    r.b_off = [d[@"b_offset"] unsignedLongLongValue];
    return r;
}

static F32Ref parse_f32(NSDictionary* d) {
    F32Ref r;
    if (!d) return r;
    r.off = [d[@"offset"] unsignedLongLongValue];
    r.bytes = [d[@"bytes"] unsignedLongLongValue];
    return r;
}

// =============================================================================
// UloopEngine::Impl
// =============================================================================
struct UloopEngine::Impl {
    std::string bundle_dir;
    std::string model_type;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;

    id<MTLComputePipelineState> pso_q4_t1 = nil;
    id<MTLComputePipelineState> pso_q4_batch = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_add = nil;
    id<MTLComputePipelineState> pso_add = nil;
    id<MTLComputePipelineState> pso_silu_mul = nil;
    id<MTLComputePipelineState> pso_rope_kv = nil;
    id<MTLComputePipelineState> pso_attn = nil;

    // Config
    uint32_t num_layers = 0;
    uint32_t num_loops = 1;
    uint32_t hidden_size = 0;
    uint32_t inter_size = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 0;
    float rms_eps = 1e-6f;
    float log_rope_theta = 0.0f;
    bool sandwich_norm = false;
    bool loop_final_norm = true;
    bool has_exit_gate = false;
    float default_exit_threshold = 1.0f;
    int32_t bos_id = 1;
    std::vector<int32_t> eos_ids;
    uint32_t max_seq = 4096;

    // Weights & SSD embed fd
    int embed_fd = -1;
    id<MTLBuffer> wBuf = nil;
    std::vector<UloopLayerRef> layers;
    F32Ref final_norm;
    F32Ref exit_gate_w, exit_gate_b;
    Q4Ref lm_head;

    // Persistent KV cache + scratch workspace (supports T up to 8!)
    id<MTLBuffer> kCache = nil;
    id<MTLBuffer> vCache = nil;
    id<MTLBuffer> hBuf = nil;       // [8, D] shared
    id<MTLBuffer> xNorm = nil;      // [8, D] private
    id<MTLBuffer> qBuf = nil;       // [8, Hq * Dh] private
    id<MTLBuffer> kBuf = nil;       // [8, Hkv * Dh] private
    id<MTLBuffer> vBuf = nil;       // [8, Hkv * Dh] private
    id<MTLBuffer> attnOut = nil;    // [8, Hq * Dh] private
    id<MTLBuffer> projOut = nil;    // [8, D] private
    id<MTLBuffer> gateBuf = nil;    // [8, Inter] private
    id<MTLBuffer> upBuf = nil;      // [8, Inter] private
    id<MTLBuffer> logitsBuf = nil;  // [V] shared

    UloopTokenizer tokenizer;

    ~Impl() {
        if (embed_fd >= 0) close(embed_fd);
    }

    // Zero-RAM SSD pread of token embeddings (FP16 -> FP32 directly into hBuf.contents!)
    void read_embeddings_ssd(const int32_t* ids, uint32_t T, float* dst_f32) {
        std::vector<uint16_t> row_f16(hidden_size);
        const size_t row_bytes = (size_t)hidden_size * 2;
        for (uint32_t t = 0; t < T; ++t) {
            int32_t tid = std::clamp(ids[t], 0, (int32_t)vocab_size - 1);
            off_t off = (off_t)tid * (off_t)row_bytes;
            ssize_t got = pread(embed_fd, row_f16.data(), row_bytes, off);
            if (got != (ssize_t)row_bytes) memset(row_f16.data(), 0, row_bytes);
            float* out = dst_f32 + (size_t)t * hidden_size;
            for (uint32_t d = 0; d < hidden_size; ++d) out[d] = fp16_to_f32(row_f16[d]);
        }
    }

    void encode_q4_linear(id<MTLCommandBuffer> cb, id<MTLBuffer> x, const Q4Ref& w, id<MTLBuffer> y, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (T == 1u) {
            [enc setComputePipelineState:pso_q4_t1];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:wBuf offset:w.q_off atIndex:1];
            [enc setBuffer:wBuf offset:w.s_off atIndex:2];
            [enc setBuffer:wBuf offset:w.b_off atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&w.out_dim length:4 atIndex:5];
            [enc setBytes:&w.in_dim length:4 atIndex:6];
            uint32_t tgs = (w.out_dim + 7u) / 8u;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_q4_batch];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:wBuf offset:w.q_off atIndex:1];
            [enc setBuffer:wBuf offset:w.s_off atIndex:2];
            [enc setBuffer:wBuf offset:w.b_off atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&w.out_dim length:4 atIndex:5];
            [enc setBytes:&w.in_dim length:4 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            uint32_t tgs = (w.out_dim + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
    }

    void encode_rmsnorm(id<MTLCommandBuffer> cb, id<MTLBuffer> x, const F32Ref& w, id<MTLBuffer> out, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:wBuf offset:w.off atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&hidden_size length:4 atIndex:3];
        [enc setBytes:&rms_eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    void encode_rmsnorm_add(id<MTLCommandBuffer> cb, id<MTLBuffer> h, id<MTLBuffer> x, const F32Ref& w, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rmsnorm_add];
        [enc setBuffer:h offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:wBuf offset:w.off atIndex:2];
        [enc setBytes:&hidden_size length:4 atIndex:3];
        [enc setBytes:&rms_eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    void encode_add_inplace(id<MTLCommandBuffer> cb, id<MTLBuffer> a, id<MTLBuffer> b, uint32_t N) {
        uint32_t N4 = (N + 3u) >> 2;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_add];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    // Encode one full loop pass (all num_layers layers + loop final norm if enabled)
    void encode_one_loop_pass(id<MTLCommandBuffer> cb, uint32_t loop_idx, uint32_t pos0, uint32_t T) {
        for (uint32_t l = 0; l < num_layers; ++l) {
            const auto& lay = layers[l];
            uint32_t kv_slot = loop_idx * num_layers + l;

            // 1. Attention block
            encode_rmsnorm(cb, hBuf, lay.input_ln, xNorm, T);
            encode_q4_linear(cb, xNorm, lay.q_proj, qBuf, T);
            encode_q4_linear(cb, xNorm, lay.k_proj, kBuf, T);
            encode_q4_linear(cb, xNorm, lay.v_proj, vBuf, T);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_rope_kv];
                [enc setBuffer:qBuf offset:0 atIndex:0];
                [enc setBuffer:kBuf offset:0 atIndex:1];
                [enc setBuffer:vBuf offset:0 atIndex:2];
                [enc setBuffer:kCache offset:0 atIndex:3];
                [enc setBuffer:vCache offset:0 atIndex:4];
                [enc setBytes:&T length:4 atIndex:5];
                [enc setBytes:&pos0 length:4 atIndex:6];
                [enc setBytes:&num_heads length:4 atIndex:7];
                [enc setBytes:&num_kv_heads length:4 atIndex:8];
                [enc setBytes:&head_dim length:4 atIndex:9];
                [enc setBytes:&kv_slot length:4 atIndex:10];
                [enc setBytes:&max_seq length:4 atIndex:11];
                [enc setBytes:&log_rope_theta length:4 atIndex:12];
                [enc dispatchThreads:MTLSizeMake(head_dim >> 1, num_heads, T)
               threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_attn];
                [enc setBuffer:qBuf offset:0 atIndex:0];
                [enc setBuffer:kCache offset:0 atIndex:1];
                [enc setBuffer:vCache offset:0 atIndex:2];
                [enc setBuffer:attnOut offset:0 atIndex:3];
                [enc setBytes:&T length:4 atIndex:4];
                [enc setBytes:&pos0 length:4 atIndex:5];
                [enc setBytes:&num_heads length:4 atIndex:6];
                [enc setBytes:&num_kv_heads length:4 atIndex:7];
                [enc setBytes:&kv_slot length:4 atIndex:8];
                [enc setBytes:&max_seq length:4 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(T, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
            }
            encode_q4_linear(cb, attnOut, lay.o_proj, projOut, T);
            if (sandwich_norm) {
                encode_rmsnorm_add(cb, hBuf, projOut, lay.input_ln_2, T);
            } else {
                encode_add_inplace(cb, hBuf, projOut, T * hidden_size);
            }

            // 2. SwiGLU MLP block
            encode_rmsnorm(cb, hBuf, lay.post_attn_ln, xNorm, T);
            encode_q4_linear(cb, xNorm, lay.gate_proj, gateBuf, T);
            encode_q4_linear(cb, xNorm, lay.up_proj, upBuf, T);
            {
                uint32_t N = T * inter_size;
                uint32_t N4 = (N + 3u) >> 2;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_silu_mul];
                [enc setBuffer:gateBuf offset:0 atIndex:0];
                [enc setBuffer:upBuf offset:0 atIndex:1];
                [enc setBytes:&N length:4 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_q4_linear(cb, gateBuf, lay.down_proj, projOut, T);
            if (sandwich_norm) {
                encode_rmsnorm_add(cb, hBuf, projOut, lay.post_attn_ln_2, T);
            } else {
                encode_add_inplace(cb, hBuf, projOut, T * hidden_size);
            }
        }

        if (loop_final_norm) {
            // Apply model.norm at end of every loop (matches both Nanbeige & Ouro!)
            encode_rmsnorm(cb, hBuf, final_norm, hBuf, T);
        }
    }

    float eval_exit_gate_cpu(const float* h_vec) const {
        if (!has_exit_gate) return 0.0f;
        const float* gw = (const float*)((const uint8_t*)wBuf.contents + exit_gate_w.off);
        float acc = 0.0f;
        for (uint32_t d = 0; d < hidden_size; ++d) acc += h_vec[d] * gw[d];
        if (exit_gate_b.bytes >= 4) {
            const float* gb = (const float*)((const uint8_t*)wBuf.contents + exit_gate_b.off);
            acc += gb[0];
        }
        return 1.0f / (1.0f + std::exp(-std::clamp(acc, -40.0f, 40.0f)));
    }

    int32_t sample_logits(const float* logits, float temp, float top_p, int top_k, std::mt19937_64& rng) const {
        if (temp <= 1e-4f) {
            int32_t best = 0;
            float bv = -1e30f;
            for (uint32_t i = 0; i < vocab_size; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = (int32_t)i; }
            }
            return best;
        }
        int k = (top_k > 0 && (uint32_t)top_k < vocab_size) ? top_k : 40;
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(vocab_size);
        float max_v = -1e30f;
        for (uint32_t i = 0; i < vocab_size; ++i) if (logits[i] > max_v) max_v = logits[i];
        float inv_t = 1.0f / temp;
        for (uint32_t i = 0; i < vocab_size; ++i) {
            float v = (logits[i] - max_v) * inv_t;
            if (v > -20.0f) top.push_back({v, (int32_t)i});
        }
        if ((int)top.size() > k) {
            std::nth_element(top.begin(), top.begin() + k, top.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize(k);
        }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double sum = 0.0;
        std::vector<double> probs(top.size());
        for (size_t i = 0; i < top.size(); ++i) {
            probs[i] = std::exp((double)top[i].first);
            sum += probs[i];
        }
        double cum = 0.0;
        size_t keep = top.size();
        for (size_t i = 0; i < top.size(); ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= (double)top_p) { keep = i + 1; break; }
        }
        std::uniform_real_distribution<double> u01(0.0, cum);
        double r = u01(rng), acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return top[i].second;
        }
        return top[0].second;
    }

    std::string format_chat(const UloopGenParams& p) const {
        if (p.raw_prompt) return p.prompt;
        std::string s;
        if (!p.system_prompt.empty()) {
            s += "<|im_start|>system\n" + p.system_prompt + "<|im_end|>\n";
        } else if (model_type == "ouro") {
            s += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
        }
        s += "<|im_start|>user\n" + p.prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (p.enable_thinking) {
            s += "<think>\n";
        } else if (model_type == "nanbeige") {
            s += "<think>\n\n</think>\n\n";
        }
        return s;
    }
};

// =============================================================================
// Public API
// =============================================================================
UloopEngine::UloopEngine() : impl_(new Impl()) {}
UloopEngine::~UloopEngine() { delete impl_; }

bool UloopEngine::load_bundle(const std::string& bundle_dir,
                              const std::string& metal_shader_path,
                              int max_seq_req) {
    @autoreleasepool {
        impl_->bundle_dir = bundle_dir;
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) { fprintf(stderr, "No Metal device\n"); return false; }
        impl_->cmdQ = [impl_->dev newCommandQueue];

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(metal_shader_path.c_str()) encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Cannot read shader %s\n", metal_shader_path.c_str()); return false; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", err.localizedDescription.UTF8String); return false; }

        auto mkPso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { fprintf(stderr, "Missing fn %s\n", name.UTF8String); return nil; }
            NSError* pe = nil;
            id<MTLComputePipelineState> p = [impl_->dev newComputePipelineStateWithFunction:fn error:&pe];
            if (!p) fprintf(stderr, "PSO err %s: %s\n", name.UTF8String, pe.localizedDescription.UTF8String);
            return p;
        };

        impl_->pso_q4_t1       = mkPso(@"uloop_q4_g32_gemv_t1");
        impl_->pso_q4_batch    = mkPso(@"uloop_q4_g32_gemm_batch");
        impl_->pso_rmsnorm     = mkPso(@"uloop_rmsnorm_f32");
        impl_->pso_rmsnorm_add = mkPso(@"uloop_rmsnorm_add_f32");
        impl_->pso_add         = mkPso(@"uloop_add_inplace_f32");
        impl_->pso_silu_mul    = mkPso(@"uloop_silu_mul_f32");
        impl_->pso_rope_kv     = mkPso(@"uloop_rope_kv_write");
        impl_->pso_attn        = mkPso(@"uloop_gqa_attn_d128");

        NSData* mdata = [NSData dataWithContentsOfFile:@((bundle_dir + "/manifest.json").c_str())];
        if (!mdata) { fprintf(stderr, "Missing manifest.json\n"); return false; }
        NSDictionary* m = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
        if (!m || err) { fprintf(stderr, "Bad manifest.json\n"); return false; }

        impl_->model_type       = [m[@"model_type"] UTF8String];
        impl_->num_layers       = [m[@"num_layers"] unsignedIntValue];
        impl_->num_loops        = [m[@"num_loops"] unsignedIntValue];
        impl_->hidden_size      = [m[@"hidden_size"] unsignedIntValue];
        impl_->inter_size       = [m[@"intermediate_size"] unsignedIntValue];
        impl_->num_heads        = [m[@"num_heads"] unsignedIntValue];
        impl_->num_kv_heads     = [m[@"num_kv_heads"] unsignedIntValue];
        impl_->head_dim         = [m[@"head_dim"] unsignedIntValue];
        impl_->vocab_size       = [m[@"vocab_size"] unsignedIntValue];
        impl_->rms_eps          = [m[@"rms_norm_eps"] floatValue];
        impl_->log_rope_theta   = std::log([m[@"rope_theta"] floatValue]);
        impl_->sandwich_norm    = [m[@"sandwich_norm"] boolValue];
        impl_->loop_final_norm  = [m[@"loop_final_norm"] boolValue];
        impl_->has_exit_gate    = [m[@"has_exit_gate"] boolValue];
        impl_->default_exit_threshold = [m[@"early_exit_threshold"] floatValue];
        impl_->bos_id           = [m[@"bos_token_id"] intValue];
        impl_->eos_ids.clear();
        for (NSNumber* n in m[@"eos_token_ids"]) impl_->eos_ids.push_back([n intValue]);

        impl_->layers.clear();
        for (NSDictionary* ld in m[@"layers"]) {
            UloopLayerRef lr;
            lr.input_ln      = parse_f32(ld[@"input_layernorm"]);
            lr.post_attn_ln  = parse_f32(ld[@"post_attention_layernorm"]);
            if (impl_->sandwich_norm) {
                lr.input_ln_2     = parse_f32(ld[@"input_layernorm_2"]);
                lr.post_attn_ln_2 = parse_f32(ld[@"post_attention_layernorm_2"]);
            }
            lr.q_proj    = parse_q4(ld[@"q_proj"]);
            lr.k_proj    = parse_q4(ld[@"k_proj"]);
            lr.v_proj    = parse_q4(ld[@"v_proj"]);
            lr.o_proj    = parse_q4(ld[@"o_proj"]);
            lr.gate_proj = parse_q4(ld[@"gate_proj"]);
            lr.up_proj   = parse_q4(ld[@"up_proj"]);
            lr.down_proj = parse_q4(ld[@"down_proj"]);
            impl_->layers.push_back(lr);
        }

        NSDictionary* gl = m[@"globals"];
        impl_->final_norm = parse_f32(gl[@"final_norm"]);
        if (impl_->has_exit_gate) {
            impl_->exit_gate_w = parse_f32(gl[@"exit_gate_weight"]);
            impl_->exit_gate_b = parse_f32(gl[@"exit_gate_bias"]);
        }
        impl_->lm_head = parse_q4(gl[@"lm_head"]);

        // Open embed.bin with F_GLOBAL_NOCACHE for zero-RAM pread()
        std::string epath = bundle_dir + "/" + [m[@"embed_file"] UTF8String];
        impl_->embed_fd = open(epath.c_str(), O_RDONLY);
        if (impl_->embed_fd < 0) { perror("open embed.bin"); return false; }
        fcntl(impl_->embed_fd, F_GLOBAL_NOCACHE, 1);

        // Load weights.bin directly into single MTLBuffer (zero double-copy, zero OS page cache)
        std::string wpath = bundle_dir + "/" + [m[@"weights_file"] UTF8String];
        impl_->wBuf = load_file_nocache(impl_->dev, wpath);
        if (!impl_->wBuf) { fprintf(stderr, "Failed loading %s\n", wpath.c_str()); return false; }

        if (!impl_->tokenizer.load(bundle_dir + "/tokenizer.json")) {
            fprintf(stderr, "Failed loading tokenizer.json\n");
            return false;
        }

        // Allocate KV cache [num_loops * num_layers, max_seq, Hkv, Dh] FP16 + activation scratch (T <= 8)
        impl_->max_seq = (uint32_t)std::max(128, max_seq_req);
        size_t kv_slots = (size_t)impl_->num_loops * impl_->num_layers;
        size_t kv_bytes = kv_slots * impl_->max_seq * impl_->num_kv_heads * impl_->head_dim * 2;
        impl_->kCache = [impl_->dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        impl_->vCache = [impl_->dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];

        const uint32_t maxT = 8;
        impl_->hBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModeShared];
        impl_->xNorm     = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModePrivate];
        impl_->qBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->kBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_kv_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->vBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_kv_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->attnOut   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->projOut   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModePrivate];
        impl_->gateBuf   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->inter_size * 4 options:MTLResourceStorageModePrivate];
        impl_->upBuf     = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->inter_size * 4 options:MTLResourceStorageModePrivate];
        impl_->logitsBuf = [impl_->dev newBufferWithLength:(size_t)impl_->vocab_size * 4 options:MTLResourceStorageModeShared];

        return true;
    }
}

bool UloopEngine::generate(const UloopGenParams& params,
                           std::function<void(const std::string&, int, int)> on_token,
                           UloopGenStats* stats_out) {
    @autoreleasepool {
        uint64_t sw0 = get_swapouts();
        double peak_fp = get_footprint_gib();
        UloopGenStats st;

        uint32_t run_loops = (params.override_loops > 0) ? (uint32_t)params.override_loops : impl_->num_loops;
        run_loops = std::min(run_loops, impl_->num_loops);
        float exit_thr = (params.early_exit_threshold >= 0.0f) ? params.early_exit_threshold : impl_->default_exit_threshold;

        std::string text = impl_->format_chat(params);
        std::vector<int32_t> ids = impl_->tokenizer.encode(text);
        if (ids.empty()) { fprintf(stderr, "Empty prompt tokens\n"); return false; }
        st.prompt_tokens = (int)ids.size();

        if (params.verbose) {
            printf("Undertow-Loop | %s | L=%u x R=%u (eff=%u) | prompt=%d tok | max_seq=%u | fp=%.3f GiB\n",
                   impl_->model_type.c_str(), impl_->num_layers, run_loops,
                   impl_->num_layers * run_loops, st.prompt_tokens, impl_->max_seq, get_footprint_gib());
            fflush(stdout);
        }

        // Phase 1: Batched prefill in chunks of up to 8 tokens!
        double tPre0 = now_sec();
        uint32_t pos = 0;
        const uint32_t n_prompt = (uint32_t)ids.size();
        while (pos < n_prompt) {
            @autoreleasepool {
                uint32_t chunk = std::min<uint32_t>(8u, n_prompt - pos);
                impl_->read_embeddings_ssd(ids.data() + pos, chunk, (float*)impl_->hBuf.contents);
                id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                for (uint32_t r = 0; r < run_loops; ++r) {
                    impl_->encode_one_loop_pass(cb, r, pos, chunk);
                }
                // On final prefill chunk, compute logits for the last token!
                if (pos + chunk == n_prompt) {
                    if (!impl_->loop_final_norm) {
                        impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, chunk);
                    }
                    // Extract last token into xNorm[0] via blit if chunk > 1
                    id<MTLBuffer> lastH = impl_->hBuf;
                    if (chunk > 1) {
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl copyFromBuffer:impl_->hBuf sourceOffset:(size_t)(chunk - 1) * impl_->hidden_size * 4
                                  toBuffer:impl_->xNorm destinationOffset:0 size:(size_t)impl_->hidden_size * 4];
                        [bl endEncoding];
                        lastH = impl_->xNorm;
                    }
                    impl_->encode_q4_linear(cb, lastH, impl_->lm_head, impl_->logitsBuf, 1);
                }
                [cb commit]; [cb waitUntilCompleted];
                pos += chunk;
            }
        }
        st.prefill_sec = now_sec() - tPre0;
        st.prefill_tok_s = (st.prefill_sec > 0) ? (double)n_prompt / st.prefill_sec : 0.0;
        peak_fp = std::max(peak_fp, get_footprint_gib());

        // Phase 2: Autoregressive looped decode (with optional Ouro native early-exit gate!)
        std::mt19937_64 rng(params.seed);
        int32_t next_tok = impl_->sample_logits((const float*)impl_->logitsBuf.contents,
                                                params.temperature, params.top_p, params.top_k, rng);

        auto is_eos = [&](int32_t t) {
            for (int32_t e : impl_->eos_ids) if (t == e) return true;
            return false;
        };

        double tDec0 = now_sec();
        uint64_t total_loops_executed = 0;

        for (int step = 0; step < params.max_tokens; ++step) {
            if (is_eos(next_tok) || pos >= impl_->max_seq) break;
            @autoreleasepool {
                std::string piece = impl_->tokenizer.decode_token(next_tok);
                st.generated_tokens++;
                if (on_token) on_token(piece, next_tok, (int)run_loops);

                if (step + 1 >= params.max_tokens) break;

                impl_->read_embeddings_ssd(&next_tok, 1, (float*)impl_->hBuf.contents);

                uint32_t loops_used = run_loops;
                if (impl_->has_exit_gate && exit_thr < 0.999f) {
                    // Token-adaptive early exit (Ouro hazard CDF)
                    float rem_prob = 1.0f;
                    float cdf = 0.0f;
                    for (uint32_t r = 0; r < run_loops; ++r) {
                        id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                        impl_->encode_one_loop_pass(cb, r, pos, 1);
                        [cb commit]; [cb waitUntilCompleted];

                        float lam = impl_->eval_exit_gate_cpu((const float*)impl_->hBuf.contents);
                        float p_exit = (r + 1 < run_loops) ? (lam * rem_prob) : rem_prob;
                        rem_prob *= (1.0f - lam);
                        cdf += p_exit;
                        if (cdf >= exit_thr || r + 1 == run_loops) {
                            loops_used = r + 1;
                            break;
                        }
                    }
                    id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                    if (!impl_->loop_final_norm) impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, 1);
                    impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, 1);
                    [cb commit]; [cb waitUntilCompleted];
                } else {
                    // Single command buffer for all loops + LM head (zero CPU-GPU sync bubbles!)
                    id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                    for (uint32_t r = 0; r < run_loops; ++r) {
                        impl_->encode_one_loop_pass(cb, r, pos, 1);
                    }
                    if (!impl_->loop_final_norm) impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, 1);
                    impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, 1);
                    [cb commit]; [cb waitUntilCompleted];
                }

                total_loops_executed += loops_used;
                pos++;
                next_tok = impl_->sample_logits((const float*)impl_->logitsBuf.contents,
                                                params.temperature, params.top_p, params.top_k, rng);
                if ((step & 15) == 0) peak_fp = std::max(peak_fp, get_footprint_gib());
            }
        }

        st.decode_sec = now_sec() - tDec0;
        st.decode_tok_s = (st.decode_sec > 0 && st.generated_tokens > 1)
            ? (double)(st.generated_tokens - 1) / st.decode_sec : 0.0;
        st.avg_loops_per_tok = (st.generated_tokens > 1)
            ? (double)total_loops_executed / (double)(st.generated_tokens - 1) : (double)run_loops;
        st.peak_footprint_gib = std::max(peak_fp, get_footprint_gib());
        st.swapouts_delta = get_swapouts() - sw0;
        st.thermal_end = thermal_str();

        if (params.verbose) {
            printf("\n---\nDONE | prefill=%d tok (%.1f tok/s) | decode=%d tok (%.2f tok/s) | avg_loops=%.2f | peak_fp=%.3f GiB | swapouts=%llu | thermal=%s\n",
                   st.prompt_tokens, st.prefill_tok_s, st.generated_tokens, st.decode_tok_s,
                   st.avg_loops_per_tok, st.peak_footprint_gib,
                   (unsigned long long)st.swapouts_delta, st.thermal_end.c_str());
        }
        if (stats_out) *stats_out = st;
        return true;
    }
}
