#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach.h>
#import <fcntl.h>
#import <unistd.h>
#import <sys/stat.h>

#include "uloop_engine.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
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

// Resident bytes of a buffer's pages (mincore). The KV cache is anonymous memory written by the GPU, and those
// pages do not show in the task's phys_footprint: Ouro at 3.9K tokens reported 1.14 GiB with 2.9 GiB of fp16 KV.
static double resident_gib(id<MTLBuffer> b) {
    if (!b) return 0.0;
    const size_t pg = (size_t)getpagesize(), n = (b.length + pg - 1) / pg;
    std::vector<char> v(n);
    if (mincore(b.contents, b.length, v.data()) != 0) return -1.0;
    size_t r = 0;
    for (char c : v) r += (c & 1) ? 1u : 0u;
    return (double)(r * pg) / (1024.0 * 1024.0 * 1024.0);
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
    // Token ids whose KV is valid in every loop slot, from the previous generate() (D18: conversation reuse).
    std::vector<int32_t> kv_ids;
    uint32_t kv_loops = 0;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;

    id<MTLComputePipelineState> pso_q4_t1 = nil;
    id<MTLComputePipelineState> pso_q4_t4 = nil;
    id<MTLComputePipelineState> pso_q4_t8 = nil;
    // One compute encoder per command buffer: every encoder boundary is a full GPU drain plus CPU encode cost,
    // and the per-kernel encoders made ~13 per layer (Ouro: ~1250 per token). A serial encoder keeps the same
    // ordering (hazard-tracked buffers), so results are unchanged (D17).
    id resSet = nil;            // id<MTLResidencySet> (macOS 15+)
    bool wired = false;
    // Attention simdgroups per head (8 << pick), tuned at load for short and long contexts (tune_attn, D17):
    // an M3 Ultra wants 32 everywhere, the M5 wants 8 on short contexts and 32 on long ones.
    static constexpr uint32_t kAttnLongCtx = 1024;
    id<MTLComputePipelineState> pso_attn_rope_n[3] = {nil, nil, nil};   // small-T attention with RoPE + KV write (D18)
    static constexpr uint32_t kAttnRopeMaxT = 16;
    uint8_t attn_pick[2] = {0, 0};
    std::string kv_mode = "q8h";
    uint32_t kv_row_bytes = 136;   // bytes per (position, kv head) row incl. its scales: fp16 256, q8 136, q4 72 (D21)
    // Early exit leaves the KV slots of the skipped loops unwritten at this position, and later tokens attend to
    // them. Fill them with the K/V of the last loop that ran, layer by layer (P1 A/B, D21).
    void encode_exit_kv_fill(id<MTLCommandBuffer> cb, uint32_t loops_used, uint32_t run_loops, uint32_t pos) {
        if (loops_used == 0 || loops_used >= run_loops) return;
        const size_t sb = kv_row_bytes == 256 ? 0 : 8, db = kv_row_bytes - sb;
        const size_t rows = (size_t)max_seq * num_kv_heads, slot_bytes = rows * kv_row_bytes;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (uint32_t l = 0; l < num_layers; ++l) {
            const size_t src = (size_t)((loops_used - 1) * num_layers + l) * slot_bytes;
            for (uint32_t r = loops_used; r < run_loops; ++r) {
                const size_t dst = (size_t)(r * num_layers + l) * slot_bytes;
                for (id<MTLBuffer> b in @[kCache, vCache]) {
                    const size_t d_off = (size_t)pos * num_kv_heads * db, s_off = rows * db + (size_t)pos * num_kv_heads * sb;
                    [bl copyFromBuffer:b sourceOffset:src + d_off toBuffer:b destinationOffset:dst + d_off size:num_kv_heads * db];
                    if (sb) [bl copyFromBuffer:b sourceOffset:src + s_off toBuffer:b destinationOffset:dst + s_off size:num_kv_heads * sb];
                }
            }
        }
        [bl endEncoding];
    }
    void encode_attn_rope(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t T,
                          uint32_t pos0, uint32_t kv_slot) {
        [enc setComputePipelineState:pso];
        [enc setBuffer:qBuf offset:0 atIndex:0];
        [enc setBuffer:kBuf offset:0 atIndex:1];
        [enc setBuffer:vBuf offset:0 atIndex:2];
        [enc setBuffer:kCache offset:0 atIndex:3];
        [enc setBuffer:vCache offset:0 atIndex:4];
        [enc setBuffer:attnOut offset:0 atIndex:5];
        [enc setBytes:&T length:4 atIndex:6];
        [enc setBytes:&pos0 length:4 atIndex:7];
        [enc setBytes:&num_heads length:4 atIndex:8];
        [enc setBytes:&num_kv_heads length:4 atIndex:9];
        [enc setBytes:&kv_slot length:4 atIndex:10];
        [enc setBytes:&max_seq length:4 atIndex:11];
        [enc setBytes:&log_rope_theta length:4 atIndex:12];
    }
    // The pick changes the order attention sums in, so a pick that flips between runs (16 vs 32 simdgroups timed
    // within noise on the Ultra) changed generated text between identical runs, more often with a quantized KV.
    // The first measurement per machine, model and KV mode is kept in ~/.cache/undertow (ULOOP_NO_PERSIST skips it).
    void tune_attn() {
        std::string path;
        if (const char* home = getenv("HOME"); home && !getenv("ULOOP_NO_PERSIST")) {
            const std::string dir = std::string(home) + "/.cache/undertow";
            mkdir((std::string(home) + "/.cache").c_str(), 0755); mkdir(dir.c_str(), 0755);
            path = dir + "/attn-" + model_type + "-" + std::to_string(num_layers) + "-" + kv_mode + "-" +
                   std::to_string(max_seq) + ".txt";
            if (FILE* f = fopen(path.c_str(), "r")) {
                unsigned a = 9, b = 9;
                const bool ok = fscanf(f, "%u %u", &a, &b) == 2 && a < 3 && b < 3;
                fclose(f);
                if (ok) { attn_pick[0] = (uint8_t)a; attn_pick[1] = (uint8_t)b; return; }
            }
        }
        tune_attn_measure();
        if (!path.empty())
            if (FILE* f = fopen(path.c_str(), "w")) { fprintf(f, "%u %u\n", attn_pick[0], attn_pick[1]); fclose(f); }
    }
    void tune_attn_measure() {

        const uint32_t ctxs[2] = {256u, 2048u};
        {   // Fill slot 0 so the timing reads real data (an earlier lazy KV mapped one shared zero page, which the GPU
            // read from cache and made long contexts look free).
            const size_t bytes = (size_t)max_seq * num_kv_heads * kv_row_bytes;   // all of slot 0 (data + scales)
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl fillBuffer:kCache range:NSMakeRange(0, bytes) value:0x3C];
            [bl fillBuffer:vCache range:NSMakeRange(0, bytes) value:0x3C];
            [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        for (int b = 0; b < 2; ++b) {
            const uint32_t T = 1, pos0 = std::min(ctxs[b], max_seq) - 1, slot = 0;
            double best = 1e30;
            for (uint8_t k = 0; k < 3; ++k) {
                double t_min = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int i = 0; i < 8; ++i) {
                        encode_attn_rope(enc, pso_attn_rope_n[k], T, pos0, slot);
                        [enc dispatchThreadgroups:MTLSizeMake(T, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(32u * (8u << k), 1, 1)];
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (rep > 0) t_min = std::min(t_min, (cb.GPUEndTime - cb.GPUStartTime) / 8.0);
                }
                if (t_min < best) { best = t_min; attn_pick[b] = k; }
            }
            if (getenv("ULOOP_PROF")) fprintf(stderr, "TUNE attn ctx=%u -> %u simdgroups\n", ctxs[b], 8u << attn_pick[b]);
        }
    }
    id<MTLCommandBuffer> encCb = nil;
    id<MTLComputeCommandEncoder> encCur = nil;
    // Concurrent encoder with explicit barriers: a barrier precedes every dispatch except the ones marked
    // independent of the previous dispatch (k/v after q, up after gate), which then overlap on the GPU (D17).
    bool enc_concurrent = getenv("ULOOP_SERIAL_ENC") == nullptr;
    bool skip_barrier = false;
    id<MTLComputeCommandEncoder> E(id<MTLCommandBuffer> cb) {
        if (encCur == nil || encCb != cb) {
            if (encCur != nil) [encCur endEncoding];
            encCb = cb;
            encCur = enc_concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                    : [cb computeCommandEncoder];
            skip_barrier = true;   // first dispatch of a command buffer: earlier buffers are already ordered
        }
        return encCur;
    }
    void B(id<MTLComputeCommandEncoder> enc) {
        if (enc_concurrent && !skip_barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        skip_barrier = false;
    }
    double gpu_ms = 0; uint64_t n_cb = 0;   // GPU busy time and command buffers since the last reset
    void run(id<MTLCommandBuffer> cb) {
        end_enc(); [cb commit]; [cb waitUntilCompleted];
        gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3; ++n_cb;
    }
    void end_enc() { if (encCur != nil) { [encCur endEncoding]; encCur = nil; encCb = nil; } }
    id<MTLComputePipelineState> pso_q4_mma = nil;
    id<MTLComputePipelineState> pso_q4_sk = nil;
    id<MTLComputePipelineState> pso_gateup_t1 = nil, pso_qkv_t1 = nil;
    id<MTLComputePipelineState> pso_gather = nil, pso_copy = nil;
    id<MTLBuffer> embBuf = nil;   // embed.bin mapped read-only (file-backed), for GPU-side draft chains
    id<MTLBuffer> tokBuf = nil;   // int32 [16]: drafted token ids written by argmax, read by gather
    void encode_gather(id<MTLCommandBuffer> cb, uint32_t tok_idx, uint32_t T, id<MTLBuffer> out) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_gather];
        [enc setBuffer:embBuf offset:0 atIndex:0];
        [enc setBuffer:tokBuf offset:(size_t)tok_idx * 4 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&hidden_size length:4 atIndex:3];
        [enc setBytes:&vocab_size length:4 atIndex:4];
        B(enc);
        [enc dispatchThreads:MTLSizeMake(hidden_size, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void encode_copy(id<MTLCommandBuffer> cb, id<MTLBuffer> src, size_t src_f, id<MTLBuffer> dst, size_t dst_f, uint32_t n) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_copy];
        [enc setBuffer:src offset:src_f * 4 atIndex:0];
        [enc setBuffer:dst offset:dst_f * 4 atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];
        B(enc);
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void encode_argmax_to(id<MTLCommandBuffer> cb, uint32_t T, id<MTLBuffer> out, size_t out_off) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_argmax];
        [enc setBuffer:logitsBuf offset:0 atIndex:0];
        [enc setBuffer:out offset:out_off atIndex:1];
        [enc setBytes:&vocab_size length:4 atIndex:2];
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    bool fuse_t1 = getenv("ULOOP_NO_FUSE") == nullptr;
    // Prompt tokens per prefill pass (D19). Wider chunks read the weights once per 32 tokens (uloop_q4_g32_gemm_pf).
    uint32_t prefill_chunk = getenv("ULOOP_PREFILL_CHUNK") ? std::clamp(atoi(getenv("ULOOP_PREFILL_CHUNK")), 8, 256) : 128;
    id<MTLComputePipelineState> pso_q4_pf = nil;
    id<MTLComputePipelineState> pso_attn_pf = nil;
    // Batched GEMM kernel per (in_dim, out_dim): [width 2, width 3..4, width 5..8] -> 0 bit-exact rows4, 1 split-K MMA, 2 MMA
    std::unordered_map<uint64_t, std::array<uint8_t, 3>> bpick;
    uint8_t batched_pick(const Q4Ref& w, uint32_t T) const {
        auto it = bpick.find(((uint64_t)w.in_dim << 32) | w.out_dim);
        return it == bpick.end() ? 0 : it->second[T <= 2u ? 0 : (T <= 4u ? 1 : 2)];
    }
    // Time every candidate on every distinct shape at T=2, 4 and 8 with GPU timestamps (~0.1-0.5 s at load).
    void tune_batched(const std::vector<Q4Ref>& shapes) {
        if (!pso_q4_sk || !pso_q4_mma) return;
        uint32_t max_in = 0, max_out = 0;
        for (auto& w : shapes) { max_in = std::max(max_in, w.in_dim); max_out = std::max(max_out, w.out_dim); }
        id<MTLBuffer> tx = [dev newBufferWithLength:(size_t)8 * max_in * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ty = [dev newBufferWithLength:(size_t)8 * max_out * 4 options:MTLResourceStorageModePrivate];
        for (auto& w : shapes) {
            const uint64_t key = ((uint64_t)w.in_dim << 32) | w.out_dim;
            if (bpick.count(key)) continue;
            std::array<uint8_t, 3> pick{0, 0, 0};
            for (int cls = 0; cls < 3; ++cls) {
                const uint32_t T = cls == 0 ? 2u : (cls == 1 ? 4u : 8u);
                double best = 1e30;
                for (uint8_t k = 0; k < 3; ++k) {
                    id<MTLComputePipelineState> pso = (k == 1) ? pso_q4_sk : (k == 2) ? pso_q4_mma : (T <= 4u ? pso_q4_t4 : pso_q4_t8);
                    const uint32_t tgs = (k == 1) ? (w.out_dim + 31u) / 32u : (k == 2) ? (w.out_dim + 127u) / 128u : (w.out_dim + 15u) / 16u;
                    double t_min = 1e30;
                    for (int rep = 0; rep < 3; ++rep) {
                        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (int i = 0; i < 4; ++i) {
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:tx offset:0 atIndex:0];
                            [enc setBuffer:wBuf offset:w.q_off atIndex:1];
                            [enc setBuffer:wBuf offset:w.s_off atIndex:2];
                            [enc setBuffer:wBuf offset:w.b_off atIndex:3];
                            [enc setBuffer:ty offset:0 atIndex:4];
                            [enc setBytes:&w.out_dim length:4 atIndex:5];
                            [enc setBytes:&w.in_dim length:4 atIndex:6];
                            [enc setBytes:&T length:4 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(k == 1 ? 256 : 128, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        if (rep > 0) t_min = std::min(t_min, (cb.GPUEndTime - cb.GPUStartTime) / 4.0);   // rep 0 warms up
                    }
                    if (t_min < best) { best = t_min; pick[cls] = k; }
                }
            }
            bpick[key] = pick;
            if (getenv("ULOOP_PROF")) fprintf(stderr, "TUNE %ux%u -> T2:%u T4:%u T8:%u\n", w.in_dim, w.out_dim, pick[0], pick[1], pick[2]);
        }
    }
    bool exact_batch = false;   // true: batched GEMM bit-identical to T=1 (slower); false: simdgroup-matrix GEMM
    id<MTLComputePipelineState> pso_argmax = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_add_norm = nil;
    id<MTLComputePipelineState> pso_silu_mul = nil;
    id<MTLComputePipelineState> pso_rope_kv = nil;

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
    id<MTLBuffer> hDraftBuf = nil;  // [8, D] shared (stores h_after_r0 for Self-Speculative Loop)
    id<MTLBuffer> xNorm = nil;      // [8, D] private
    id<MTLBuffer> qBuf = nil;       // [8, Hq * Dh] private
    id<MTLBuffer> kBuf = nil;       // [8, Hkv * Dh] private
    id<MTLBuffer> vBuf = nil;       // [8, Hkv * Dh] private
    id<MTLBuffer> attnOut = nil;    // [8, Hq * Dh] private
    id<MTLBuffer> projOut = nil;    // [8, D] private
    id<MTLBuffer> gateBuf = nil;    // [8, Inter] private
    id<MTLBuffer> upBuf = nil;      // [8, Inter] private
    id<MTLBuffer> logitsBuf = nil;  // [8, V] shared
    id<MTLBuffer> argmaxBuf = nil;  // [8] int32 shared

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
        id<MTLComputeCommandEncoder> enc = E(cb);
        if (T > 8u) {   // wide prefill chunk
            [enc setComputePipelineState:pso_q4_pf];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:wBuf offset:w.q_off atIndex:1];
            [enc setBuffer:wBuf offset:w.s_off atIndex:2];
            [enc setBuffer:wBuf offset:w.b_off atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&w.out_dim length:4 atIndex:5];
            [enc setBytes:&w.in_dim length:4 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            B(enc);
            [enc dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, (w.out_dim + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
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
            B(enc);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // Batched kernel per matrix shape and width class, picked by measurement at load (tune_batched, D17):
            // the fastest kernel differs between machines (split-K wins on an M3 Ultra almost everywhere, the
            // 32-row MMA kernel on the M5's 166K-row vocabulary head). Exact mode always uses the bit-exact kernel.
            const uint8_t k = exact_batch ? 0 : batched_pick(w, T);
            id<MTLComputePipelineState> pso = (k == 1) ? pso_q4_sk : (k == 2) ? pso_q4_mma : ((T <= 4u) ? pso_q4_t4 : pso_q4_t8);
            [enc setComputePipelineState:pso];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBuffer:wBuf offset:w.q_off atIndex:1];
            [enc setBuffer:wBuf offset:w.s_off atIndex:2];
            [enc setBuffer:wBuf offset:w.b_off atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setBytes:&w.out_dim length:4 atIndex:5];
            [enc setBytes:&w.in_dim length:4 atIndex:6];
            [enc setBytes:&T length:4 atIndex:7];
            const uint32_t tgs = (k == 1) ? (w.out_dim + 31u) / 32u : (k == 2) ? (w.out_dim + 127u) / 128u
                                                                         : (w.out_dim + 15u) / 16u;
            B(enc);
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(k == 1 ? 256 : 128, 1, 1)];
        }
    }

    void set_q4(id<MTLComputeCommandEncoder> enc, const Q4Ref& w, uint32_t i0) {
        [enc setBuffer:wBuf offset:w.q_off atIndex:i0];
        [enc setBuffer:wBuf offset:w.s_off atIndex:i0 + 1];
        [enc setBuffer:wBuf offset:w.b_off atIndex:i0 + 2];
    }
    void encode_gateup_silu_t1(id<MTLCommandBuffer> cb, const UloopLayerRef& lay) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_gateup_t1];
        [enc setBuffer:xNorm offset:0 atIndex:0];
        set_q4(enc, lay.gate_proj, 1);
        set_q4(enc, lay.up_proj, 4);
        [enc setBuffer:gateBuf offset:0 atIndex:7];
        [enc setBytes:&lay.gate_proj.out_dim length:4 atIndex:8];
        [enc setBytes:&lay.gate_proj.in_dim length:4 atIndex:9];
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake((lay.gate_proj.out_dim + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void encode_qkv_t1(id<MTLCommandBuffer> cb, const UloopLayerRef& lay) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_qkv_t1];
        [enc setBuffer:xNorm offset:0 atIndex:0];
        set_q4(enc, lay.q_proj, 1);
        set_q4(enc, lay.k_proj, 4);
        set_q4(enc, lay.v_proj, 7);
        [enc setBuffer:qBuf offset:0 atIndex:10];
        [enc setBuffer:kBuf offset:0 atIndex:11];
        [enc setBuffer:vBuf offset:0 atIndex:12];
        [enc setBytes:&lay.q_proj.out_dim length:4 atIndex:13];
        [enc setBytes:&lay.k_proj.out_dim length:4 atIndex:14];
        [enc setBytes:&lay.q_proj.in_dim length:4 atIndex:15];
        const uint32_t total = lay.q_proj.out_dim + 2u * lay.k_proj.out_dim;
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake((total + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_argmax(id<MTLCommandBuffer> cb, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_argmax];
        [enc setBuffer:logitsBuf offset:0 atIndex:0];
        [enc setBuffer:argmaxBuf offset:0 atIndex:1];
        [enc setBytes:&vocab_size length:4 atIndex:2];
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_rmsnorm(id<MTLCommandBuffer> cb, id<MTLBuffer> x, const F32Ref& w, id<MTLBuffer> out, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        [enc setComputePipelineState:pso_rmsnorm];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:wBuf offset:w.off atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&hidden_size length:4 atIndex:3];
        [enc setBytes:&rms_eps length:4 atIndex:4];
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // h += (w_post ? rmsnorm(projOut, w_post) : projOut); then optionally h = rmsnorm(h, w_final) and
    // xNorm = rmsnorm(h, w_next), all in one stage (D18).
    void encode_add_norm(id<MTLCommandBuffer> cb, const F32Ref* w_post, const F32Ref* w_final, const F32Ref* w_next, uint32_t T) {
        id<MTLComputeCommandEncoder> enc = E(cb);
        const uint32_t flags = (w_post ? 1u : 0u) | (w_final ? 2u : 0u) | (w_next ? 4u : 0u);
        [enc setComputePipelineState:pso_add_norm];
        [enc setBuffer:hBuf offset:0 atIndex:0];
        [enc setBuffer:projOut offset:0 atIndex:1];
        [enc setBuffer:wBuf offset:(w_post ? w_post->off : 0) atIndex:2];
        [enc setBuffer:wBuf offset:(w_final ? w_final->off : 0) atIndex:3];
        [enc setBuffer:wBuf offset:(w_next ? w_next->off : 0) atIndex:4];
        [enc setBuffer:xNorm offset:0 atIndex:5];
        [enc setBytes:&hidden_size length:4 atIndex:6];
        [enc setBytes:&rms_eps length:4 atIndex:7];
        [enc setBytes:&flags length:4 atIndex:8];
        B(enc);
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode one full loop pass (all num_layers layers + loop final norm if enabled)
    void encode_one_loop_pass(id<MTLCommandBuffer> cb, uint32_t loop_idx, uint32_t pos0, uint32_t T) {
        for (uint32_t l = 0; l < num_layers; ++l) {
            const auto& lay = layers[l];
            uint32_t kv_slot = loop_idx * num_layers + l;

            // 1. Attention block (xNorm of layers > 0 comes from the previous layer's add_norm)
            if (l == 0) encode_rmsnorm(cb, hBuf, lay.input_ln, xNorm, T);
            if (T == 1u && pso_qkv_t1 && fuse_t1 && lay.k_proj.out_dim == lay.v_proj.out_dim) {
                encode_qkv_t1(cb, lay);
            } else {
                encode_q4_linear(cb, xNorm, lay.q_proj, qBuf, T);
                skip_barrier = true; encode_q4_linear(cb, xNorm, lay.k_proj, kBuf, T);
                skip_barrier = true; encode_q4_linear(cb, xNorm, lay.v_proj, vBuf, T);
            }
            const uint32_t ab = (pos0 + T > kAttnLongCtx) ? 1u : 0u;
            if (T <= kAttnRopeMaxT) {
                // RoPE, KV write and attention in one stage (D18)
                id<MTLComputeCommandEncoder> enc = E(cb);
                encode_attn_rope(enc, pso_attn_rope_n[attn_pick[ab]], T, pos0, kv_slot);
                B(enc);
                [enc dispatchThreadgroups:MTLSizeMake(T, num_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(32u * (8u << attn_pick[ab]), 1, 1)];
            } else {
                // Wide prefill chunk: RoPE + KV rows for the chunk, then 8 queries per threadgroup share each
                // K/V read (D20)
                id<MTLComputeCommandEncoder> enc = E(cb);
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
                [enc setBytes:&kv_slot length:4 atIndex:9];
                [enc setBytes:&max_seq length:4 atIndex:10];
                [enc setBytes:&log_rope_theta length:4 atIndex:11];
                B(enc);
                [enc dispatchThreadgroups:MTLSizeMake(T, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                enc = E(cb);
                [enc setComputePipelineState:pso_attn_pf];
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
                B(enc);
                [enc dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, num_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_q4_linear(cb, attnOut, lay.o_proj, projOut, T);
            encode_add_norm(cb, sandwich_norm ? &lay.input_ln_2 : nullptr, nullptr, &lay.post_attn_ln, T);

            // 2. SwiGLU MLP block
            if (T == 1u && pso_gateup_t1 && fuse_t1) {
                encode_gateup_silu_t1(cb, lay);
            } else {
                encode_q4_linear(cb, xNorm, lay.gate_proj, gateBuf, T);
                skip_barrier = true; encode_q4_linear(cb, xNorm, lay.up_proj, upBuf, T);
                {
                    uint32_t N = T * inter_size;
                    uint32_t N4 = (N + 3u) >> 2;
                    id<MTLComputeCommandEncoder> enc = E(cb);
                    [enc setComputePipelineState:pso_silu_mul];
                    [enc setBuffer:gateBuf offset:0 atIndex:0];
                    [enc setBuffer:upBuf offset:0 atIndex:1];
                    [enc setBytes:&N length:4 atIndex:2];
                    B(enc);
                    [enc dispatchThreads:MTLSizeMake(N4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            encode_q4_linear(cb, gateBuf, lay.down_proj, projOut, T);
            // Residual add, then model.norm at the end of every loop (Nanbeige and Ouro), else the next layer's
            // input norm.
            const bool last = (l + 1u == num_layers);
            encode_add_norm(cb, sandwich_norm ? &lay.post_attn_ln_2 : nullptr,
                            (last && loop_final_norm) ? &final_norm : nullptr,
                            last ? nullptr : &layers[l + 1u].input_ln, T);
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
        // Earlier assistant turns are rendered the way a no-thinking answer was generated, so the tokens of the
        // previous turn match the KV cache and only the new message is prefilled.
        const std::string empty_think = (model_type == "nanbeige") ? "<think>\n\n</think>\n\n" : "";
        for (const auto& t : p.history) {
            if (t.role == "assistant") s += "<|im_start|>assistant\n" + empty_think + t.content + "<|im_end|>\n";
            else                       s += "<|im_start|>user\n" + t.content + "<|im_end|>\n";
        }
        s += "<|im_start|>user\n" + p.prompt + "<|im_end|>\n<|im_start|>assistant\n";
        s += p.enable_thinking ? std::string("<think>\n") : empty_think;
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
                              int max_seq_req,
                              const std::string& kv_quant) {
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
        impl_->pso_q4_t4       = mkPso(@"uloop_q4_g32_gemm_r4_t4");
        impl_->pso_q4_t8       = mkPso(@"uloop_q4_g32_gemm_r4_t8");
        impl_->pso_q4_mma      = mkPso(@"uloop_q4_g32_gemm_mma");
        impl_->pso_q4_sk       = mkPso(@"uloop_q4_g32_gemm_mma_sk");
        impl_->pso_gateup_t1   = mkPso(@"uloop_q4_g32_gateup_silu_t1");
        impl_->pso_qkv_t1      = mkPso(@"uloop_q4_g32_qkv_t1");
        impl_->pso_gather      = mkPso(@"uloop_embed_gather_f16");
        impl_->pso_copy        = mkPso(@"uloop_copy_f32");
        impl_->pso_argmax      = mkPso(@"uloop_argmax_f32");
        impl_->pso_rmsnorm     = mkPso(@"uloop_rmsnorm_f32");
        impl_->pso_add_norm    = mkPso(@"uloop_add_norm_f32");
        impl_->pso_q4_pf       = mkPso(@"uloop_q4_g32_gemm_pf");
        impl_->pso_silu_mul    = mkPso(@"uloop_silu_mul_f32");
        {   // KV cache format (--kv-quant): one kernel set per mode, rows of kv_row_bytes (D21)
            static const struct { const char* name; uint32_t row_bytes; } kModes[] = {
                {"fp16", 256}, {"q8", 136}, {"q4", 72}, {"q8h", 136}, {"q4h", 72}};
            const auto* md = std::find_if(std::begin(kModes), std::end(kModes),
                                          [&](const auto& x) { return kv_quant == x.name; });
            if (md == std::end(kModes)) { fprintf(stderr, "Unknown --kv-quant %s (fp16|q8|q4|q8h|q4h)\n", kv_quant.c_str()); return false; }
            impl_->kv_mode = md->name;
            impl_->kv_row_bytes = md->row_bytes;
            NSString* mode = @(md->name);
            impl_->pso_rope_kv = mkPso([NSString stringWithFormat:@"uloop_rope_kv_write_%@", mode]);
            impl_->pso_attn_pf = mkPso([NSString stringWithFormat:@"uloop_attn_pf_%@", mode]);
            for (int k = 0; k < 3; ++k)
                impl_->pso_attn_rope_n[k] = mkPso([NSString stringWithFormat:@"uloop_attn_rope_%@_s%d", mode, 8 << k]);
            if (!impl_->pso_rope_kv || !impl_->pso_attn_pf || !impl_->pso_attn_rope_n[0] || !impl_->pso_attn_rope_n[1] ||
                !impl_->pso_attn_rope_n[2]) return false;
        }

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
        if (impl_->head_dim != 128) { fprintf(stderr, "head_dim %u unsupported (attention kernels are 128)\n", impl_->head_dim); return false; }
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

        // Allocate KV cache [num_loops * num_layers, max_seq, Hkv] rows of kv_row_bytes + activation scratch
        impl_->max_seq = (uint32_t)std::max(128, max_seq_req);
        size_t kv_slots = (size_t)impl_->num_loops * impl_->num_layers;
        size_t kv_bytes = kv_slots * impl_->max_seq * impl_->num_kv_heads * impl_->kv_row_bytes;
        // KV lives on anonymous VM wrapped zero-copy: a page costs RAM only once a position in it is written, so the
        // footprint follows the real context instead of max_seq. A Private buffer commits everything up front:
        // Ouro-1.4B (96 effective layers, MHA) held 3.85 GiB at max_seq 4096 for a 300-token chat, 0.8 GiB of it weights.
        auto lazy_buf = [&](size_t bytes) -> id<MTLBuffer> {
            const size_t pg = (size_t)getpagesize();
            bytes = (bytes + pg - 1) / pg * pg;
            void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
            if (mem == MAP_FAILED) return nil;
            return [impl_->dev newBufferWithBytesNoCopy:mem length:bytes options:MTLResourceStorageModeShared
                                            deallocator:^(void* ptr, NSUInteger len) { munmap(ptr, len); }];
        };
        impl_->kCache = lazy_buf(kv_bytes);
        impl_->vCache = lazy_buf(kv_bytes);
        if (!impl_->kCache || !impl_->vCache) { fprintf(stderr, "KV allocation failed\n"); return false; }

        // Activations hold a whole prefill chunk; logits and drafts stay at the 8-token verify width.
        const uint32_t maxT = impl_->prefill_chunk;
        impl_->hBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModeShared];
        impl_->hDraftBuf = [impl_->dev newBufferWithLength:(size_t)8 * impl_->hidden_size * 4 options:MTLResourceStorageModeShared];
        impl_->xNorm     = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModePrivate];
        impl_->qBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->kBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_kv_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->vBuf      = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_kv_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->attnOut   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->num_heads * impl_->head_dim * 4 options:MTLResourceStorageModePrivate];
        impl_->projOut   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->hidden_size * 4 options:MTLResourceStorageModePrivate];
        impl_->gateBuf   = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->inter_size * 4 options:MTLResourceStorageModePrivate];
        impl_->upBuf     = [impl_->dev newBufferWithLength:(size_t)maxT * impl_->inter_size * 4 options:MTLResourceStorageModePrivate];
        impl_->logitsBuf = [impl_->dev newBufferWithLength:(size_t)8 * impl_->vocab_size * 4 options:MTLResourceStorageModeShared];
        impl_->argmaxBuf = [impl_->dev newBufferWithLength:(size_t)8 * 4 options:MTLResourceStorageModeShared];
        impl_->tokBuf    = [impl_->dev newBufferWithLength:16 * 4 options:MTLResourceStorageModeShared];
        {
            struct stat est;
            if (fstat(impl_->embed_fd, &est) == 0 && est.st_size > 0 && !getenv("ULOOP_CPU_DRAFT")) {
                const size_t pg = (size_t)getpagesize();
                const size_t len = ((size_t)est.st_size + pg - 1) / pg * pg;
                void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, impl_->embed_fd, 0);
                if (m != MAP_FAILED)
                    impl_->embBuf = [impl_->dev newBufferWithBytesNoCopy:m length:len options:MTLResourceStorageModeShared
                                                            deallocator:^(void* ptr, NSUInteger l){ munmap(ptr, l); }];
            }
        }
        // Pin the hot set (weights, KV, scratch): the weights sit in pageable memory, and under pressure the OS
        // compressed or evicted them between steps, so the same plain step measured 16 ms or 45-58 ms of GPU
        // time (D17). A Metal residency set keeps them mapped for the GPU; mlock keeps the weight pages wired.
        if (!getenv("ULOOP_NOPIN")) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
                NSError* re = nil;
                id<MTLResidencySet> rs = [impl_->dev newResidencySetWithDescriptor:rd error:&re];
                if (rs) {
                    for (id<MTLBuffer> b in @[impl_->wBuf, impl_->kCache, impl_->vCache, impl_->hBuf, impl_->hDraftBuf])
                        if (b) [rs addAllocation:b];
                    [rs commit]; [rs requestResidency];
                    [impl_->cmdQ addResidencySet:rs];
                    impl_->resSet = rs;
                }
            }
            impl_->wired = (mlock(impl_->wBuf.contents, impl_->wBuf.length) == 0);
            if (getenv("ULOOP_PROF")) fprintf(stderr, "PIN residency=%d mlock=%d\n", impl_->resSet != nil, impl_->wired);
        }
        {
            std::vector<Q4Ref> shapes{impl_->lm_head};
            for (const auto& L : impl_->layers)
                for (const Q4Ref* w : {&L.q_proj, &L.k_proj, &L.v_proj, &L.o_proj, &L.gate_proj, &L.up_proj, &L.down_proj})
                    shapes.push_back(*w);
            const double t0 = now_sec();
            impl_->tune_batched(shapes);
            impl_->tune_attn();
            if (getenv("ULOOP_PROF")) fprintf(stderr, "TUNE done in %.0f ms\n", (now_sec() - t0) * 1e3);
        }

        return true;
    }
}

void UloopEngine::reset() { impl_->kv_ids.clear(); }
int UloopEngine::context_tokens() const { return (int)impl_->kv_ids.size(); }
int UloopEngine::max_seq() const { return (int)impl_->max_seq; }
std::string UloopEngine::model_type() const { return impl_->model_type; }
int UloopEngine::count_tokens(const UloopGenParams& params) const {
    return (int)impl_->tokenizer.encode(impl_->format_chat(params)).size();
}

bool UloopEngine::generate(const UloopGenParams& params,
                           std::function<bool(const std::string&, int, int)> on_token,
                           UloopGenStats* stats_out) {
    @autoreleasepool {
        uint64_t sw0 = get_swapouts();
        double peak_fp = get_footprint_gib();
        UloopGenStats st;

        uint32_t run_loops = (params.override_loops > 0) ? (uint32_t)params.override_loops : impl_->num_loops;
        run_loops = std::min(run_loops, impl_->num_loops);
        float exit_thr = (params.early_exit_threshold >= 0.0f) ? params.early_exit_threshold : impl_->default_exit_threshold;

        impl_->exact_batch = params.exact_batch;
        std::string text = impl_->format_chat(params);
        std::vector<int32_t> ids = impl_->tokenizer.encode(text);
        if (ids.empty()) { fprintf(stderr, "Empty prompt tokens\n"); return false; }
        // The KV cache holds max_seq positions per layer slot; a longer prompt used to write past the buffer
        // and silently produce nothing (5341-token prompt at max_seq 4096).
        if (ids.size() >= impl_->max_seq) {
            fprintf(stderr, "Prompt is %zu tokens, the context window is %u: load with a larger max_seq (--max-seq)\n",
                    ids.size(), impl_->max_seq);
            return false;
        }
        st.prompt_tokens = (int)ids.size();

        if (params.verbose) {
            printf("Undertow-Loop | %s | L=%u x R=%u (eff=%u) | prompt=%d tok | max_seq=%u | kv=%s | fp=%.3f GiB\n",
                   impl_->model_type.c_str(), impl_->num_layers, run_loops,
                   impl_->num_layers * run_loops, st.prompt_tokens, impl_->max_seq, impl_->kv_mode.c_str(),
                   get_footprint_gib());
            fflush(stdout);
        }

        // Reuse the KV of the previous call for the common token prefix (same chat, next turn). At least the last
        // prompt token is always run, it gives the first logits. Early exit leaves later loop slots unwritten, so
        // no reuse after it.
        uint32_t reuse = 0;
        if (impl_->kv_loops == run_loops && exit_thr >= 0.999f) {
            const size_t lim = std::min(impl_->kv_ids.size(), ids.size() - 1);
            while (reuse < lim && impl_->kv_ids[reuse] == ids[reuse]) ++reuse;
        }
        impl_->kv_ids.clear();
        st.reused_tokens = (int)reuse;

        // Phase 1: batched prefill, prefill_chunk tokens per pass
        double tPre0 = now_sec();
        uint32_t pos = reuse;
        const uint32_t n_prompt = (uint32_t)ids.size();
        while (pos < n_prompt) {
            @autoreleasepool {
                uint32_t chunk = std::min<uint32_t>(impl_->prefill_chunk, n_prompt - pos);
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
                        impl_->end_enc(); id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl copyFromBuffer:impl_->hBuf sourceOffset:(size_t)(chunk - 1) * impl_->hidden_size * 4
                                  toBuffer:impl_->xNorm destinationOffset:0 size:(size_t)impl_->hidden_size * 4];
                        [bl endEncoding];
                        lastH = impl_->xNorm;
                    }
                    impl_->encode_q4_linear(cb, lastH, impl_->lm_head, impl_->logitsBuf, 1);
                }
                impl_->run(cb);
                pos += chunk;
            }
        }
        st.prefill_sec = now_sec() - tPre0;
        st.prefill_tok_s = (st.prefill_sec > 0) ? (double)(n_prompt - reuse) / st.prefill_sec : 0.0;
        peak_fp = std::max(peak_fp, get_footprint_gib());

        // Phase 2: Autoregressive looped decode (Baseline T=1, or Stage 2 Self-Speculative Loop + BurstEdit!)
        std::mt19937_64 rng(params.seed);
        int32_t next_tok = impl_->sample_logits((const float*)impl_->logitsBuf.contents,
                                                params.temperature, params.top_p, params.top_k, rng);

        auto is_eos = [&](int32_t t) {
            for (int32_t e : impl_->eos_ids) if (t == e) return true;
            return false;
        };

        // Context history for BurstEdit n-gram drafting (prompt + emitted tokens)
        std::vector<int32_t> history = ids;
        history.reserve(ids.size() + (size_t)params.max_tokens + 16);
        bool cancelled = false;
        auto emit = [&](const std::string& piece, int32_t tok) {
            if (on_token && !on_token(piece, tok, (int)run_loops)) cancelled = true;
        };

        auto find_burst_draft = [&](uint32_t max_drafts, std::vector<int32_t>& out_drafts) {
            out_drafts.clear();
            if (!params.enable_burst_edit || max_drafts == 0 || history.size() < 5) return;
            const size_t n = history.size();
            // Priority 1: exact 3-gram match; Priority 2: exact 2-gram match (great for JSON/code/operational edits!)
            for (int gram = 3; gram >= 2; --gram) {
                if ((int)n < gram + 3) continue;
                for (size_t i = n - (size_t)gram - 1; i >= (size_t)gram - 1; --i) {
                    bool match = true;
                    for (int g = 0; g < gram; ++g) {
                        if (history[i - (size_t)(gram - 1 - g)] != history[n - (size_t)(gram - g)]) {
                            match = false; break;
                        }
                    }
                    if (match) {
                        size_t avail = (n - (size_t)gram) - (i + 1);
                        size_t take = std::min<size_t>(avail, max_drafts);
                        size_t min_take = (gram >= 3) ? 1u : 2u;
                        if (take >= min_take) {
                            for (size_t k = 0; k < take; ++k) {
                                int32_t cand = history[i + 1 + k];
                                if (is_eos(cand)) break;
                                out_drafts.push_back(cand);
                            }
                            if (out_drafts.size() >= min_take) return;
                            out_drafts.clear();
                        }
                        break;
                    }
                    if (i == (size_t)gram - 1) break;
                }
            }
        };

        const bool auto_spec = (params.spec_k < 0);
        const bool use_spec = ((auto_spec || params.spec_k >= 2 || params.enable_burst_edit) &&
                               params.spec_k != 0 && run_loops >= 2 &&
                               params.temperature <= 1e-4f && exit_thr >= 0.999f);
        // Draft width K (tokens per verify step, K=1 = plain decode). Fixed by --spec-k N, or chosen live (-1).
        // Live choice uses only measurements, no constants: the wall time of each kind of pass on this machine
        // (passes are synchronous, so wall time is the real cost) and how often the r=0 draft is accepted at each
        // position. Neon's first version priced passes from weight bytes (alpha_lm, a 5% batch penalty) and one
        // acceptance rate; on Nanbeige-3B it chose drafting where drafting lost (16-21 vs 19-24 tok/s plain).
        const uint32_t k_max = auto_spec ? 8u : (uint32_t)std::clamp(params.spec_k, 1, 8);
        const uint32_t max_burst_k = std::max<uint32_t>(4u, k_max);
        struct KSel {
            uint32_t kmax;
            double t_plain = -1, t_dpass = -1;          // ms: full T=1 step; one r=0 pass + head (T=1)
            double t_verify[9] = {-1,-1,-1,-1,-1,-1,-1,-1,-1};  // ms: loops 1..R-1 + head + argmax at width K
            double reach[9] = {}, ok[9] = {};            // draft position j: times reached, times accepted
            uint32_t steps = 0;
            // Context (n-gram) drafts: verified by all loops at once, so cost = t_full(K); own acceptance stats.
            double t_full[9] = {-1,-1,-1,-1,-1,-1,-1,-1,-1};
            double breach[9] = {}, bok[9] = {};
            uint32_t bsteps = 0;
            double self_cost = -1;   // ms per token of the best self/plain choice at the last choose()
            // Probes keep the acceptance stats fresh. A probe that shows drafting losing doubles the gap to the next
            // one (32 .. 128 steps); a win resets it. Fixed 32-step probes at full width cost Nanbeige-3B ~15%.
            uint32_t next_probe = 0, probe_gap = 32, bnext_probe = 0, bprobe_gap = 32;
            bool probing = false, bprobing = false;
            static double ema(double old, double x) { return old < 0 ? x : 0.8 * old + 0.2 * x; }
            // Acceptance with an optimistic prior worth 2 observations: untried = 1.0, one miss = 0.67, not 0. A single
            // early miss used to zero p(j), lock plain decode and back probes off to 512 steps (Ouro math, Studio).
            double kPrior = 2.0;
            double p(uint32_t j) const { return (ok[j] + kPrior) / (reach[j] + kPrior); }
            double tv(uint32_t k) const {                // nearest measured verify width (batched cost is flat)
                for (uint32_t d = 0; d < 9; ++d) {
                    if (k >= d + 2 && t_verify[k - d] > 0) return t_verify[k - d];
                    if (k + d <= kmax && t_verify[k + d] > 0) return t_verify[k + d];
                }
                return -1;
            }
            uint32_t choose(uint32_t cap) {
                ++steps;
                self_cost = t_plain;
                if (t_plain < 0 || cap < 2) return 1u;                 // measure the plain step first
                probing = false;
                if (t_dpass < 0 || steps >= next_probe) { probing = true; return 2u; }  // cheapest probe
                double best = t_plain; uint32_t best_k = 1;
                double e = 1.0, chain = 1.0;
                for (uint32_t k = 2; k <= cap; ++k) {
                    chain *= p(k - 1); e += chain;
                    double v = tv(k); if (v < 0) continue;
                    double c = (k * t_dpass + v) / e;
                    if (c < best) { best = c; best_k = k; }
                }
                self_cost = best;
                // The verify cost of an unmeasured width is borrowed from the nearest measured one, which overprices
                // narrower widths; measure the narrower neighbour once before settling (Ouro: K=5 chosen, K=4 faster).
                if (best_k > 2 && t_verify[best_k - 1] < 0) return best_k - 1;
                return best_k;
            }
            uint32_t best_self_k(uint32_t cap) {                       // decision without side effects
                double best = t_plain; uint32_t best_k = 1; double e = 1.0, chain = 1.0;
                for (uint32_t k = 2; k <= cap; ++k) {
                    chain *= p(k - 1); e += chain;
                    double v = tv(k); if (v < 0 || t_dpass < 0) continue;
                    double c = (k * t_dpass + v) / e;
                    if (c < best) { best = c; best_k = k; }
                }
                return best_k;
            }
            double pb(uint32_t j) const { return (bok[j] + kPrior) / (breach[j] + kPrior); }
            // Width for a context draft with nc candidates; 1 = not worth verifying, use self/plain instead.
            uint32_t choose_burst(uint32_t nc, double alt_cost) {
                ++bsteps;
                uint32_t cap = std::min<uint32_t>(nc + 1, kmax > 1 ? std::max<uint32_t>(kmax, 4u) : 4u);
                cap = std::min<uint32_t>(cap, 8u);
                bprobing = false;
                if (alt_cost < 0) return 1u;                           // no baseline yet
                if (bsteps >= bnext_probe) { bprobing = true; return cap; }
                double best = alt_cost; uint32_t best_k = 1;
                double e = 1.0, chain = 1.0;
                for (uint32_t k = 2; k <= cap; ++k) {
                    chain *= pb(k - 1); e += chain;
                    double tf = -1;
                    for (uint32_t d = 0; d < 9 && tf < 0; ++d) {
                        if (k >= d + 2 && t_full[k - d] > 0) tf = t_full[k - d];
                        else if (k + d <= 8 && t_full[k + d] > 0) tf = t_full[k + d];
                    }
                    if (tf < 0) return cap;                            // never measured: probe
                    double c = tf / e;
                    if (c < best) { best = c; best_k = k; }
                }
                return best_k;
            }
            void learn_burst(uint32_t k, uint32_t accepted) {
                for (uint32_t j = 1; j < 9; ++j) { breach[j] *= 0.97; bok[j] *= 0.97; }
                for (uint32_t j = 1; j < k && j <= accepted + 1; ++j) { breach[j] += 1; bok[j] += (j <= accepted); }
                if (bprobing) {   // did this probe show the context draft beating the alternative?
                    double e = 1.0, chain = 1.0;
                    for (uint32_t j = 1; j < k; ++j) { chain *= pb(j); e += chain; }
                    bool win = t_full[k] > 0 && self_cost > 0 && t_full[k] / e < self_cost;
                    bprobe_gap = win ? 32u : std::min<uint32_t>(bprobe_gap * 2, 128u);
                    bnext_probe = bsteps + bprobe_gap;
                }
            }
            void learn(uint32_t k, uint32_t accepted) {               // accepted = consecutive drafts accepted
                for (uint32_t j = 1; j < 9; ++j) { reach[j] *= 0.97; ok[j] *= 0.97; }
                for (uint32_t j = 1; j < k && j <= accepted + 1; ++j) { reach[j] += 1; ok[j] += (j <= accepted); }
                if (probing) {
                    probe_gap = best_self_k(kmax) > 1 ? 32u : std::min<uint32_t>(probe_gap * 2, 128u);
                    next_probe = steps + probe_gap;
                }
            }
            // Persist measurements between requests: a 20-token tool call spent most of its steps probing (-11% on
            // Nanbeige). Only the measured costs carry over (see load).
            bool save(const std::string& path) const {
                FILE* f = fopen(path.c_str(), "w"); if (!f) return false;
                fprintf(f, "ksel1 %.6f %.6f\n", t_plain, t_dpass);
                for (int j = 0; j < 9; ++j) fprintf(f, "%.6f %.6f %.6f %.6f %.6f %.6f\n", t_verify[j], t_full[j], reach[j], ok[j], breach[j], bok[j]);
                fprintf(f, "%u %u\n", probe_gap, bprobe_gap);
                fclose(f); return true;
            }
            bool load(const std::string& path) {
                FILE* f = fopen(path.c_str(), "r"); if (!f) return false;
                char tag[8] = {0}; bool good = fscanf(f, "%7s %lf %lf", tag, &t_plain, &t_dpass) == 3 && !strcmp(tag, "ksel1");
                for (int j = 0; good && j < 9; ++j)
                    good = fscanf(f, "%lf %lf %lf %lf %lf %lf", &t_verify[j], &t_full[j], &reach[j], &ok[j], &breach[j], &bok[j]) == 6;
                good = good && fscanf(f, "%u %u", &probe_gap, &bprobe_gap) == 2;
                fclose(f);
                if (!good) { *this = KSel{kmax}; return false; }
                // Only costs carry over: they belong to the machine. Acceptance belongs to the content, so each
                // request starts from the prior and probes at once, as a fresh selector does (D18: carrying
                // acceptance over made an exact-mode code task after a prose task skip drafting, 127 -> 106 tok/s).
                for (int j = 0; j < 9; ++j) reach[j] = ok[j] = breach[j] = bok[j] = 0;
                probe_gap = bprobe_gap = 32; next_probe = bnext_probe = 0;
                return true;
            }
        } ksel{k_max};
        uint64_t ksum = 0, kcount = 0;
        std::string ksel_path;
        if (auto_spec && !getenv("ULOOP_NO_PERSIST")) {
            const char* home = getenv("HOME");
            if (home) {
                std::string dir = std::string(home) + "/.cache/undertow";
                mkdir((std::string(home) + "/.cache").c_str(), 0755); mkdir(dir.c_str(), 0755);
                ksel_path = dir + "/ksel-" + impl_->model_type + "-" + std::to_string(impl_->num_layers) + "x" +
                            std::to_string(run_loops) + (impl_->exact_batch ? "-exact" : "-fast") + ".txt";
                ksel.load(ksel_path);
            }
        }

        double tDec0 = now_sec();
        impl_->gpu_ms = 0; impl_->n_cb = 0;
        uint64_t total_loops_executed = 0;
        uint64_t total_drafts = 0;
        uint64_t total_accepted = 0;
        uint64_t verify_steps = 0;

        if (use_spec) {
            // Stage 2: Adaptive Self-Speculative Loop Verification + Independent BurstEdit!
            // - BurstEdit (n-gram match) runs ALL loops batched in 1 pass (0 draft cost!)
            // - Otherwise the measured selector (KSel) picks K_self
            std::vector<int32_t> burst_cand;
            int32_t draft_in[8];

            while (st.generated_tokens < params.max_tokens && !cancelled) {
                if (is_eos(next_tok) || pos >= impl_->max_seq) break;
                @autoreleasepool {
                    // Emit current confirmed token
                    std::string piece = impl_->tokenizer.decode_token(next_tok);
                    st.generated_tokens++;
                    history.push_back(next_tok);
                    emit(piece, next_tok);
                    if (cancelled || st.generated_tokens >= params.max_tokens || pos + 1 >= impl_->max_seq) break;

                    uint32_t rem_tok = (uint32_t)(params.max_tokens - st.generated_tokens);
                    uint32_t rem_seq = impl_->max_seq - pos;
                    uint32_t K_burst = std::min({max_burst_k, rem_seq, rem_tok + 1u});

                    // 1. Draft width from the model itself (r=0 pass) or plain, then whether a context (n-gram)
                    //    draft beats it; both choices come from measured times and acceptance (KSel).
                    uint32_t K_cap = std::min({k_max, rem_seq, rem_tok + 1u});
                    uint32_t K_self = auto_spec ? ksel.choose(K_cap) : K_cap;
                    burst_cand.clear();
                    if (K_burst >= 2u) find_burst_draft(K_burst - 1u, burst_cand);
                    if (!burst_cand.empty() && auto_spec) {
                        uint32_t kb = ksel.choose_burst((uint32_t)burst_cand.size(), ksel.self_cost);
                        burst_cand.resize(std::min<size_t>(burst_cand.size(), kb > 0 ? kb - 1 : 0));
                    }
                    uint32_t K_actual = 1u;
                    bool did_r0_draft = false, did_burst = false;
                    draft_in[0] = next_tok;

                    if (!burst_cand.empty()) {
                        st.burst_steps++;
                        did_burst = true;
                        const double tB0 = now_sec();
                        for (size_t i = 0; i < burst_cand.size(); ++i) draft_in[1 + i] = burst_cand[i];
                        K_actual = 1u + (uint32_t)burst_cand.size();

                        impl_->read_embeddings_ssd(draft_in, K_actual, (float*)impl_->hBuf.contents);
                        id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                        for (uint32_t r = 0; r < run_loops; ++r) {
                            impl_->encode_one_loop_pass(cb, r, pos, K_actual);
                        }
                        if (!impl_->loop_final_norm) {
                            impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, K_actual);
                        }
                        impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, K_actual);
                        impl_->encode_argmax(cb, K_actual);
                        impl_->run(cb);
                        if (K_actual <= 8) ksel.t_full[K_actual] = KSel::ema(ksel.t_full[K_actual], (now_sec() - tB0) * 1e3);
                    } else {
                        ksum += K_self; kcount++;
                        const double tStep0 = now_sec();

                        if (K_self < 2u) {
                            // Optimal pure T=1 decode (zero wasted r=0 draft passes!) + GPU argmax
                            impl_->read_embeddings_ssd(&next_tok, 1, (float*)impl_->hBuf.contents);
                            id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                            for (uint32_t r = 0; r < run_loops; ++r) impl_->encode_one_loop_pass(cb, r, pos, 1);
                            if (!impl_->loop_final_norm) impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, 1);
                            impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, 1);
                            impl_->encode_argmax(cb, 1);
                            impl_->run(cb);
                            K_actual = 1u;
                            ksel.t_plain = KSel::ema(ksel.t_plain, (now_sec() - tStep0) * 1e3);
                            if (getenv("ULOOP_PROF")) fprintf(stderr, "PROF plain wall=%.2f gpu=%.2f ms\n", (now_sec() - tStep0) * 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                        } else {
                            // Self-Speculative Loop: draft K_self tokens via loop r=0 only, then batch-verify r=1..R-1!
                            did_r0_draft = true;
                            if (impl_->embBuf && impl_->pso_gather && impl_->pso_copy) {
                                // GPU-resident step: drafts feed back through argmax -> tokBuf -> gather on the GPU,
                                // and the verify is committed right behind them; one CPU wait per step (D17).
                                const double tS0 = now_sec();
                                const uint32_t D = impl_->hidden_size;
                                int32_t* tokPtr = (int32_t*)impl_->tokBuf.contents;
                                tokPtr[0] = draft_in[0];
                                id<MTLCommandBuffer> cbD = [impl_->cmdQ commandBuffer];
                                for (uint32_t k = 0; k < K_self; ++k) {
                                    impl_->encode_gather(cbD, k, 1, impl_->hBuf);
                                    impl_->encode_one_loop_pass(cbD, 0, pos + k, 1);
                                    impl_->encode_copy(cbD, impl_->hBuf, 0, impl_->hDraftBuf, (size_t)k * D, D);
                                    if (k + 1 < K_self) {
                                        id<MTLBuffer> lmIn = impl_->hBuf;
                                        if (!impl_->loop_final_norm) {
                                            impl_->encode_rmsnorm(cbD, impl_->hBuf, impl_->final_norm, impl_->xNorm, 1);
                                            lmIn = impl_->xNorm;
                                        }
                                        impl_->encode_q4_linear(cbD, lmIn, impl_->lm_head, impl_->logitsBuf, 1);
                                        impl_->encode_argmax_to(cbD, 1, impl_->tokBuf, (size_t)(k + 1) * 4);
                                    }
                                }
                                impl_->end_enc(); [cbD commit];
                                K_actual = K_self;
                                id<MTLCommandBuffer> cbV = [impl_->cmdQ commandBuffer];
                                impl_->encode_copy(cbV, impl_->hDraftBuf, 0, impl_->hBuf, 0, K_actual * D);
                                for (uint32_t r = 1; r < run_loops; ++r) impl_->encode_one_loop_pass(cbV, r, pos, K_actual);
                                if (!impl_->loop_final_norm)
                                    impl_->encode_rmsnorm(cbV, impl_->hBuf, impl_->final_norm, impl_->hBuf, K_actual);
                                impl_->encode_q4_linear(cbV, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, K_actual);
                                impl_->encode_argmax(cbV, K_actual);
                                impl_->end_enc(); [cbV commit]; [cbV waitUntilCompleted];
                                const double wall = (now_sec() - tS0) * 1e3;
                                const double gD = (cbD.GPUEndTime - cbD.GPUStartTime) * 1e3, gV = (cbV.GPUEndTime - cbV.GPUStartTime) * 1e3;
                                impl_->gpu_ms += gD + gV; impl_->n_cb += 2;
                                for (uint32_t k = 1; k < K_actual; ++k) draft_in[k] = tokPtr[k];
                                // Split the step's wall time by GPU share so KSel keeps comparable costs.
                                const double sD = (gD + gV) > 0 ? gD / (gD + gV) : 0.5;
                                ksel.t_dpass = KSel::ema(ksel.t_dpass, wall * sD / K_self);
                                if (K_actual >= 2 && K_actual <= 8)
                                    ksel.t_verify[K_actual] = KSel::ema(ksel.t_verify[K_actual], wall * (1.0 - sD));
                            } else {
                                float* hDraftPtr = (float*)impl_->hDraftBuf.contents;
                                float* hCurPtr   = (float*)impl_->hBuf.contents;
                                const int32_t* argPtr = (const int32_t*)impl_->argmaxBuf.contents;
                                K_actual = 0;
                                for (uint32_t k = 0; k < K_self; ++k) {
                                    const double tD0 = now_sec();
                                    impl_->read_embeddings_ssd(&draft_in[k], 1, hCurPtr);
                                    id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                                    impl_->encode_one_loop_pass(cb, 0, pos + k, 1);
                                    if (k + 1 < K_self) {
                                        id<MTLBuffer> lmIn = impl_->hBuf;
                                        if (!impl_->loop_final_norm) {
                                            impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->xNorm, 1);
                                            lmIn = impl_->xNorm;
                                        }
                                        impl_->encode_q4_linear(cb, lmIn, impl_->lm_head, impl_->logitsBuf, 1);
                                        impl_->encode_argmax(cb, 1);
                                    }
                                    impl_->run(cb);

                                    if (k + 1 < K_self) ksel.t_dpass = KSel::ema(ksel.t_dpass, (now_sec() - tD0) * 1e3);
                                    // Save exact post-r0 hidden state (exact input to r=1!)
                                    memcpy(hDraftPtr + (size_t)k * impl_->hidden_size, hCurPtr, (size_t)impl_->hidden_size * 4);
                                    K_actual = k + 1;

                                    if (k + 1 < K_self) {
                                        int32_t dtok = argPtr[0];
                                        if (is_eos(dtok)) break;
                                        draft_in[k + 1] = dtok;
                                    }
                                }

                                // Parallel batched verify of loops r=1..R-1 + lm_head + GPU argmax for all K_actual tokens in ONE pass!
                                const double tV0 = now_sec();
                                memcpy(hCurPtr, hDraftPtr, (size_t)K_actual * impl_->hidden_size * 4);
                                id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                                for (uint32_t r = 1; r < run_loops; ++r) {
                                    impl_->encode_one_loop_pass(cb, r, pos, K_actual);
                                }
                                if (!impl_->loop_final_norm) {
                                    impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, K_actual);
                                }
                                impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, K_actual);
                                impl_->encode_argmax(cb, K_actual);
                                impl_->run(cb);
                                if (K_actual >= 2 && K_actual <= 8)
                                    ksel.t_verify[K_actual] = KSel::ema(ksel.t_verify[K_actual], (now_sec() - tV0) * 1e3);
                            }
                        }
                    }

                    // 3. Exact greedy verification across all K_actual positions (using GPU argmax!)
                    verify_steps++;
                    const int32_t* trueIds = (const int32_t*)impl_->argmaxBuf.contents;
                    uint32_t step_drafts = 0, step_acc = 0;
                    for (uint32_t k = 0; k < K_actual; ++k) {
                        int32_t true_tok = trueIds[k];
                        pos++;
                        total_loops_executed += run_loops;

                        if (k + 1 < K_actual) {
                            total_drafts++;
                            step_drafts++;
                            if (true_tok == draft_in[k + 1] && st.generated_tokens < params.max_tokens) {
                                total_accepted++;
                                step_acc++;
                                if (is_eos(true_tok)) {
                                    next_tok = true_tok;
                                    break;
                                }
                                std::string p2 = impl_->tokenizer.decode_token(true_tok);
                                st.generated_tokens++;
                                history.push_back(true_tok);
                                emit(p2, true_tok);
                                continue;
                            } else {
                                // Mismatch: true_tok becomes next step's confirmed token (KV past pos will be overwritten)
                                next_tok = true_tok;
                                break;
                            }
                        } else {
                            // All drafts accepted! true_tok is the bonus token for next step
                            next_tok = true_tok;
                        }
                    }
                    if (did_r0_draft && step_drafts > 0) ksel.learn(K_actual, step_acc);
                    if (did_burst && step_drafts > 0) ksel.learn_burst(K_actual, step_acc);
                    if ((verify_steps & 7u) == 0u) peak_fp = std::max(peak_fp, get_footprint_gib());
                }
            }
        } else {
            for (int step = 0; step < params.max_tokens && !cancelled; ++step) {
                if (is_eos(next_tok) || pos >= impl_->max_seq) break;
                @autoreleasepool {
                    std::string piece = impl_->tokenizer.decode_token(next_tok);
                    st.generated_tokens++;
                    history.push_back(next_tok);
                    emit(piece, next_tok);

                    if (cancelled || step + 1 >= params.max_tokens) break;

                    impl_->read_embeddings_ssd(&next_tok, 1, (float*)impl_->hBuf.contents);

                    uint32_t loops_used = run_loops;
                    if (impl_->has_exit_gate && exit_thr < 0.999f) {
                        float rem_prob = 1.0f;
                        float cdf = 0.0f;
                        for (uint32_t r = 0; r < run_loops; ++r) {
                            id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                            impl_->encode_one_loop_pass(cb, r, pos, 1);
                            impl_->run(cb);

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
                        if (params.exit_kv_fill) impl_->encode_exit_kv_fill(cb, loops_used, run_loops, pos);
                        if (!impl_->loop_final_norm) impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, 1);
                        impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, 1);
                        impl_->run(cb);
                    } else {
                        id<MTLCommandBuffer> cb = [impl_->cmdQ commandBuffer];
                        for (uint32_t r = 0; r < run_loops; ++r) {
                            impl_->encode_one_loop_pass(cb, r, pos, 1);
                        }
                        if (!impl_->loop_final_norm) impl_->encode_rmsnorm(cb, impl_->hBuf, impl_->final_norm, impl_->hBuf, 1);
                        impl_->encode_q4_linear(cb, impl_->hBuf, impl_->lm_head, impl_->logitsBuf, 1);
                        const double tq = now_sec();
                        impl_->run(cb);
                        if (getenv("ULOOP_PROF")) fprintf(stderr, "PROF base wall=%.2f gpu=%.2f ms\n", (now_sec() - tq) * 1e3, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                    }

                    total_loops_executed += loops_used;
                    pos++;
                    next_tok = impl_->sample_logits((const float*)impl_->logitsBuf.contents,
                                                    params.temperature, params.top_p, params.top_k, rng);
                    if ((step & 15) == 0) peak_fp = std::max(peak_fp, get_footprint_gib());
                }
            }
        }

        st.decode_sec = now_sec() - tDec0;
        if (getenv("ULOOP_PROF"))
            fprintf(stderr, "PROF decode wall=%.1f ms gpu=%.1f ms (%.0f%%) cmdbufs=%llu tokens=%d\n", st.decode_sec * 1e3,
                    impl_->gpu_ms, 100.0 * impl_->gpu_ms / std::max(1e-9, st.decode_sec * 1e3),
                    (unsigned long long)impl_->n_cb, st.generated_tokens);
        st.decode_tok_s = (st.decode_sec > 0 && st.generated_tokens > 1)
            ? (double)(st.generated_tokens - 1) / st.decode_sec : 0.0;
        st.avg_loops_per_tok = (st.generated_tokens > 1)
            ? (double)total_loops_executed / (double)(st.generated_tokens - 1) : (double)run_loops;
        st.spec_accept_rate = (total_drafts > 0) ? (double)total_accepted / (double)total_drafts : 0.0;
        st.avg_toks_per_step = (verify_steps > 0) ? (double)st.generated_tokens / (double)verify_steps : 1.0;
        st.peak_footprint_gib = std::max(peak_fp, get_footprint_gib());
        st.kv_resident_gib = resident_gib(impl_->kCache) + resident_gib(impl_->vCache);
        st.swapouts_delta = get_swapouts() - sw0;
        st.thermal_end = thermal_str();

        // KV is valid for the positions that were fed through every loop: the first pos tokens of history. A stop
        // from the caller can land inside a verify step, so then only the prompt is kept.
        if (exit_thr >= 0.999f) {
            const size_t keep = cancelled ? n_prompt : std::min<size_t>(pos, history.size());
            impl_->kv_ids.assign(history.begin(), history.begin() + (std::ptrdiff_t)keep);
            impl_->kv_loops = run_loops;
        }
        if (use_spec && auto_spec && !ksel_path.empty()) ksel.save(ksel_path);
        if (use_spec && auto_spec && getenv("ULOOP_KSEL_TRACE")) {
            fprintf(stderr, "KSEL t_plain=%.2f t_dpass=%.2f verify:", ksel.t_plain, ksel.t_dpass);
            for (uint32_t k = 2; k <= k_max; ++k) fprintf(stderr, " %u:%.2f", k, ksel.t_verify[k]);
            fprintf(stderr, " | p:");
            for (uint32_t j = 1; j < k_max; ++j) fprintf(stderr, " %.2f", ksel.p(j));
            fprintf(stderr, "\n");
        }
        if (params.verbose) {
            if (use_spec) {
                printf("\n---\nDONE | prefill=%d tok (%.1f tok/s) | decode=%d tok (%.2f tok/s) | spec_K=%u accept=%.1f%% (%.2f tok/step, burst=%d) | peak_fp=%.3f GiB | kv_res=%.3f GiB | swapouts=%llu | thermal=%s\n",
                       st.prompt_tokens, st.prefill_tok_s, st.generated_tokens, st.decode_tok_s,
                       kcount ? (unsigned)((ksum + kcount / 2) / kcount) : 1u, st.spec_accept_rate * 100.0, st.avg_toks_per_step, st.burst_steps,
                       st.peak_footprint_gib, st.kv_resident_gib, (unsigned long long)st.swapouts_delta, st.thermal_end.c_str());
            } else {
                printf("\n---\nDONE | prefill=%d tok (%.1f tok/s) | decode=%d tok (%.2f tok/s) | avg_loops=%.2f | peak_fp=%.3f GiB | kv_res=%.3f GiB | swapouts=%llu | thermal=%s\n",
                       st.prompt_tokens, st.prefill_tok_s, st.generated_tokens, st.decode_tok_s,
                       st.avg_loops_per_tok, st.peak_footprint_gib, st.kv_resident_gib,
                       (unsigned long long)st.swapouts_delta, st.thermal_end.c_str());
            }
        }
        if (stats_out) *stats_out = st;
        return true;
    }
}
