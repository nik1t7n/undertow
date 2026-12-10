#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <mach/mach.h>
#import <fcntl.h>
#import <unistd.h>
#import <sys/stat.h>

#include "udit_engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <tuple>
#include <unordered_map>

// =============================================================================
// Exact Ideogram 4.6 Latent Norm Constants (from ideogram4/latent_norm.py)
// =============================================================================
static const float kLatentShift[128] = {
    0.01984364f, 0.10149707f, 0.29689495f, 0.27188619f, -0.21445648f, -0.15979549f, 0.05021099f, -0.15083604f,
    -0.15360136f, -0.20131799f, 0.01922352f, 0.0622626f, 0.10140969f, -0.06739428f, 0.3758261f, -0.233712f,
    0.35164491f, -0.02590912f, -0.0271935f, -0.10833897f, -0.1476848f, -0.01130957f, -0.2298372f, 0.23526423f,
    -0.10893522f, 0.11957631f, 0.04047799f, 0.3134589f, -0.17225064f, -0.18646109f, -0.34691978f, -0.03571246f,
    0.02583857f, 0.10190072f, 0.28402294f, 0.26952152f, -0.21634675f, -0.17938656f, 0.04358909f, -0.15007621f,
    -0.1548502f, -0.18971131f, 0.02710861f, 0.05609494f, 0.10697846f, -0.06854968f, 0.38167698f, -0.24269937f,
    0.35705471f, -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f, -0.21863696f, 0.23228983f,
    -0.11739769f, 0.11693044f, 0.02563311f, 0.31356594f, -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f,
    0.01924137f, 0.07652984f, 0.2995608f, 0.2628057f, -0.22011674f, -0.12715361f, 0.04879879f, -0.14075719f,
    -0.15935895f, -0.2123584f, 0.01974813f, 0.05523547f, 0.10011992f, -0.06428964f, 0.37781868f, -0.21491644f,
    0.34254215f, -0.03153528f, -0.0310082f, -0.10761415f, -0.14730405f, -0.02475182f, -0.2285588f, 0.2515081f,
    -0.10445128f, 0.12446f, 0.07062869f, 0.30880162f, -0.18016875f, -0.18869164f, -0.34533499f, -0.0129177f,
    0.02578168f, 0.07993659f, 0.28642181f, 0.26038408f, -0.22459419f, -0.14820155f, 0.04059549f, -0.14043529f,
    -0.16111187f, -0.2020305f, 0.02602069f, 0.04852717f, 0.10432153f, -0.06309942f, 0.38402443f, -0.22397003f,
    0.34814481f, -0.03774432f, -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f, 0.24872463f,
    -0.11399775f, 0.1222687f, 0.05620835f, 0.309178f, -0.18065738f, -0.19401479f, -0.34495114f, -0.01760592f
};

static const float kLatentScale[128] = {
    1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.6675316f, 1.69059584f, 1.56853198f, 1.62314944f,
    1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f, 1.63322129f, 1.56074359f, 1.73419528f, 1.7919265f,
    1.64040632f, 1.66802808f, 1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
    1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f, 1.65626686f, 1.65976433f,
    1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f, 1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f,
    1.88628859f, 1.56911539f, 1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
    1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f, 1.61659342f, 1.59722044f,
    1.64103121f, 1.5408531f, 1.68610394f, 1.67772755f, 1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f,
    1.64710857f, 1.68163503f, 1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
    1.87618195f, 1.5584375f, 1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f, 1.73124302f, 1.80666627f,
    1.6463621f, 1.65932006f, 1.60816188f, 1.75682671f, 1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f,
    1.63396035f, 1.53505068f, 1.65534289f, 1.67132281f, 1.80317197f, 1.6767314f, 1.65700938f, 1.68426259f,
    1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f, 1.5730906f, 1.61928553f,
    1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f, 1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f,
    1.64688773f, 1.66121492f, 1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
    1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f, 1.65655173f, 1.68533454f
};

// =============================================================================
// Utilities: Timing, Memory, Thermal, FP16<->FP32, Exact Acklam ndtri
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

// Acklam inverse standard normal CDF (accurate to < 1.15e-9, matches torch.special.ndtri)
static double acklam_ndtri(double p) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return  std::numeric_limits<double>::infinity();
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    const double p_low = 0.02425, p_high = 1.0 - p_low;
    double q, r;
    if (p < p_low) {
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        q = p - 0.5;
        r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
}

static float logit_normal_schedule(double u, double mean, double std_v) {
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * 18.0));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * -15.0));
    double z = acklam_ndtri(u);
    double y = mean + std_v * z;
    double expit = (y >= 0.0) ? (1.0 / (1.0 + std::exp(-y))) : (std::exp(y) / (1.0 + std::exp(y)));
    double t = 1.0 - expit;
    if (t < t_min) t = t_min;
    if (t > t_max) t = t_max;
    return (float)t;
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// =============================================================================
// Native Zero-Dependency HuggingFace ByteLevel BPE Tokenizer (Qwen3-VL / GPT-4)
// =============================================================================
struct HfBpeTokenizer {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, int32_t> special_tokens;
    std::vector<std::string> special_list;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::string byte_to_utf8[256];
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
        }
    }

    bool load(const std::string& json_path) {
        init_byte_table();
        NSData* data = [NSData dataWithContentsOfFile:@(json_path.c_str())];
        if (!data) return false;
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root || err) return false;

        NSDictionary* model = root[@"model"];
        NSDictionary* vdict = model[@"vocab"];
        vocab.reserve(vdict.count + 64);
        for (NSString* k in vdict) {
            vocab[k.UTF8String] = [vdict[k] intValue];
        }
        NSArray* added = root[@"added_tokens"];
        for (NSDictionary* a in added) {
            std::string s = [a[@"content"] UTF8String];
            int32_t id = [a[@"id"] intValue];
            vocab[s] = id;
            special_tokens[s] = id;
            special_list.push_back(s);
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

        // Extract pre_tokenizer regex (default Qwen2/3 pattern)
        NSString* pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        NSDictionary* pt = root[@"pre_tokenizer"];
        if ([pt[@"type"] isEqualToString:@"Sequence"]) {
            for (NSDictionary* sub in pt[@"pretokenizers"]) {
                if ([sub[@"type"] isEqualToString:@"Split"] && sub[@"pattern"][@"Regex"]) {
                    pattern = sub[@"pattern"][@"Regex"];
                    break;
                }
            }
        }
        pre_regex = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
        return pre_regex != nil;
    }

    void bpe_encode_chunk(const std::string& utf8_chunk, std::vector<int32_t>& out) const {
        if (utf8_chunk.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(utf8_chunk.size());
        for (unsigned char c : utf8_chunk) syms.push_back(byte_to_utf8[c]);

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
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            std::string a = syms[best_idx], b = syms[best_idx + 1];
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
        while (pos < text.size()) {
            // Find earliest special token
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
                NSString* ns = [NSString stringWithUTF8String:seg.c_str()];
                NSArray<NSTextCheckingResult*>* matches = [pre_regex matchesInString:ns options:0 range:NSMakeRange(0, ns.length)];
                for (NSTextCheckingResult* m in matches) {
                    NSString* sub = [ns substringWithRange:m.range];
                    bpe_encode_chunk(sub.UTF8String, ids);
                }
            }
            if (best_pos == std::string::npos) break;
            ids.push_back(special_tokens.at(best_sp));
            pos = best_pos + best_sp.size();
        }
        return ids;
    }
};

// =============================================================================
// Tensor Metadata & Manifest Structures
// =============================================================================
struct TensorRef {
    size_t offset = 0;
    size_t bytes  = 0;
    std::vector<int64_t> shape;
    std::string dtype;
};

struct LayerMeta {
    int index = 0;
    size_t offset = 0;
    size_t bytes  = 0;
    std::unordered_map<std::string, TensorRef> tensors;
};

static TensorRef parse_tref(NSDictionary* d) {
    TensorRef r;
    r.offset = [d[@"offset"] unsignedLongLongValue];
    r.bytes  = [d[@"bytes"] unsignedLongLongValue];
    r.dtype  = [d[@"dtype"] UTF8String];
    for (NSNumber* n in d[@"shape"]) r.shape.push_back([n longLongValue]);
    return r;
}

// =============================================================================
// Image I/O via Apple ImageIO (Zero external libs!)
// =============================================================================
static bool save_rgb_png(const std::string& path, const uint8_t* rgb, int W, int H) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    // Convert RGB -> RGBA for CGImage
    std::vector<uint8_t> rgba((size_t)W * H * 4);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        rgba[i*4+0] = rgb[i*3+0];
        rgba[i*4+1] = rgb[i*3+1];
        rgba[i*4+2] = rgb[i*3+2];
        rgba[i*4+3] = 255;
    }
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, cs,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    bool ok = false;
    if (dst && img) {
        CGImageDestinationAddImage(dst, img, nullptr);
        ok = CGImageDestinationFinalize(dst);
    }
    if (dst) CFRelease(dst);
    if (img) CGImageRelease(img);
    if (ctx) CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    return ok;
}

static bool load_rgb_image_resized(const std::string& path, int target_w, int target_h, std::vector<float>& out_nchw) {
    NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;

    int W = target_w > 0 ? target_w : (int)CGImageGetWidth(img);
    int H = target_h > 0 ? target_h : (int)CGImageGetHeight(img);
    std::vector<uint8_t> rgba((size_t)W * H * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, cs,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    // Composite over clean white so transparent cutouts do not darken semi-transparent edges
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, W, H));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, W, H), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);

    out_nchw.resize((size_t)3 * H * W);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t idx = (size_t)y * W + x;
            out_nchw[0 * (size_t)H * W + idx] = (float)rgba[idx*4+0] / 127.5f - 1.0f;
            out_nchw[1 * (size_t)H * W + idx] = (float)rgba[idx*4+1] / 127.5f - 1.0f;
            out_nchw[2 * (size_t)H * W + idx] = (float)rgba[idx*4+2] / 127.5f - 1.0f;
        }
    }
    return true;
}

static id<MTLBuffer> load_file_to_mtlbuffer_nocache(id<MTLDevice> dev, const std::string& path) {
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
// UditEngine::Impl
// =============================================================================
struct UditEngine::Impl {
    std::string bundle_dir;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;
    id<MTLIOCommandQueue> ioQ = nil;

    // Metal compute PSOs
    id<MTLComputePipelineState> pso_dequant_fp8 = nil;
    id<MTLComputePipelineState> pso_dequant_fp8_scalar = nil;
    id<MTLComputePipelineState> pso_dequant_fp8_trans = nil;
    id<MTLComputePipelineState> pso_rmsnorm_mod = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gated_add = nil;
    id<MTLComputePipelineState> pso_rmsnorm_gated_add_and_norm = nil;
    id<MTLComputePipelineState> pso_layernorm_mod = nil;
    id<MTLComputePipelineState> pso_add_inplace = nil;
    id<MTLComputePipelineState> pso_silu_mul = nil;
    id<MTLComputePipelineState> pso_add_bias = nil;
    id<MTLComputePipelineState> pso_adaln_act = nil;
    id<MTLComputePipelineState> pso_dit_qkv_mrope = nil;
    id<MTLComputePipelineState> pso_dit_qkv_mrope_off = nil;
    id<MTLComputePipelineState> pso_dit_kv_cache_io = nil;
    id<MTLComputePipelineState> pso_qwen3_qk_rope = nil;
    id<MTLComputePipelineState> pso_flash_causal_128 = nil;
    id<MTLComputePipelineState> pso_vae_gn = nil;
    id<MTLComputePipelineState> pso_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_vae_im2col = nil;
    id<MTLComputePipelineState> pso_vae_im2col_f16 = nil;
    id<MTLComputePipelineState> pso_vae_scatter = nil;
    id<MTLComputePipelineState> pso_vae_scatter_f16 = nil;
    id<MTLComputePipelineState> pso_vae_up2x = nil;
    id<MTLComputePipelineState> pso_vae_attn = nil;
    id<MTLComputePipelineState> pso_vae_crop = nil;

    // Cached MPSGraph native BFloat16 GEMM executables keyed by (M, N, K, transB)
    std::map<std::tuple<size_t, size_t, size_t, int>, MPSGraphExecutable*> bf16_gemm_cache;
    // Cached VAE mid.attn_1 SDPA executables keyed by (C, N)
    std::map<std::pair<uint32_t, uint32_t>, MPSGraphExecutable*> vae_mid_attn_cache;

    HfBpeTokenizer tokenizer;

    // Text Encoder manifest
    int txt_layers = 36, txt_dim = 4096, txt_heads = 32, txt_kv_heads = 8, txt_head_dim = 128, txt_inter = 12288;
    float txt_eps = 1e-6f;
    double txt_rope_theta = 5000000.0;
    std::vector<int> txt_tap_layers;
    std::string txt_embed_file, txt_layers_file;
    size_t txt_max_layer_bytes = 0;
    std::vector<LayerMeta> txt_layer_meta;

    // DiT manifest
    int dit_layers = 34, dit_dim = 4608, dit_heads = 18, dit_head_dim = 256, dit_inter = 12288, dit_adaln_dim = 512;
    int dit_in_ch = 128, dit_ref_ch = 512, dit_llm_dim = 53248;
    float dit_eps = 1e-5f;
    double dit_rope_theta = 5000000.0;
    int mrope_sec[3] = {24, 20, 20};
    std::string dit_io_file, dit_layers_file;
    size_t dit_io_bytes = 0, dit_max_layer_bytes = 0;
    std::unordered_map<std::string, TensorRef> dit_io_meta;
    std::vector<LayerMeta> dit_layer_meta;

    // VAE manifest
    std::string vae_file;
    size_t vae_bytes = 0;
    std::unordered_map<std::string, TensorRef> vae_meta;
    id<MTLBuffer> vae_col_scratch_   = nil;
    id<MTLBuffer> vae_y_scratch_     = nil;
    id<MTLBuffer> vae_w_f16_scratch_ = nil;
    bool vae_use_fp16_conv = false;

    // Helpers
    void encode_dequant_fp8_transposed(id<MTLCommandBuffer> cb, id<MTLBuffer> srcBuf,
                                       const TensorRef& wRef, const TensorRef& sRef,
                                       id<MTLBuffer> dstFp16KN) {
        uint32_t rows = (uint32_t)wRef.shape[0];
        uint32_t cols = (uint32_t)wRef.shape[1];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_dequant_fp8_trans];
        [enc setBuffer:srcBuf offset:wRef.offset atIndex:0];
        [enc setBuffer:srcBuf offset:sRef.offset atIndex:1];
        [enc setBuffer:dstFp16KN offset:0 atIndex:2];
        [enc setBytes:&rows length:4 atIndex:3];
        [enc setBytes:&cols length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((cols + 31u) / 32u, (rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }

    MPSGraphExecutable* get_bf16_gemm(size_t M, size_t N, size_t K, bool transB) {
        auto key = std::make_tuple(M, N, K, transB ? 1 : 0);
        auto it = bf16_gemm_cache.find(key);
        if (it != bf16_gemm_cache.end()) return it->second;
        MPSGraph* g = [MPSGraph new];
        NSArray<NSNumber*>* shA = @[@(M), @(K)];
        NSArray<NSNumber*>* shB = transB ? @[@(N), @(K)] : @[@(K), @(N)];
        MPSGraphTensor* A = [g placeholderWithShape:shA dataType:MPSDataTypeBFloat16 name:@"A"];
        MPSGraphTensor* B = [g placeholderWithShape:shB dataType:MPSDataTypeBFloat16 name:@"B"];
        MPSGraphTensor* Bmat = transB ? [g transposeTensor:B dimension:0 withDimension:1 name:@"BT"] : B;
        MPSGraphTensor* C = [g matrixMultiplicationWithPrimaryTensor:A secondaryTensor:Bmat name:@"C"];
        MPSGraphShapedType* tA = [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeBFloat16];
        MPSGraphShapedType* tB = [[MPSGraphShapedType alloc] initWithShape:shB dataType:MPSDataTypeBFloat16];
        MPSGraphExecutable* exe = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:dev]
                                                 feeds:@{A: tA, B: tB}
                                         targetTensors:@[C] targetOperations:nil compilationDescriptor:nil];
        bf16_gemm_cache[key] = exe;
        return exe;
    }

    void encode_gemm_bf16(MPSCommandBuffer* mcb, size_t M, size_t N, size_t K,
                          id<MTLBuffer> A, size_t aOff, id<MTLBuffer> B_buf, size_t bOff,
                          id<MTLBuffer> C, size_t cOff, bool transB = false) {
        MPSGraphExecutable* exe = get_bf16_gemm(M, N, K, transB);
        (void)aOff; (void)bOff; (void)cOff;
        NSArray<NSNumber*>* shB = transB ? @[@(N), @(K)] : @[@(K), @(N)];
        MPSGraphTensorData* dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:A shape:@[@(M), @(K)] dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData* dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:B_buf shape:shB dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData* dC = [[MPSGraphTensorData alloc] initWithMTLBuffer:C shape:@[@(M), @(N)] dataType:MPSDataTypeBFloat16];
        [exe encodeToCommandBuffer:mcb inputsArray:@[dA, dB] resultsArray:@[dC] executionDescriptor:nil];
    }

    void encode_fp8_linear(MPSCommandBuffer* mcb, size_t M,
                           id<MTLBuffer> xBuf, size_t xOff,
                           id<MTLBuffer> layerBuf, const std::unordered_map<std::string, TensorRef>& tmap,
                           const std::string& prefix,
                           id<MTLBuffer> wScratch, id<MTLBuffer> yBuf, size_t yOff,
                           bool add_bias = false) {
        const auto& wRef = tmap.at(prefix + ".weight");
        size_t N = (size_t)wRef.shape[0];
        size_t K = (size_t)wRef.shape[1];
        if (wRef.dtype == "fp8_e4m3") {
            const auto& sRef = tmap.at(prefix + ".weight_scale");
            // Dequantize directly into transposed [K, N] so MPSGraph GEMM skips transposeTensor!
            encode_dequant_fp8_transposed(mcb, layerBuf, wRef, sRef, wScratch);
            encode_gemm_bf16(mcb, M, N, K, xBuf, xOff, wScratch, 0, yBuf, yOff, false);
        } else {
            id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
            [bl copyFromBuffer:layerBuf sourceOffset:wRef.offset toBuffer:wScratch destinationOffset:0 size:wRef.bytes];
            [bl endEncoding];
            encode_gemm_bf16(mcb, M, N, K, xBuf, xOff, wScratch, 0, yBuf, yOff, true);
        }
        if (add_bias) {
            auto it = tmap.find(prefix + ".bias");
            if (it != tmap.end()) {
                uint32_t m32 = (uint32_t)M, n32 = (uint32_t)N;
                id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
                [enc setComputePipelineState:pso_add_bias];
                [enc setBuffer:yBuf offset:yOff atIndex:0];
                [enc setBuffer:layerBuf offset:it->second.offset atIndex:1];
                [enc setBytes:&m32 length:4 atIndex:2];
                [enc setBytes:&n32 length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
            }
        }
    }

    void encode_rmsnorm(id<MTLCommandBuffer> cb, id<MTLBuffer> xBuf, size_t xOff,
                        id<MTLBuffer> wBuf, size_t wOff,
                        id<MTLBuffer> modBuf, size_t modOff, bool use_mod,
                        id<MTLBuffer> outBuf, size_t outOff,
                        uint32_t rows, uint32_t D, float eps) {
        uint32_t um = use_mod ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rmsnorm_mod];
        [enc setBuffer:xBuf offset:xOff atIndex:0];
        [enc setBuffer:wBuf offset:wOff atIndex:1];
        [enc setBuffer:(use_mod ? modBuf : wBuf) offset:(use_mod ? modOff : 0) atIndex:2];
        [enc setBuffer:outBuf offset:outOff atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc setBytes:&um length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    void encode_rmsnorm_gated_add(id<MTLCommandBuffer> cb, id<MTLBuffer> hBuf, id<MTLBuffer> xBuf,
                                  id<MTLBuffer> wBuf, size_t wOff,
                                  id<MTLBuffer> gateBuf, size_t gateOff,
                                  uint32_t rows, uint32_t D, float eps) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rmsnorm_gated_add];
        [enc setBuffer:hBuf offset:0 atIndex:0];
        [enc setBuffer:xBuf offset:0 atIndex:1];
        [enc setBuffer:wBuf offset:wOff atIndex:2];
        [enc setBuffer:gateBuf offset:gateOff atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc setBytes:&eps length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    void encode_rmsnorm_gated_add_and_norm(id<MTLCommandBuffer> cb, id<MTLBuffer> hBuf, id<MTLBuffer> xBuf,
                                           id<MTLBuffer> wBuf, size_t wAddOff,
                                           id<MTLBuffer> gateBuf, size_t gateOff,
                                           size_t wNextOff, size_t modNextOff,
                                           id<MTLBuffer> outNextBuf,
                                           uint32_t rows, uint32_t D, float eps) {
        if ((D & 3u) != 0u) {
            encode_rmsnorm_gated_add(cb, hBuf, xBuf, wBuf, wAddOff, gateBuf, gateOff, rows, D, eps);
            encode_rmsnorm(cb, hBuf, 0, wBuf, wNextOff, gateBuf, modNextOff, true, outNextBuf, 0, rows, D, eps);
            return;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_rmsnorm_gated_add_and_norm];
        [enc setBuffer:hBuf offset:0 atIndex:0];
        [enc setBuffer:xBuf offset:0 atIndex:1];
        [enc setBuffer:wBuf offset:wAddOff atIndex:2];
        [enc setBuffer:gateBuf offset:gateOff atIndex:3];
        [enc setBuffer:wBuf offset:wNextOff atIndex:4];
        [enc setBuffer:gateBuf offset:modNextOff atIndex:5];
        [enc setBuffer:outNextBuf offset:0 atIndex:6];
        [enc setBytes:&D length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    // =========================================================================
    // Phase 1: Qwen3-VL-8B Text Encoder (2-layer MTLIO ping-pong, <0.7 GiB RAM)
    // Returns interleaved llm_features [L_text, 4096 * 13] as FP16
    // =========================================================================
    bool run_text_encoder(const std::vector<int32_t>& token_ids, std::vector<uint16_t>& out_llm_fp16,
                          double& peak_fp, bool verbose) {
        const uint32_t L = (uint32_t)token_ids.size();
        const uint32_t D = (uint32_t)txt_dim;
        const uint32_t Hq = (uint32_t)txt_heads;
        const uint32_t Hkv = (uint32_t)txt_kv_heads;
        const uint32_t Dh = (uint32_t)txt_head_dim;
        const uint32_t Inter = (uint32_t)txt_inter;

        // 1. pread ONLY the needed prompt token embeddings from text_embed.bin (zero RAM on 1.24 GiB table!)
        std::string emb_path = bundle_dir + "/" + txt_embed_file;
        int efd = open(emb_path.c_str(), O_RDONLY);
        if (efd < 0) { perror("open text_embed.bin"); return false; }
        id<MTLBuffer> hBuf = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModeShared];
        uint16_t* hPtr = (uint16_t*)hBuf.contents;
        for (uint32_t i = 0; i < L; ++i) {
            off_t off = (off_t)token_ids[i] * D * 2;
            ssize_t r = pread(efd, hPtr + (size_t)i * D, (size_t)D * 2, off);
            if (r != (ssize_t)(D * 2)) { close(efd); return false; }
            // text_embed.bin stores FP16 -> convert in-place to native BF16
            for (uint32_t d = 0; d < D; ++d) {
                hPtr[(size_t)i * D + d] = f32_to_bf16(fp16_to_f32(hPtr[(size_t)i * D + d]));
            }
        }
        close(efd);

        // 2. Precompute 1D RoPE cos/sin [L, 128] (for text pos=(p,p,p), interleaved MRoPE == 1D RoPE!)
        id<MTLBuffer> cosBuf = [dev newBufferWithLength:(size_t)L * Dh * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sinBuf = [dev newBufferWithLength:(size_t)L * Dh * 4 options:MTLResourceStorageModeShared];
        float* cPtr = (float*)cosBuf.contents;
        float* sPtr = (float*)sinBuf.contents;
        std::vector<double> inv_freq(Dh / 2);
        for (uint32_t i = 0; i < Dh / 2; ++i) {
            inv_freq[i] = 1.0 / std::pow(txt_rope_theta, (double)(2 * i) / (double)Dh);
        }
        for (uint32_t p = 0; p < L; ++p) {
            for (uint32_t i = 0; i < Dh / 2; ++i) {
                double ang = (double)p * inv_freq[i];
                float c = (float)std::cos(ang), s = (float)std::sin(ang);
                cPtr[p * Dh + i] = c; cPtr[p * Dh + i + Dh / 2] = c;
                sPtr[p * Dh + i] = s; sPtr[p * Dh + i + Dh / 2] = s;
            }
        }

        // 3. Open text_layers.bin with F_GLOBAL_NOCACHE + MTLIO
        std::string layers_path = bundle_dir + "/" + txt_layers_file;
        int lfd = open(layers_path.c_str(), O_RDONLY);
        if (lfd < 0) { perror("open text_layers.bin"); return false; }
        fcntl(lfd, F_GLOBAL_NOCACHE, 1);
        NSError* err = nil;
        id<MTLIOFileHandle> ioFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:@(layers_path.c_str())] error:&err];
        if (!ioFile) { close(lfd); return false; }

        // 2-layer ping-pong buffers + FP16 weight scratch (max matrix: gate_proj [12288, 4096] = 96 MiB!)
        id<MTLBuffer> ping[2];
        ping[0] = [dev newBufferWithLength:txt_max_layer_bytes options:MTLResourceStorageModeShared];
        ping[1] = [dev newBufferWithLength:txt_max_layer_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> wScratch = [dev newBufferWithLength:(size_t)Inter * D * 2 options:MTLResourceStorageModePrivate];

        // Small activation buffers (L <= 2048 -> tiny!)
        id<MTLBuffer> xNorm  = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> qRaw   = [dev newBufferWithLength:(size_t)L * Hq * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> kRaw   = [dev newBufferWithLength:(size_t)L * Hkv * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> vRaw   = [dev newBufferWithLength:(size_t)L * Hkv * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Qbuf   = [dev newBufferWithLength:(size_t)Hq * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Kbuf   = [dev newBufferWithLength:(size_t)Hkv * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Vbuf   = [dev newBufferWithLength:(size_t)Hkv * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> attnO  = [dev newBufferWithLength:(size_t)L * Hq * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> projO  = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> gBuf   = [dev newBufferWithLength:(size_t)L * Inter * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> uBuf   = [dev newBufferWithLength:(size_t)L * Inter * 2 options:MTLResourceStorageModePrivate];

        // Interleaved tap storage: (L, D, 13)
        const int num_taps = (int)txt_tap_layers.size();
        out_llm_fp16.assign((size_t)L * D * num_taps, 0);
        std::unordered_map<int, int> tap_idx;
        for (int i = 0; i < num_taps; ++i) tap_idx[txt_tap_layers[i]] = i;

        // Preload layer 0
        {
            id<MTLIOCommandBuffer> iocb = [ioQ commandBuffer];
            [iocb loadBuffer:ping[0] offset:0 size:txt_layer_meta[0].bytes sourceHandle:ioFile sourceHandleOffset:txt_layer_meta[0].offset];
            [iocb commit]; [iocb waitUntilCompleted];
        }

        id<MTLSharedEvent> evIO  = [dev newSharedEvent];
        id<MTLSharedEvent> evGPU = [dev newSharedEvent];
        evIO.signaledValue = 0; evGPU.signaledValue = 0;
        id<MTLCommandBuffer> gpuRing[2] = {nil, nil};
        id<MTLIOCommandBuffer> ioRing[3] = {nil, nil, nil};

        for (int lay = 0; lay < txt_layers; ++lay) {
            int cur = lay & 1, nxt = (lay + 1) & 1;
            const auto& tm = txt_layer_meta[lay].tensors;

            // Sliding 2-layer window: wait for lay-2 to finish and drain its MPSHeap immediately
            if (gpuRing[cur]) {
                [gpuRing[cur] waitUntilCompleted];
                gpuRing[cur] = nil;
                ioRing[(lay + 1) % 3] = nil;
            }

            @autoreleasepool {
                if (lay + 1 < txt_layers) {
                    id<MTLIOCommandBuffer> iocb = [ioQ commandBuffer];
                    if (lay >= 1) [iocb waitForEvent:evGPU value:(uint64_t)lay];
                    [iocb loadBuffer:ping[nxt] offset:0 size:txt_layer_meta[lay + 1].bytes
                        sourceHandle:ioFile sourceHandleOffset:txt_layer_meta[lay + 1].offset];
                    [iocb signalEvent:evIO value:(uint64_t)(lay + 1)];
                    [iocb commit];
                    ioRing[(lay + 1) % 3] = iocb;
                }

                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                id<MTLCommandBuffer> cb = mcb;
                if (lay >= 1) [cb encodeWaitForEvent:evIO value:(uint64_t)lay];

                // Attention block
                encode_rmsnorm(cb, hBuf, 0, ping[cur], tm.at("input_layernorm.weight").offset, nil, 0, false, xNorm, 0, L, D, txt_eps);
                encode_fp8_linear(mcb, L, xNorm, 0, ping[cur], tm, "self_attn.q_proj", wScratch, qRaw, 0);
                encode_fp8_linear(mcb, L, xNorm, 0, ping[cur], tm, "self_attn.k_proj", wScratch, kRaw, 0);
                encode_fp8_linear(mcb, L, xNorm, 0, ping[cur], tm, "self_attn.v_proj", wScratch, vRaw, 0);
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_qwen3_qk_rope];
                    [enc setBuffer:qRaw offset:0 atIndex:0];
                    [enc setBuffer:kRaw offset:0 atIndex:1];
                    [enc setBuffer:vRaw offset:0 atIndex:2];
                    [enc setBuffer:ping[cur] offset:tm.at("self_attn.q_norm.weight").offset atIndex:3];
                    [enc setBuffer:ping[cur] offset:tm.at("self_attn.k_norm.weight").offset atIndex:4];
                    [enc setBuffer:cosBuf offset:0 atIndex:5];
                    [enc setBuffer:sinBuf offset:0 atIndex:6];
                    [enc setBuffer:Qbuf offset:0 atIndex:7];
                    [enc setBuffer:Kbuf offset:0 atIndex:8];
                    [enc setBuffer:Vbuf offset:0 atIndex:9];
                    [enc setBytes:&L length:4 atIndex:10];
                    [enc setBytes:&Hq length:4 atIndex:11];
                    [enc setBytes:&Hkv length:4 atIndex:12];
                    [enc setBytes:&Dh length:4 atIndex:13];
                    [enc setBytes:&txt_eps length:4 atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(L, Hq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_flash_causal_128];
                    [enc setBuffer:Qbuf offset:0 atIndex:0];
                    [enc setBuffer:Kbuf offset:0 atIndex:1];
                    [enc setBuffer:Vbuf offset:0 atIndex:2];
                    [enc setBuffer:attnO offset:0 atIndex:3];
                    [enc setBytes:&L length:4 atIndex:4];
                    [enc setBytes:&Hq length:4 atIndex:5];
                    [enc setBytes:&Hkv length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(L, Hq, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                }
                encode_fp8_linear(mcb, L, attnO, 0, ping[cur], tm, "self_attn.o_proj", wScratch, projO, 0);
                {
                    uint32_t tot = L * D;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_inplace];
                    [enc setBuffer:hBuf offset:0 atIndex:0];
                    [enc setBuffer:projO offset:0 atIndex:1];
                    [enc setBytes:&tot length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }

                // MLP block
                encode_rmsnorm(cb, hBuf, 0, ping[cur], tm.at("post_attention_layernorm.weight").offset, nil, 0, false, xNorm, 0, L, D, txt_eps);
                encode_fp8_linear(mcb, L, xNorm, 0, ping[cur], tm, "mlp.gate_proj", wScratch, gBuf, 0);
                encode_fp8_linear(mcb, L, xNorm, 0, ping[cur], tm, "mlp.up_proj", wScratch, uBuf, 0);
                {
                    uint32_t tot = L * Inter;
                    uint32_t tot4 = (tot + 3u) >> 2;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_silu_mul];
                    [enc setBuffer:gBuf offset:0 atIndex:0];
                    [enc setBuffer:uBuf offset:0 atIndex:1];
                    [enc setBuffer:gBuf offset:0 atIndex:2];
                    [enc setBytes:&tot length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(tot4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encode_fp8_linear(mcb, L, gBuf, 0, ping[cur], tm, "mlp.down_proj", wScratch, projO, 0);
                {
                    uint32_t tot = L * D;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_inplace];
                    [enc setBuffer:hBuf offset:0 atIndex:0];
                    [enc setBuffer:projO offset:0 atIndex:1];
                    [enc setBytes:&tot length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }

                [cb encodeSignalEvent:evGPU value:(uint64_t)(lay + 1)];
                [mcb commit];
                gpuRing[cur] = cb;

                // Capture tap if this layer is in QWEN3_VL_ACTIVATION_LAYERS
                auto tit = tap_idx.find(lay);
                if (tit != tap_idx.end()) {
                    [cb waitUntilCompleted];
                    gpuRing[cur] = nil;
                    int tslot = tit->second;
                    const uint16_t* src = (const uint16_t*)hBuf.contents;
                    for (uint32_t p = 0; p < L; ++p) {
                        for (uint32_t d = 0; d < D; ++d) {
                            out_llm_fp16[((size_t)p * D + d) * num_taps + tslot] = src[(size_t)p * D + d];
                        }
                    }
                }
            }
        }
        for (int s = 0; s < 3; ++s) { if (ioRing[s])  { [ioRing[s] waitUntilCompleted];  ioRing[s] = nil; } }
        for (int s = 0; s < 2; ++s) { if (gpuRing[s]) { [gpuRing[s] waitUntilCompleted]; gpuRing[s] = nil; } }

        peak_fp = std::max(peak_fp, get_footprint_gib());
        if (verbose) {
            printf("  [Phase 1: Qwen3-VL-8B] %u tokens, 36 layers streamed (fp=%.3f GiB)\n", L, get_footprint_gib());
        }
        bf16_gemm_cache.clear();
        close(lfd);
        return true;
    }

    // =========================================================================
    // VAE Helpers (used by Phase 1.5 Encoder & Phase 3 Decoder)
    // =========================================================================
    id<MTLBuffer> vae_run_gn(id<MTLCommandBuffer> cb, id<MTLBuffer> vaeBuf, const std::string& pfx,
                             id<MTLBuffer> x, uint32_t C, uint32_t H, uint32_t W, bool silu) {
        id<MTLBuffer> out = [dev newBufferWithLength:(size_t)C * H * W * 4 options:MTLResourceStorageModePrivate];
        uint32_t HW = H * W, G = 32, sFlag = silu ? 1u : 0u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_vae_gn];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:vaeBuf offset:vae_meta.at(pfx + ".weight").offset atIndex:1];
        [enc setBuffer:vaeBuf offset:vae_meta.at(pfx + ".bias").offset atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&C length:4 atIndex:4];
        [enc setBytes:&HW length:4 atIndex:5];
        [enc setBytes:&G length:4 atIndex:6];
        [enc setBytes:&sFlag length:4 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        return out;
    }

    id<MTLBuffer> vae_run_conv(id<MTLCommandBuffer> cb, id<MTLBuffer> vaeBuf, const std::string& pfx,
                               id<MTLBuffer> x, uint32_t Cin, uint32_t Hin, uint32_t Win,
                               uint32_t Cout, uint32_t Hout, uint32_t Wout,
                               uint32_t K, uint32_t stride, uint32_t pad,
                               id<MTLBuffer> resBuf = nil) {
        id<MTLBuffer> out = [dev newBufferWithLength:(size_t)Cout * Hout * Wout * 4 options:MTLResourceStorageModePrivate];
        uint32_t add_r = (resBuf != nil) ? 1u : 0u;
        const size_t wOff = vae_meta.at(pfx + ".weight").offset;
        const size_t bOff = vae_meta.at(pfx + ".bias").offset;

        if (K == 1u && stride == 1u) {
            // Fast 1x1 Conv = single MPSMatrixMultiplication: W [Cout, Cin] @ X [Cin, H*W] -> Y [Cout, H*W]
            size_t HW = (size_t)Hout * Wout;
            id<MTLBuffer> yRaw = [dev newBufferWithLength:(size_t)Cout * HW * 4 options:MTLResourceStorageModePrivate];
            MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:Cout columns:Cin rowBytes:Cin*4 dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:Cin columns:HW rowBytes:HW*4 dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:Cout columns:HW rowBytes:HW*4 dataType:MPSDataTypeFloat32];
            MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:vaeBuf offset:wOff descriptor:dW];
            MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:x offset:0 descriptor:dX];
            MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:yRaw offset:0 descriptor:dY];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
                                                                               resultRows:Cout resultColumns:HW interiorColumns:Cin alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:cb leftMatrix:mW rightMatrix:mX resultMatrix:mY];
            uint32_t y0 = 0, stripH = Hout;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_vae_scatter];
            [enc setBuffer:yRaw offset:0 atIndex:0];
            [enc setBuffer:vaeBuf offset:bOff atIndex:1];
            [enc setBuffer:(resBuf ? resBuf : out) offset:0 atIndex:2];
            [enc setBuffer:out offset:0 atIndex:3];
            [enc setBytes:&Cout length:4 atIndex:4];
            [enc setBytes:&Hout length:4 atIndex:5];
            [enc setBytes:&Wout length:4 atIndex:6];
            [enc setBytes:&y0 length:4 atIndex:7];
            [enc setBytes:&stripH length:4 atIndex:8];
            [enc setBytes:&add_r length:4 atIndex:9];
            [enc dispatchThreads:MTLSizeMake(Wout, Hout, Cout) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
            [enc endEncoding];
            return out;
        }

        // Fast 3x3 Conv via strip-tiled im2col + MPSMatrixMultiplication (reuses fixed 96 MiB scratch!)
        // Hybrid FP16 path: FP16 im2col + FP16 GEMM (2x Apple Silicon throughput & 2x wider strips),
        // with FP32 GroupNorm, FP32 bias, and FP32 residual add preserved for lossless visual quality.
        uint32_t Kdim = Cin * 9u;
        const bool useF16 = vae_use_fp16_conv && (vae_w_f16_scratch_ != nil) &&
                            ((size_t)Cout * Kdim * 2 <= vae_w_f16_scratch_.length);
        const size_t elemBytes = useF16 ? 2u : 4u;
        size_t bytesPerRow = (size_t)std::max(Kdim, Cout) * Wout * elemBytes;
        const size_t kScratchMax = 96ULL * 1024 * 1024;
        uint32_t maxStrip = (uint32_t)std::max<size_t>(8, std::min<size_t>(Hout, kScratchMax / std::max<size_t>(1, bytesPerRow)));
        size_t colBytes = (size_t)Kdim * maxStrip * Wout * elemBytes;
        size_t yBytes   = (size_t)Cout * maxStrip * Wout * elemBytes;
        id<MTLBuffer> colBuf = (vae_col_scratch_ && vae_col_scratch_.length >= colBytes)
            ? vae_col_scratch_ : [dev newBufferWithLength:colBytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> yStrip = (vae_y_scratch_ && vae_y_scratch_.length >= yBytes)
            ? vae_y_scratch_ : [dev newBufferWithLength:yBytes options:MTLResourceStorageModePrivate];

        if (useF16) {
            uint32_t wElems = Cout * Kdim;
            uint32_t wElems4 = (wElems + 3u) >> 2;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_f32_to_f16];
            [enc setBuffer:vaeBuf offset:wOff atIndex:0];
            [enc setBuffer:vae_w_f16_scratch_ offset:0 atIndex:1];
            [enc setBytes:&wElems length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(wElems4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        for (uint32_t y0 = 0; y0 < Hout; y0 += maxStrip) {
            uint32_t stripH = std::min(maxStrip, Hout - y0);
            size_t N = (size_t)stripH * Wout;
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:(useF16 ? pso_vae_im2col_f16 : pso_vae_im2col)];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:colBuf offset:0 atIndex:1];
                [enc setBytes:&Cin length:4 atIndex:2];
                [enc setBytes:&Hin length:4 atIndex:3];
                [enc setBytes:&Win length:4 atIndex:4];
                [enc setBytes:&Wout length:4 atIndex:5];
                [enc setBytes:&y0 length:4 atIndex:6];
                [enc setBytes:&stripH length:4 atIndex:7];
                [enc setBytes:&stride length:4 atIndex:8];
                [enc setBytes:&pad length:4 atIndex:9];
                [enc dispatchThreads:MTLSizeMake(Wout, stripH, Kdim) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                [enc endEncoding];
            }
            MPSDataType dt = useF16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:Cout columns:Kdim rowBytes:Kdim*elemBytes dataType:dt];
            MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:Kdim columns:N rowBytes:N*elemBytes dataType:dt];
            MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:Cout columns:N rowBytes:N*elemBytes dataType:dt];
            MPSMatrix* mW = useF16
                ? [[MPSMatrix alloc] initWithBuffer:vae_w_f16_scratch_ offset:0 descriptor:dW]
                : [[MPSMatrix alloc] initWithBuffer:vaeBuf offset:wOff descriptor:dW];
            MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:colBuf offset:0 descriptor:dC];
            MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:yStrip offset:0 descriptor:dY];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
                                                                               resultRows:Cout resultColumns:N interiorColumns:Kdim alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:cb leftMatrix:mW rightMatrix:mC resultMatrix:mY];
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:(useF16 ? pso_vae_scatter_f16 : pso_vae_scatter)];
                [enc setBuffer:yStrip offset:0 atIndex:0];
                [enc setBuffer:vaeBuf offset:bOff atIndex:1];
                [enc setBuffer:(resBuf ? resBuf : out) offset:0 atIndex:2];
                [enc setBuffer:out offset:0 atIndex:3];
                [enc setBytes:&Cout length:4 atIndex:4];
                [enc setBytes:&Hout length:4 atIndex:5];
                [enc setBytes:&Wout length:4 atIndex:6];
                [enc setBytes:&y0 length:4 atIndex:7];
                [enc setBytes:&stripH length:4 atIndex:8];
                [enc setBytes:&add_r length:4 atIndex:9];
                [enc dispatchThreads:MTLSizeMake(Wout, stripH, Cout) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                [enc endEncoding];
            }
        }
        return out;
    }

    id<MTLBuffer> vae_run_resnet_exec(id<MTLBuffer> vaeBuf, const std::string& pfx,
                                      id<MTLBuffer> x, uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                                      double& peak_fp) {
        size_t maxTensorBytes = (size_t)std::max(Cin, Cout) * H * W * 4;
        if (maxTensorBytes < 192ULL * 1024 * 1024) {
            id<MTLBuffer> out = nil;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                id<MTLBuffer> h = vae_run_gn(cb, vaeBuf, pfx + ".norm1", x, Cin, H, W, true);
                h = vae_run_conv(cb, vaeBuf, pfx + ".conv1", h, Cin, H, W, Cout, H, W, 3, 1, 1);
                h = vae_run_gn(cb, vaeBuf, pfx + ".norm2", h, Cout, H, W, true);
                id<MTLBuffer> skip = (Cin != Cout)
                    ? vae_run_conv(cb, vaeBuf, pfx + ".nin_shortcut", x, Cin, H, W, Cout, H, W, 1, 1, 0)
                    : x;
                out = vae_run_conv(cb, vaeBuf, pfx + ".conv2", h, Cout, H, W, Cout, H, W, 3, 1, 1, skip);
                [cb commit]; [cb waitUntilCompleted];
                peak_fp = std::max(peak_fp, get_footprint_gib());
            }
            return out;
        }
        // High-res (>=192 MiB/tensor, e.g. 1024x1024): split into 2 commits so at most 2 large tensors live in RAM at once!
        id<MTLBuffer> skip = nil;
        id<MTLBuffer> h1 = nil;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            if (Cin != Cout) {
                skip = vae_run_conv(cb, vaeBuf, pfx + ".nin_shortcut", x, Cin, H, W, Cout, H, W, 1, 1, 0);
            } else {
                skip = x;
            }
            id<MTLBuffer> gn1 = vae_run_gn(cb, vaeBuf, pfx + ".norm1", x, Cin, H, W, true);
            h1 = vae_run_conv(cb, vaeBuf, pfx + ".conv1", gn1, Cin, H, W, Cout, H, W, 3, 1, 1);
            [cb commit]; [cb waitUntilCompleted];
            peak_fp = std::max(peak_fp, get_footprint_gib());
        }
        x = nil; // drop input immediately when Cin != Cout (saves 1 GiB at 1024x1024!)
        id<MTLBuffer> out = nil;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
            id<MTLBuffer> gn2 = vae_run_gn(cb, vaeBuf, pfx + ".norm2", h1, Cout, H, W, true);
            out = vae_run_conv(cb, vaeBuf, pfx + ".conv2", gn2, Cout, H, W, Cout, H, W, 3, 1, 1, skip);
            [cb commit]; [cb waitUntilCompleted];
            peak_fp = std::max(peak_fp, get_footprint_gib());
        }
        return out;
    }

    id<MTLBuffer> vae_run_mid_attn_exec(id<MTLBuffer> vaeBuf, const std::string& pfx,
                                        id<MTLBuffer> x, uint32_t C, uint32_t H, uint32_t W,
                                        double& peak_fp) {
        id<MTLBuffer> out = nil;
        @autoreleasepool {
            MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
            id<MTLCommandBuffer> cb = mcb;
            id<MTLBuffer> h = vae_run_gn(cb, vaeBuf, pfx + ".norm", x, C, H, W, false);
            id<MTLBuffer> q = vae_run_conv(cb, vaeBuf, pfx + ".q", h, C, H, W, C, H, W, 1, 1, 0);
            id<MTLBuffer> k = vae_run_conv(cb, vaeBuf, pfx + ".k", h, C, H, W, C, H, W, 1, 1, 0);
            id<MTLBuffer> v = vae_run_conv(cb, vaeBuf, pfx + ".v", h, C, H, W, C, H, W, 1, 1, 0);
            uint32_t N = H * W;
            id<MTLBuffer> ao = [dev newBufferWithLength:(size_t)C * N * 4 options:MTLResourceStorageModePrivate];

            // Fast tiled FlashAttention via cached MPSGraph SDPA
            NSArray<NSNumber*>* shCN = @[@(1), @(1), @(C), @(N)];
            auto akey = std::make_pair(C, N);
            MPSGraphExecutable* exe = nil;
            auto ait = vae_mid_attn_cache.find(akey);
            if (ait != vae_mid_attn_cache.end()) {
                exe = ait->second;
            } else {
                MPSGraph* g = [MPSGraph new];
                MPSGraphTensor* gQ = [g placeholderWithShape:shCN dataType:MPSDataTypeFloat32 name:@"q"];
                MPSGraphTensor* gK = [g placeholderWithShape:shCN dataType:MPSDataTypeFloat32 name:@"k"];
                MPSGraphTensor* gV = [g placeholderWithShape:shCN dataType:MPSDataTypeFloat32 name:@"v"];
                MPSGraphTensor* qT = [g transposeTensor:gQ dimension:2 withDimension:3 name:@"qT"];
                MPSGraphTensor* kT = [g transposeTensor:gK dimension:2 withDimension:3 name:@"kT"];
                MPSGraphTensor* vT = [g transposeTensor:gV dimension:2 withDimension:3 name:@"vT"];
                float sc = 1.0f / std::sqrt((float)C);
                MPSGraphTensor* aT = [g scaledDotProductAttentionWithQueryTensor:qT keyTensor:kT valueTensor:vT
                                                                      maskTensor:nil scale:sc name:@"vae_sdpa"];
                MPSGraphTensor* aCN = [g transposeTensor:aT dimension:2 withDimension:3 name:@"aCN"];
                MPSGraphShapedType* st = [[MPSGraphShapedType alloc] initWithShape:shCN dataType:MPSDataTypeFloat32];
                exe = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:dev]
                                     feeds:@{gQ: st, gK: st, gV: st}
                             targetTensors:@[aCN] targetOperations:nil compilationDescriptor:nil];
                vae_mid_attn_cache[akey] = exe;
            }
            MPSGraphTensorData* dQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:q shape:shCN dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* dK = [[MPSGraphTensorData alloc] initWithMTLBuffer:k shape:shCN dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* dV = [[MPSGraphTensorData alloc] initWithMTLBuffer:v shape:shCN dataType:MPSDataTypeFloat32];
            MPSGraphTensorData* dO = [[MPSGraphTensorData alloc] initWithMTLBuffer:ao shape:shCN dataType:MPSDataTypeFloat32];
            [exe encodeToCommandBuffer:mcb inputsArray:@[dQ, dK, dV] resultsArray:@[dO] executionDescriptor:nil];

            out = vae_run_conv(cb, vaeBuf, pfx + ".proj_out", ao, C, H, W, C, H, W, 1, 1, 0, x);
            [mcb commit]; [mcb waitUntilCompleted];
            peak_fp = std::max(peak_fp, get_footprint_gib());
        }
        return out;
    }

    id<MTLBuffer> load_vae_buffer() {
        std::string vpath = bundle_dir + "/" + vae_file;
        return load_file_to_mtlbuffer_nocache(dev, vpath);
    }

    // Phase 1.5: Encode reference image -> [num_ref, 512] FP16 + (grid_h, grid_w)
    bool run_vae_encode_ref(const std::string& img_path, int snap_w, int snap_h,
                            std::vector<uint16_t>& out_ref_fp16, int& grid_h, int& grid_w, double& peak_fp) {
        std::vector<float> rgb_nchw;
        if (!load_rgb_image_resized(img_path, snap_w, snap_h, rgb_nchw)) return false;

        id<MTLBuffer> vaeBuf = load_vae_buffer();
        if (!vaeBuf) return false;
        vae_col_scratch_   = [dev newBufferWithLength:96ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        vae_y_scratch_     = [dev newBufferWithLength:96ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        vae_w_f16_scratch_ = vae_use_fp16_conv ? [dev newBufferWithLength:16ULL * 1024 * 1024 options:MTLResourceStorageModePrivate] : nil;

        uint32_t H = (uint32_t)snap_h, W = (uint32_t)snap_w;
        id<MTLBuffer> h = [dev newBufferWithBytes:rgb_nchw.data() length:rgb_nchw.size() * 4 options:MTLResourceStorageModeShared];
        const uint32_t ch_mult[4] = {128, 256, 512, 512};

        {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                h = vae_run_conv(cb, vaeBuf, "encoder.conv_in", h, 3, H, W, 128, H, W, 3, 1, 1);
                [cb commit]; [cb waitUntilCompleted];
            }
        }
        uint32_t curC = 128;
        for (int lvl = 0; lvl < 4; ++lvl) {
            uint32_t outC = ch_mult[lvl];
            for (int b = 0; b < 2; ++b) {
                std::string pfx = "encoder.down." + std::to_string(lvl) + ".block." + std::to_string(b);
                h = vae_run_resnet_exec(vaeBuf, pfx, h, curC, outC, H, W, peak_fp);
                curC = outC;
            }
            if (lvl < 3) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                    std::string dpfx = "encoder.down." + std::to_string(lvl) + ".downsample.conv";
                    h = vae_run_conv(cb, vaeBuf, dpfx, h, curC, H, W, curC, H / 2, W / 2, 3, 2, 0);
                    H /= 2; W /= 2;
                    [cb commit]; [cb waitUntilCompleted];
                    peak_fp = std::max(peak_fp, get_footprint_gib());
                }
            }
        }
        id<MTLBuffer> momShared = [dev newBufferWithLength:(size_t)32 * H * W * 4 options:MTLResourceStorageModeShared];
        h = vae_run_resnet_exec(vaeBuf, "encoder.mid.block_1", h, 512, 512, H, W, peak_fp);
        h = vae_run_mid_attn_exec(vaeBuf, "encoder.mid.attn_1", h, 512, H, W, peak_fp);
        h = vae_run_resnet_exec(vaeBuf, "encoder.mid.block_2", h, 512, 512, H, W, peak_fp);
        {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                h = vae_run_gn(cb, vaeBuf, "encoder.norm_out", h, 512, H, W, true);
                h = vae_run_conv(cb, vaeBuf, "encoder.conv_out", h, 512, H, W, 64, H, W, 3, 1, 1);
                id<MTLBuffer> moments = vae_run_conv(cb, vaeBuf, "encoder.quant_conv", h, 64, H, W, 64, H, W, 1, 1, 0);
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:moments sourceOffset:0 toBuffer:momShared destinationOffset:0 size:(size_t)32 * H * W * 4];
                [bl endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                peak_fp = std::max(peak_fp, get_footprint_gib());
            }
        }
        vae_col_scratch_   = nil;
        vae_y_scratch_     = nil;
        vae_w_f16_scratch_ = nil;
        vae_mid_attn_cache.clear();
        const float* zPtr = (const float*)momShared.contents;
        grid_h = (int)H / 4;
        grid_w = (int)W / 4;
        out_ref_fp16.resize((size_t)grid_h * grid_w * 512);
        for (int gh = 0; gh < grid_h; ++gh) {
            for (int gw = 0; gw < grid_w; ++gw) {
                size_t tok = (size_t)gh * grid_w + gw;
                for (int ph = 0; ph < 4; ++ph) {
                    for (int pw = 0; pw < 4; ++pw) {
                        uint32_t ly = (uint32_t)(gh * 4 + ph);
                        uint32_t lx = (uint32_t)(gw * 4 + pw);
                        int s_slot = ((ly & 1u) * 2 + (lx & 1u)) * 32;
                        for (int c = 0; c < 32; ++c) {
                            float val = zPtr[((size_t)c * H + ly) * W + lx];
                            val = (val - kLatentShift[s_slot + c]) / kLatentScale[s_slot + c];
                            out_ref_fp16[tok * 512 + (ph * 4 + pw) * 32 + c] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
        return true;
    }

    // Helper: run pure-conv VAE upsample pyramid (up.3..up.0 -> norm_out -> conv_out) on a [512, th, tw] tile
    std::vector<float> vae_decode_pyramid_tile(id<MTLBuffer> vaeBuf, id<MTLBuffer> hIn,
                                               uint32_t th, uint32_t tw, double& peak_fp) {
        const uint32_t ch_mult[4] = {128, 256, 512, 512};
        id<MTLBuffer> h = hIn;
        uint32_t H = th, W = tw, curC = 512;
        for (int lvl = 3; lvl >= 0; --lvl) {
            uint32_t outC = ch_mult[lvl];
            for (int b = 0; b < 3; ++b) {
                std::string pfx = "decoder.up." + std::to_string(lvl) + ".block." + std::to_string(b);
                h = vae_run_resnet_exec(vaeBuf, pfx, h, curC, outC, H, W, peak_fp);
                curC = outC;
            }
            if (lvl > 0) {
                @autoreleasepool {
                    id<MTLCommandBuffer> ucb = [cmdQ commandBuffer];
                    id<MTLBuffer> up = [dev newBufferWithLength:(size_t)curC * (H*2) * (W*2) * 4 options:MTLResourceStorageModePrivate];
                    id<MTLComputeCommandEncoder> enc = [ucb computeCommandEncoder];
                    [enc setComputePipelineState:pso_vae_up2x];
                    [enc setBuffer:h offset:0 atIndex:0];
                    [enc setBuffer:up offset:0 atIndex:1];
                    [enc setBytes:&curC length:4 atIndex:2];
                    [enc setBytes:&H length:4 atIndex:3];
                    [enc setBytes:&W length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(W*2, H*2, curC) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                    [enc endEncoding];
                    H *= 2; W *= 2;
                    std::string upfx = "decoder.up." + std::to_string(lvl) + ".upsample.conv";
                    h = vae_run_conv(ucb, vaeBuf, upfx, up, curC, H, W, curC, H, W, 3, 1, 1);
                    [ucb commit]; [ucb waitUntilCompleted];
                    peak_fp = std::max(peak_fp, get_footprint_gib());
                }
            }
        }
        std::vector<float> rgb((size_t)3 * H * W);
        @autoreleasepool {
            id<MTLCommandBuffer> fcb = [cmdQ commandBuffer];
            h = vae_run_gn(fcb, vaeBuf, "decoder.norm_out", h, 128, H, W, true);
            id<MTLBuffer> rgbGpu = vae_run_conv(fcb, vaeBuf, "decoder.conv_out", h, 128, H, W, 3, H, W, 3, 1, 1);
            id<MTLBuffer> rgbShared = [dev newBufferWithLength:(size_t)3 * H * W * 4 options:MTLResourceStorageModeShared];
            id<MTLBlitCommandEncoder> bl = [fcb blitCommandEncoder];
            [bl copyFromBuffer:rgbGpu sourceOffset:0 toBuffer:rgbShared destinationOffset:0 size:(size_t)3 * H * W * 4];
            [bl endEncoding];
            [fcb commit]; [fcb waitUntilCompleted];
            peak_fp = std::max(peak_fp, get_footprint_gib());
            memcpy(rgb.data(), rgbShared.contents, rgb.size() * 4);
        }
        return rgb;
    }

    // Phase 3: Decode latents z [gh*gw, 128] FP32 -> RGB PNG
    // Post-Mid-Attn Spatial Tiling runs global mid.attn_1 once on full (H,W), then tiles only the conv upsample pyramid
    // whenever output > 512px -> keeps 1024px+ VAE peak RAM under ~2.2 GiB with zero tile seams or tone shifts!
    bool run_vae_decode_png(const std::vector<float>& z_tokens, int grid_h, int grid_w,
                            const std::string& out_path, double& peak_fp, bool verbose) {
        id<MTLBuffer> vaeBuf = load_vae_buffer();
        if (!vaeBuf) return false;
        vae_col_scratch_   = [dev newBufferWithLength:96ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        vae_y_scratch_     = [dev newBufferWithLength:96ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        vae_w_f16_scratch_ = vae_use_fp16_conv ? [dev newBufferWithLength:16ULL * 1024 * 1024 options:MTLResourceStorageModePrivate] : nil;

        uint32_t H = (uint32_t)(grid_h * 2);
        uint32_t W = (uint32_t)(grid_w * 2);
        std::vector<float> z_nchw((size_t)32 * H * W);

        // Unpatch + denormalize: (gh, gw, 2, 2, 32) -> (32, gh*2, gw*2)
        for (int gh = 0; gh < grid_h; ++gh) {
            for (int gw = 0; gw < grid_w; ++gw) {
                size_t tok = (size_t)gh * grid_w + gw;
                for (int ph = 0; ph < 2; ++ph) {
                    for (int pw = 0; pw < 2; ++pw) {
                        for (int c = 0; c < 32; ++c) {
                            int ch128 = (ph * 2 + pw) * 32 + c;
                            float v = z_tokens[tok * 128 + ch128] * kLatentScale[ch128] + kLatentShift[ch128];
                            z_nchw[((size_t)c * H + (gh * 2 + ph)) * W + (gw * 2 + pw)] = v;
                        }
                    }
                }
            }
        }

        id<MTLBuffer> h = [dev newBufferWithBytes:z_nchw.data() length:z_nchw.size() * 4 options:MTLResourceStorageModeShared];
        {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                h = vae_run_conv(cb, vaeBuf, "decoder.post_quant_conv", h, 32, H, W, 32, H, W, 1, 1, 0);
                h = vae_run_conv(cb, vaeBuf, "decoder.conv_in", h, 32, H, W, 512, H, W, 3, 1, 1);
                [cb commit]; [cb waitUntilCompleted];
                peak_fp = std::max(peak_fp, get_footprint_gib());
            }
        }
        h = vae_run_resnet_exec(vaeBuf, "decoder.mid.block_1", h, 512, 512, H, W, peak_fp);
        h = vae_run_mid_attn_exec(vaeBuf, "decoder.mid.attn_1", h, 512, H, W, peak_fp);
        h = vae_run_resnet_exec(vaeBuf, "decoder.mid.block_2", h, 512, 512, H, W, peak_fp);

        uint32_t outH = H * 8u, outW = W * 8u;
        std::vector<uint8_t> rgb8((size_t)outH * outW * 3);

        if (outH <= 512u && outW <= 512u) {
            std::vector<float> rgb = vae_decode_pyramid_tile(vaeBuf, h, H, W, peak_fp);
            for (uint32_t y = 0; y < outH; ++y) {
                for (uint32_t x = 0; x < outW; ++x) {
                    size_t hw = (size_t)y * outW + x;
                    for (int c = 0; c < 3; ++c) {
                        float raw = rgb[(size_t)c * outH * outW + hw];
                        float v = std::isfinite(raw) ? std::clamp(raw, -1.0f, 1.0f) : 0.0f;
                        rgb8[hw * 3 + c] = (uint8_t)std::lround((v + 1.0f) * 127.5f);
                    }
                }
            }
        } else {
            auto make_tiles = [](uint32_t total, uint32_t tile_max, uint32_t overlap) {
                std::vector<std::pair<uint32_t, uint32_t>> spans;
                if (total <= tile_max) { spans.push_back({0, total}); return spans; }
                uint32_t stride = tile_max - overlap;
                for (uint32_t s = 0; s < total; s += stride) {
                    uint32_t e = std::min(total, s + tile_max);
                    if (e == total && e > tile_max) s = total - tile_max;
                    spans.push_back({s, e});
                    if (e == total) break;
                }
                return spans;
            };
            const uint32_t tileMax = 72u;
            const uint32_t latOverlap = 16u;
            auto ySpans = make_tiles(H, tileMax, latOverlap);
            auto xSpans = make_tiles(W, tileMax, latOverlap);

            std::vector<float> rgbAcc((size_t)3 * outH * outW, 0.0f);
            std::vector<float> wAcc((size_t)outH * outW, 0.0f);
            const uint32_t C512 = 512u;
            const float featherPx = (float)(latOverlap * 8u);

            for (size_t tyi = 0; tyi < ySpans.size(); ++tyi) {
                uint32_t y0 = ySpans[tyi].first, y1 = ySpans[tyi].second, th = y1 - y0;
                bool hasTop = (tyi > 0), hasBot = (tyi + 1 < ySpans.size());
                for (size_t txi = 0; txi < xSpans.size(); ++txi) {
                    uint32_t x0 = xSpans[txi].first, x1 = xSpans[txi].second, tw = x1 - x0;
                    bool hasLeft = (txi > 0), hasRight = (txi + 1 < xSpans.size());

                    std::vector<float> tileRgb;
                    @autoreleasepool {
                        id<MTLBuffer> cropBuf = [dev newBufferWithLength:(size_t)C512 * th * tw * 4 options:MTLResourceStorageModePrivate];
                        id<MTLCommandBuffer> ccb = [cmdQ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [ccb computeCommandEncoder];
                        [enc setComputePipelineState:pso_vae_crop];
                        [enc setBuffer:h offset:0 atIndex:0];
                        [enc setBuffer:cropBuf offset:0 atIndex:1];
                        [enc setBytes:&C512 length:4 atIndex:2];
                        [enc setBytes:&H length:4 atIndex:3];
                        [enc setBytes:&W length:4 atIndex:4];
                        [enc setBytes:&y0 length:4 atIndex:5];
                        [enc setBytes:&x0 length:4 atIndex:6];
                        [enc setBytes:&th length:4 atIndex:7];
                        [enc setBytes:&tw length:4 atIndex:8];
                        [enc dispatchThreads:MTLSizeMake(tw, th, C512) threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                        [enc endEncoding];
                        [ccb commit]; [ccb waitUntilCompleted];
                        tileRgb = vae_decode_pyramid_tile(vaeBuf, cropBuf, th, tw, peak_fp);
                    }

                    uint32_t tOutH = th * 8u, tOutW = tw * 8u;
                    uint32_t oy0 = y0 * 8u, ox0 = x0 * 8u;
                    for (uint32_t y = 0; y < tOutH; ++y) {
                        float wy = 1.0f;
                        if (hasTop && (float)y < featherPx) {
                            wy *= 0.5f - 0.5f * std::cos((float)M_PI * ((float)y + 0.5f) / featherPx);
                        }
                        if (hasBot && (float)(tOutH - 1u - y) < featherPx) {
                            wy *= 0.5f - 0.5f * std::cos((float)M_PI * ((float)(tOutH - 1u - y) + 0.5f) / featherPx);
                        }
                        for (uint32_t x = 0; x < tOutW; ++x) {
                            float wx = 1.0f;
                            if (hasLeft && (float)x < featherPx) {
                                wx *= 0.5f - 0.5f * std::cos((float)M_PI * ((float)x + 0.5f) / featherPx);
                            }
                            if (hasRight && (float)(tOutW - 1u - x) < featherPx) {
                                wx *= 0.5f - 0.5f * std::cos((float)M_PI * ((float)(tOutW - 1u - x) + 0.5f) / featherPx);
                            }
                            float w = std::max(1e-5f, wy * wx);
                            size_t srcHw = (size_t)y * tOutW + x;
                            size_t dstHw = (size_t)(oy0 + y) * outW + (ox0 + x);
                            wAcc[dstHw] += w;
                            for (int c = 0; c < 3; ++c) {
                                rgbAcc[(size_t)c * outH * outW + dstHw] += w * tileRgb[(size_t)c * tOutH * tOutW + srcHw];
                            }
                        }
                    }
                }
            }
            for (uint32_t y = 0; y < outH; ++y) {
                for (uint32_t x = 0; x < outW; ++x) {
                    size_t hw = (size_t)y * outW + x;
                    float invW = 1.0f / std::max(1e-5f, wAcc[hw]);
                    for (int c = 0; c < 3; ++c) {
                        float raw = rgbAcc[(size_t)c * outH * outW + hw] * invW;
                        float v = std::isfinite(raw) ? std::clamp(raw, -1.0f, 1.0f) : 0.0f;
                        rgb8[hw * 3 + c] = (uint8_t)std::lround((v + 1.0f) * 127.5f);
                    }
                }
            }
        }

        vae_col_scratch_   = nil;
        vae_y_scratch_     = nil;
        vae_w_f16_scratch_ = nil;
        vae_mid_attn_cache.clear();
        peak_fp = std::max(peak_fp, get_footprint_gib());
        bool saved = save_rgb_png(out_path, rgb8.data(), (int)outW, (int)outH);
        if (verbose) {
            printf("  [Phase 3: Flux2 VAE] decoded %ux%u%s -> %s (fp=%.3f GiB)\n",
                   outW, outH, (outH > 512u || outW > 512u) ? " (tiled)" : "",
                   out_path.c_str(), get_footprint_gib());
        }
        return saved;
    }

    // Instant 0-RAM (0.4ms) linear latent-to-RGB live preview (written atomically via tmp+rename)
    static bool write_live_latent_preview(const std::vector<float>& z_clean, int grid_h, int grid_w,
                                          const std::string& dst_path) {
        int H = grid_h * 2, W = grid_w * 2;
        std::vector<float> lat((size_t)32 * H * W);
        for (int gh = 0; gh < grid_h; ++gh) {
            for (int gw = 0; gw < grid_w; ++gw) {
                size_t tok = (size_t)gh * grid_w + gw;
                for (int ph = 0; ph < 2; ++ph) {
                    for (int pw = 0; pw < 2; ++pw) {
                        for (int c = 0; c < 32; ++c) {
                            int ch128 = (ph * 2 + pw) * 32 + c;
                            float v = z_clean[tok * 128 + ch128] * kLatentScale[ch128] + kLatentShift[ch128];
                            lat[((size_t)c * H + (gh * 2 + ph)) * W + (gw * 2 + pw)] = v;
                        }
                    }
                }
            }
        }
        // Calibrated 32-ch Flux2 KL latent -> RGB Ridge regression matrix (true-color 0.4ms live preview!)
        static const float kRgbMat[32][3] = {
            {  0.00447f,  0.00463f, -0.00381f }, { -0.00806f, -0.00846f, -0.00036f },
            { -0.00842f,  0.00142f,  0.01800f }, {  0.02516f,  0.04710f,  0.05205f },
            {  0.01137f, -0.00772f, -0.00923f }, { -0.00061f,  0.00563f,  0.00422f },
            {  0.00768f,  0.04112f,  0.01744f }, {  0.00746f,  0.00641f,  0.00450f },
            { -0.06676f, -0.05768f, -0.03958f }, {  0.00765f,  0.00537f,  0.00601f },
            {  0.00201f,  0.00683f,  0.01065f }, {  0.03254f,  0.01209f, -0.01080f },
            { -0.00784f, -0.01283f, -0.01259f }, {  0.00459f,  0.00735f,  0.00400f },
            {  0.00603f,  0.00208f,  0.00320f }, { -0.02255f,  0.00474f,  0.00260f },
            {  0.00289f, -0.00117f, -0.00909f }, {  0.00456f,  0.00237f,  0.00767f },
            {  0.01576f,  0.00793f,  0.00588f }, {  0.00632f, -0.02049f, -0.01859f },
            { -0.00283f,  0.00108f,  0.00421f }, {  0.00366f, -0.00855f, -0.01015f },
            { -0.00767f, -0.01292f, -0.01217f }, { -0.00626f, -0.00867f, -0.00395f },
            { -0.00709f,  0.01102f,  0.00881f }, {  0.00195f, -0.00220f, -0.00548f },
            {  0.00709f,  0.00123f,  0.00377f }, { -0.00399f, -0.00183f, -0.00939f },
            { -0.00941f, -0.00917f, -0.00742f }, { -0.01934f, -0.00227f, -0.00144f },
            {  0.00684f,  0.01149f,  0.00854f }, {  0.00075f, -0.00834f, -0.01124f },
        };
        static const float kRgbBias[3] = {  0.38033f,  0.41837f,  0.49289f };
        std::vector<uint8_t> rgb8((size_t)H * W * 3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float r = kRgbBias[0], g = kRgbBias[1], b = kRgbBias[2];
                for (int c = 0; c < 32; ++c) {
                    float v = lat[((size_t)c * H + y) * W + x];
                    r += v * kRgbMat[c][0];
                    g += v * kRgbMat[c][1];
                    b += v * kRgbMat[c][2];
                }
                size_t idx = ((size_t)y * W + x) * 3;
                rgb8[idx + 0] = (uint8_t)std::lround(std::clamp(r, 0.0f, 1.0f) * 255.0f);
                rgb8[idx + 1] = (uint8_t)std::lround(std::clamp(g, 0.0f, 1.0f) * 255.0f);
                rgb8[idx + 2] = (uint8_t)std::lround(std::clamp(b, 0.0f, 1.0f) * 255.0f);
            }
        }
        std::string tmp = dst_path + ".tmp.png";
        if (!save_rgb_png(tmp, rgb8.data(), W, H)) return false;
        return rename(tmp.c_str(), dst_path.c_str()) == 0;
    }

    // =========================================================================
    // Phase 2: 34-Layer Single-Stream DiT (2-layer MTLIO ping-pong, <1.4 GiB RAM)
    // =========================================================================
    bool run_dit_loop(const UditGenParams& params,
                      const std::vector<uint16_t>& llm_fp16, int num_text,
                      const std::vector<uint16_t>& ref_fp16, int ref_gh, int ref_gw,
                      int grid_h, int grid_w,
                      std::vector<float>& out_z,
                      double& dit_ms_per_layer, double& peak_fp) {
        const uint32_t D = (uint32_t)dit_dim;
        const uint32_t H = (uint32_t)dit_heads;
        const uint32_t Dh = (uint32_t)dit_head_dim;
        const uint32_t Inter = (uint32_t)dit_inter;
        const int num_ref = ref_gh * ref_gw;
        const int num_img = grid_h * grid_w;
        const int cond_len = num_text + num_ref;
        const uint32_t L = (uint32_t)(cond_len + num_img);

        // 1. Load dit_io.bin, project static h_text and h_ref ONCE, then drop llm_cond_proj (saves 245 MiB!)
        id<MTLBuffer> hTextBuf = nil;
        id<MTLBuffer> hRefBuf = nil;
        id<MTLBuffer> smallIoBuf = nil;
        std::unordered_map<std::string, TensorRef> small_meta;
        std::vector<float> img_ind_0(D), img_ind_1(D), ref_ind_0(D), ref_ind_1(D);

        @autoreleasepool {
            std::string io_path = bundle_dir + "/" + dit_io_file;
            id<MTLBuffer> fullIo = load_file_to_mtlbuffer_nocache(dev, io_path);
            if (!fullIo) return false;

            // Copy indicator embeddings (2 x D FP16 -> FP32)
            const uint16_t* ei = (const uint16_t*)((const uint8_t*)fullIo.contents + dit_io_meta.at("embed_image_indicator.weight").offset);
            const uint16_t* ri = (const uint16_t*)((const uint8_t*)fullIo.contents + dit_io_meta.at("reference_latent_indicator.weight").offset);
            for (uint32_t d = 0; d < D; ++d) {
                img_ind_0[d] = fp16_to_f32(ei[d]);
                img_ind_1[d] = fp16_to_f32(ei[D + d]);
                ref_ind_0[d] = fp16_to_f32(ri[d]);
                ref_ind_1[d] = fp16_to_f32(ri[D + d]);
            }

            // Project h_text = llm_cond_proj(llm_cond_norm(llm_features)) + img_ind_0 + ref_ind_0
            // Note: llm_cond_proj is [4608, 53248] FP8 -> dequant buffer needs 4608*53248*2 = 468 MiB temporarily!
            {
                id<MTLBuffer> llmIn = [dev newBufferWithBytes:llm_fp16.data() length:llm_fp16.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> llmNormed = [dev newBufferWithLength:llm_fp16.size() * 2 options:MTLResourceStorageModePrivate];
                id<MTLBuffer> wTmp = [dev newBufferWithLength:(size_t)D * dit_llm_dim * 2 options:MTLResourceStorageModePrivate];
                hTextBuf = [dev newBufferWithLength:(size_t)num_text * D * 2 options:MTLResourceStorageModeShared];

                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_rmsnorm(mcb, llmIn, 0, fullIo, dit_io_meta.at("llm_cond_norm.weight").offset,
                               nil, 0, false, llmNormed, 0, (uint32_t)num_text, (uint32_t)dit_llm_dim, 1e-6f);
                encode_fp8_linear(mcb, (size_t)num_text, llmNormed, 0, fullIo, dit_io_meta, "llm_cond_proj",
                                  wTmp, hTextBuf, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];

                uint16_t* hp = (uint16_t*)hTextBuf.contents;
                for (int p = 0; p < num_text; ++p) {
                    for (uint32_t d = 0; d < D; ++d) {
                        hp[(size_t)p * D + d] = f32_to_bf16(bf16_to_f32(hp[(size_t)p * D + d]) + img_ind_0[d] + ref_ind_0[d]);
                    }
                }
            }

            // Project h_ref if img2img edit
            if (num_ref > 0) {
                id<MTLBuffer> refIn = [dev newBufferWithBytes:ref_fp16.data() length:ref_fp16.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> wTmp = [dev newBufferWithLength:(size_t)D * dit_ref_ch * 2 options:MTLResourceStorageModePrivate];
                hRefBuf = [dev newBufferWithLength:(size_t)num_ref * D * 2 options:MTLResourceStorageModeShared];
                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_fp8_linear(mcb, (size_t)num_ref, refIn, 0, fullIo, dit_io_meta, "ref_latent_proj",
                                  wTmp, hRefBuf, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];
                uint16_t* hp = (uint16_t*)hRefBuf.contents;
                for (int p = 0; p < num_ref; ++p) {
                    for (uint32_t d = 0; d < D; ++d) {
                        hp[(size_t)p * D + d] = f32_to_bf16(bf16_to_f32(hp[(size_t)p * D + d]) + img_ind_0[d] + ref_ind_1[d]);
                    }
                }
            }

            // Pack only the small per-step IO tensors (~45 MiB) so we can release 245 MiB llm_cond_proj!
            std::vector<uint8_t> compact;
            for (const auto& kv : dit_io_meta) {
                if (kv.first.rfind("llm_cond_", 0) == 0 || kv.first.rfind("ref_latent_", 0) == 0) continue;
                size_t off = (compact.size() + 255) & ~size_t(255);
                compact.resize(off + kv.second.bytes, 0);
                memcpy(compact.data() + off, (const uint8_t*)fullIo.contents + kv.second.offset, kv.second.bytes);
                TensorRef tr = kv.second;
                tr.offset = off;
                small_meta[kv.first] = tr;
            }
            smallIoBuf = [dev newBufferWithBytes:compact.data() length:compact.size() options:MTLResourceStorageModeShared];
        }

        // 2. Precompute exact FP32 3D Interleaved MRoPE cos/sin [L, 256]
        id<MTLBuffer> cosBuf = [dev newBufferWithLength:(size_t)L * Dh * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sinBuf = [dev newBufferWithLength:(size_t)L * Dh * 4 options:MTLResourceStorageModeShared];
        {
            std::vector<int32_t> pos3((size_t)L * 3, 0);
            for (int p = 0; p < num_text; ++p) {
                pos3[p*3+0] = p; pos3[p*3+1] = p; pos3[p*3+2] = p;
            }
            if (num_ref > 0) {
                int idx = num_text;
                for (int gh = 0; gh < ref_gh; ++gh) {
                    for (int gw = 0; gw < ref_gw; ++gw) {
                        pos3[idx*3+0] = num_text;
                        pos3[idx*3+1] = num_text + gh;
                        pos3[idx*3+2] = num_text + gw;
                        idx++;
                    }
                }
            }
            for (int gh = 0; gh < grid_h; ++gh) {
                for (int gw = 0; gw < grid_w; ++gw) {
                    int idx = cond_len + gh * grid_w + gw;
                    pos3[idx*3+0] = 65536;
                    pos3[idx*3+1] = 65536 + gh;
                    pos3[idx*3+2] = 65536 + gw;
                }
            }

            uint32_t halfD = Dh / 2; // 128
            std::vector<double> inv_freq(halfD);
            for (uint32_t i = 0; i < halfD; ++i) {
                inv_freq[i] = 1.0 / std::pow(dit_rope_theta, (double)(2 * i) / (double)Dh);
            }
            float* cPtr = (float*)cosBuf.contents;
            float* sPtr = (float*)sinBuf.contents;
            for (uint32_t p = 0; p < L; ++p) {
                double pt = (double)pos3[p*3+0], ph = (double)pos3[p*3+1], pw = (double)pos3[p*3+2];
                for (uint32_t i = 0; i < halfD; ++i) {
                    double coord = pt;
                    if (i < (uint32_t)(mrope_sec[1] * 3) && (i % 3u) == 1u) coord = ph;
                    else if (i < (uint32_t)(mrope_sec[2] * 3) && (i % 3u) == 2u) coord = pw;
                    double ang = coord * inv_freq[i];
                    float c = (float)std::cos(ang), s = (float)std::sin(ang);
                    cPtr[(size_t)p * Dh + i] = c; cPtr[(size_t)p * Dh + i + halfD] = c;
                    sPtr[(size_t)p * Dh + i] = s; sPtr[(size_t)p * Dh + i + halfD] = s;
                }
            }
        }

        // 3. Init noise z [num_img, 128] FP32
        std::mt19937_64 rng(params.seed);
        std::normal_distribution<float> norm01(0.0f, 1.0f);
        out_z.resize((size_t)num_img * dit_in_ch);
        for (float& v : out_z) v = norm01(rng);

        // Optional Flow-Matching Latent Region Masking (--mask: white=edit, black=lock reference pixels)
        std::vector<float> z_noise_init;
        std::vector<float> z_ref_clean;
        std::vector<float> mask_sub; // [num_img * 4] in [0..1] (8x8px latent sub-patch granularity)
        bool has_mask = false;
        if (!params.mask_image_path.empty() && !ref_fp16.empty() && ref_gh * 2 == grid_h && ref_gw * 2 == grid_w) {
            std::vector<float> mrgb;
            int mW = grid_w * 2, mH = grid_h * 2;
            if (load_rgb_image_resized(params.mask_image_path, mW, mH, mrgb)) {
                z_noise_init = out_z;
                z_ref_clean.assign((size_t)num_img * 128, 0.0f);
                for (int rh = 0; rh < ref_gh; ++rh) {
                    for (int rw = 0; rw < ref_gw; ++rw) {
                        size_t rtok = (size_t)rh * ref_gw + rw;
                        for (int ph = 0; ph < 4; ++ph) {
                            for (int pw = 0; pw < 4; ++pw) {
                                int oh = rh * 2 + (ph / 2), ow = rw * 2 + (pw / 2);
                                int oph = ph % 2, opw = pw % 2;
                                size_t otok = (size_t)oh * grid_w + ow;
                                for (int c = 0; c < 32; ++c) {
                                    float v = bf16_to_f32(ref_fp16[rtok * 512 + (ph * 4 + pw) * 32 + c]);
                                    z_ref_clean[otok * 128 + (oph * 2 + opw) * 32 + c] = v;
                                }
                            }
                        }
                    }
                }
                mask_sub.assign((size_t)num_img * 4, 0.0f);
                for (int gh = 0; gh < grid_h; ++gh) {
                    for (int gw = 0; gw < grid_w; ++gw) {
                        size_t tok = (size_t)gh * grid_w + gw;
                        for (int ph = 0; ph < 2; ++ph) {
                            for (int pw = 0; pw < 2; ++pw) {
                                int ly = gh * 2 + ph, lx = gw * 2 + pw;
                                size_t hw = (size_t)ly * mW + lx;
                                float r = (mrgb[0 * mH * mW + hw] + 1.0f) * 0.5f;
                                float g = (mrgb[1 * mH * mW + hw] + 1.0f) * 0.5f;
                                float b = (mrgb[2 * mH * mW + hw] + 1.0f) * 0.5f;
                                float lum = std::clamp((r + g + b) / 3.0f, 0.0f, 1.0f);
                                mask_sub[tok * 4 + ph * 2 + pw] = lum;
                            }
                        }
                    }
                }
                has_mask = true;
            }
        }

        // 4. Open dit_layers.bin with F_GLOBAL_NOCACHE + MTLIO + 2-layer ping-pong!
        std::string layers_path = bundle_dir + "/" + dit_layers_file;
        int lfd = open(layers_path.c_str(), O_RDONLY);
        if (lfd < 0) { perror("open dit_layers.bin"); return false; }
        fcntl(lfd, F_GLOBAL_NOCACHE, 1);
        NSError* err = nil;
        id<MTLIOFileHandle> ioFile = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:@(layers_path.c_str())] error:&err];
        if (!ioFile) { close(lfd); return false; }

        id<MTLBuffer> ping[2];
        ping[0] = [dev newBufferWithLength:dit_max_layer_bytes options:MTLResourceStorageModeShared];
        ping[1] = [dev newBufferWithLength:dit_max_layer_bytes options:MTLResourceStorageModeShared];

        // Single FP16 weight dequant buffer (max matrix = qkv [13824, 4608] = 121.5 MiB!)
        id<MTLBuffer> wScratch = [dev newBufferWithLength:(size_t)(3 * D) * D * 2 options:MTLResourceStorageModePrivate];

        // Activation workspace (reused across all 34 layers & 12 steps!)
        id<MTLBuffer> hBuf     = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> xNorm    = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> qkvBuf   = [dev newBufferWithLength:(size_t)L * (3 * D) * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Qbuf     = [dev newBufferWithLength:(size_t)H * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Kbuf     = [dev newBufferWithLength:(size_t)H * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> Vbuf     = [dev newBufferWithLength:(size_t)H * L * Dh * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> attnO    = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> projO    = [dev newBufferWithLength:(size_t)L * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> mlp1     = [dev newBufferWithLength:(size_t)L * Inter * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> mlp3     = [dev newBufferWithLength:(size_t)L * Inter * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> adalnIn  = [dev newBufferWithLength:(size_t)dit_adaln_dim * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> modRaw   = [dev newBufferWithLength:(size_t)4 * D * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> modAct   = [dev newBufferWithLength:(size_t)4 * D * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> zInBuf   = [dev newBufferWithLength:(size_t)num_img * dit_in_ch * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> imgEmb   = [dev newBufferWithLength:(size_t)num_img * D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> vOutBuf  = [dev newBufferWithLength:(size_t)num_img * dit_in_ch * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> tEmbIn   = [dev newBufferWithLength:(size_t)D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> tEmbMid  = [dev newBufferWithLength:(size_t)D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> tEmbOut  = [dev newBufferWithLength:(size_t)D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> finMod   = [dev newBufferWithLength:(size_t)D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> finScale = [dev newBufferWithLength:(size_t)D * 4 options:MTLResourceStorageModeShared];

        // Resolution-aware LogitNormal schedule mean
        double sched_mean = (double)params.mu + (double)params.alpha * std::log((double)(params.height * params.width) / (512.0 * 512.0));
        double total_layer_ms = 0.0;
        int computed_steps = 0;

        // 2nd-order TaylorSeer velocity history ring (3 x [num_img * 128] FP32 = ~1.5 MiB total!)
        std::vector<float> v_hist[3];
        float t_hist[3] = {0.0f, 0.0f, 0.0f};
        int hist_count = 0;
        std::vector<float> v_cur(out_z.size(), 0.0f);

        // Pre-compile Chunked Neural-Accelerator MatMul + FP16 Softmax SDPA (2.93x faster than built-in SDPA on M5, 1.24x on M3 Ultra!)
        const char* env_builtin_sdpa = getenv("UDIT_BUILTIN_SDPA");
        const bool use_builtin_sdpa = (env_builtin_sdpa && env_builtin_sdpa[0] == '1');
        auto build_sdpa_exe = [&](uint32_t Lq, uint32_t Lkv) -> MPSGraphExecutable* {
            MPSGraph* g = [MPSGraph new];
            NSArray<NSNumber*>* qSh  = @[@1, @(H), @(Lq), @(Dh)];
            NSArray<NSNumber*>* kvSh = @[@1, @(H), @(Lkv), @(Dh)];
            MPSGraphTensor* gQ = [g placeholderWithShape:qSh  dataType:MPSDataTypeBFloat16 name:@"Q"];
            MPSGraphTensor* gK = [g placeholderWithShape:kvSh dataType:MPSDataTypeBFloat16 name:@"K"];
            MPSGraphTensor* gV = [g placeholderWithShape:kvSh dataType:MPSDataTypeBFloat16 name:@"V"];
            const float sc = (float)(1.0 / std::sqrt((double)Dh));
            MPSGraphTensor* gO = nil;
            if (use_builtin_sdpa) {
                gO = [g scaledDotProductAttentionWithQueryTensor:gQ keyTensor:gK valueTensor:gV scale:sc name:@"sdpa"];
            } else {
                MPSGraphTensor* tKT = [g transposeTensor:gK dimension:2 withDimension:3 name:@"KT"];
                MPSGraphTensor* tSc = [g constantWithScalar:sc dataType:MPSDataTypeBFloat16];
                MPSGraphTensor* tQs = [g multiplicationWithPrimaryTensor:gQ secondaryTensor:tSc name:@"Qs"];
                const uint32_t BQ = 512u;
                NSMutableArray<MPSGraphTensor*>* chunks = [NSMutableArray new];
                for (uint32_t q0 = 0; q0 < Lq; q0 += BQ) {
                    uint32_t len = (q0 + BQ <= Lq) ? BQ : (Lq - q0);
                    MPSGraphTensor* qs = (q0 == 0 && len == Lq) ? tQs
                        : [g sliceTensor:tQs dimension:2 start:q0 length:len name:nil];
                    MPSGraphTensor* scores = [g matrixMultiplicationWithPrimaryTensor:qs secondaryTensor:tKT name:nil];
                    MPSGraphTensor* sF16   = [g castTensor:scores toType:MPSDataTypeFloat16 name:nil];
                    MPSGraphTensor* sm     = [g softMaxWithTensor:sF16 axis:3 name:nil];
                    MPSGraphTensor* probs  = [g castTensor:sm toType:MPSDataTypeBFloat16 name:nil];
                    MPSGraphTensor* oSlice = [g matrixMultiplicationWithPrimaryTensor:probs secondaryTensor:gV name:nil];
                    [chunks addObject:oSlice];
                }
                gO = (chunks.count == 1) ? chunks[0] : [g concatTensors:chunks dimension:2 name:@"cat"];
            }
            MPSGraphTensor* gOT = [g transposeTensor:gO dimension:1 withDimension:2 name:@"outT"];
            MPSGraphShapedType* qT  = [[MPSGraphShapedType alloc] initWithShape:qSh  dataType:MPSDataTypeBFloat16];
            MPSGraphShapedType* kvT = [[MPSGraphShapedType alloc] initWithShape:kvSh dataType:MPSDataTypeBFloat16];
            return [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:dev]
                                  feeds:@{gQ: qT, gK: kvT, gV: kvT}
                          targetTensors:@[gOT] targetOperations:nil compilationDescriptor:nil];
        };

        NSArray<NSNumber*>* qkvShape = @[@1, @(H), @(L), @(Dh)];
        NSArray<NSNumber*>* outShape = @[@1, @(L), @(H), @(Dh)];
        MPSGraphExecutable* sdpaExe = build_sdpa_exe(L, L);
        MPSGraphTensorData* dQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:Qbuf shape:qkvShape dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData* dK = [[MPSGraphTensorData alloc] initWithMTLBuffer:Kbuf shape:qkvShape dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData* dV = [[MPSGraphTensorData alloc] initWithMTLBuffer:Vbuf shape:qkvShape dataType:MPSDataTypeBFloat16];
        MPSGraphTensorData* dO = [[MPSGraphTensorData alloc] initWithMTLBuffer:attnO shape:outShape dataType:MPSDataTypeBFloat16];

        // Stage 2 Cond-KV Freeze: cache [H, cond_len, Dh] K/V per layer + cached-query SDPA [1, H, num_img, Dh] x [1, H, L, Dh]
        const bool use_freeze = (params.freeze_cond_period > 0 && cond_len > 0);
        std::vector<id<MTLBuffer>> kCondCache, vCondCache;
        MPSGraphExecutable* sdpaExeCached = nil;
        MPSGraphTensorData* dQCached = nil;
        MPSGraphTensorData* dOCached = nil;
        if (use_freeze) {
            kCondCache.resize(dit_layers);
            vCondCache.resize(dit_layers);
            size_t kvSliceBytes = (size_t)H * (size_t)cond_len * Dh * 2;
            for (int lay = 0; lay < dit_layers; ++lay) {
                kCondCache[lay] = [dev newBufferWithLength:kvSliceBytes options:MTLResourceStorageModePrivate];
                vCondCache[lay] = [dev newBufferWithLength:kvSliceBytes options:MTLResourceStorageModePrivate];
            }
            NSArray<NSNumber*>* qImgShape = @[@1, @(H), @(num_img), @(Dh)];
            NSArray<NSNumber*>* oImgShape = @[@1, @(num_img), @(H), @(Dh)];
            sdpaExeCached = build_sdpa_exe((uint32_t)num_img, L);
            dQCached = [[MPSGraphTensorData alloc] initWithMTLBuffer:Qbuf shape:qImgShape dataType:MPSDataTypeBFloat16];
            dOCached = [[MPSGraphTensorData alloc] initWithMTLBuffer:attnO shape:oImgShape dataType:MPSDataTypeBFloat16];
        }

        for (int step_idx = 0; step_idx < params.num_steps; ++step_idx) {
          @autoreleasepool {
            int i = params.num_steps - 1 - step_idx;
            double u_hi = (double)(i + 1) / (double)params.num_steps;
            double u_lo = (double)i / (double)params.num_steps;
            float t_val = logit_normal_schedule(u_hi, sched_mean, params.std_v);
            float s_val = logit_normal_schedule(u_lo, sched_mean, params.std_v);
            float delta = s_val - t_val;

            double tStep0 = now_sec();

            // Opt-in TaylorSeer 2nd-order velocity forecasting on alternating mid steps (3, 5, 7, 9 out of 0..11)
            bool skip_taylor = params.taylor_forecast && params.num_steps >= 8 && hist_count >= 3 &&
                               (step_idx >= 3 && step_idx <= params.num_steps - 2) && ((step_idx & 1) == 1);
            if (skip_taylor) {
                float t0 = t_hist[0], t1 = t_hist[1], t2 = t_hist[2];
                float dt21 = std::max(1e-5f, t2 - t1);
                float dt10 = std::max(1e-5f, t1 - t0);
                float dt20 = std::max(1e-5f, t2 - t0);
                float ht   = t_val - t2;
                float ht1  = t_val - t1;
                for (size_t k = 0; k < out_z.size(); ++k) {
                    float f0 = v_hist[0][k], f1 = v_hist[1][k], f2 = v_hist[2][k];
                    float d1_21 = (f2 - f1) / dt21;
                    float d1_10 = (f1 - f0) / dt10;
                    float d2    = (d1_21 - d1_10) / dt20;
                    float v_est = f2 + d1_21 * ht + d2 * ht * ht1;
                    out_z[k] += v_est * delta;
                }
                if (params.verbose) {
                    printf("  [Phase 2: DiT step %2d/%d] t=%.4f->%.4f | TAYLOR-FORECAST (0.0 ms, 0 SSD!) | fp=%.3f GiB\n",
                           step_idx + 1, params.num_steps, t_val, s_val, get_footprint_gib());
                    fflush(stdout);
                }
                continue;
            }
            computed_steps++;

            // A. Compute sinusoidal t_embedding(t_val) -> adaln_input [512]
            @autoreleasepool {
                double scaled = 1e4 * (double)t_val;
                uint32_t half = D / 2;
                double freq_mul = std::log(1e4) / (double)(half - 1);
                uint16_t* tp = (uint16_t*)tEmbIn.contents;
                for (uint32_t k = 0; k < half; ++k) {
                    double ang = scaled * std::exp(-(double)k * freq_mul);
                    tp[k]        = f32_to_bf16((float)std::sin(ang));
                    tp[k + half] = f32_to_bf16((float)std::cos(ang));
                }
                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_fp8_linear(mcb, 1, tEmbIn, 0, smallIoBuf, small_meta, "t_embedding.mlp_in", wScratch, tEmbMid, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];
                uint16_t* mp = (uint16_t*)tEmbMid.contents;
                for (uint32_t k = 0; k < D; ++k) {
                    float v = bf16_to_f32(mp[k]);
                    mp[k] = f32_to_bf16(v / (1.0f + std::exp(-v)));
                }
                mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_fp8_linear(mcb, 1, tEmbMid, 0, smallIoBuf, small_meta, "t_embedding.mlp_out", wScratch, tEmbOut, 0, true);
                encode_fp8_linear(mcb, 1, tEmbOut, 0, smallIoBuf, small_meta, "adaln_proj", wScratch, adalnIn, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];
                uint16_t* ap = (uint16_t*)adalnIn.contents;
                for (int k = 0; k < dit_adaln_dim; ++k) {
                    float v = bf16_to_f32(ap[k]);
                    ap[k] = f32_to_bf16(v / (1.0f + std::exp(-v)));
                }
            }

            // B. Pack h: full [L, D] on refresh steps, or ONLY [num_img, D] at offset 0 on cached-cond steps!
            const bool cond_cached_step = use_freeze && ((step_idx % params.freeze_cond_period) != 0);
            const uint32_t L_cur = cond_cached_step ? (uint32_t)num_img : L;
            @autoreleasepool {
                uint16_t* zp = (uint16_t*)zInBuf.contents;
                for (size_t k = 0; k < out_z.size(); ++k) zp[k] = f32_to_bf16(out_z[k]);
                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_fp8_linear(mcb, (size_t)num_img, zInBuf, 0, smallIoBuf, small_meta, "input_proj", wScratch, imgEmb, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];

                uint16_t* hp = (uint16_t*)hBuf.contents;
                const uint16_t* ip = (const uint16_t*)imgEmb.contents;
                uint16_t* dstImg = hp;
                if (!cond_cached_step) {
                    memcpy(hp, hTextBuf.contents, (size_t)num_text * D * 2);
                    if (num_ref > 0) {
                        memcpy(hp + (size_t)num_text * D, hRefBuf.contents, (size_t)num_ref * D * 2);
                    }
                    dstImg = hp + (size_t)cond_len * D;
                }
                for (int p = 0; p < num_img; ++p) {
                    for (uint32_t d = 0; d < D; ++d) {
                        dstImg[(size_t)p * D + d] = f32_to_bf16(bf16_to_f32(ip[(size_t)p * D + d]) + img_ind_1[d] + ref_ind_0[d]);
                    }
                }
            }

            // C. Preload layer 0 into ping[0], then run 34-layer sliding-window (max 2 in-flight!) MTLIO || Metal GPU pipeline
            @autoreleasepool {
                id<MTLIOCommandBuffer> iocb = [ioQ commandBuffer];
                [iocb loadBuffer:ping[0] offset:0 size:dit_layer_meta[0].bytes sourceHandle:ioFile sourceHandleOffset:dit_layer_meta[0].offset];
                [iocb commit]; [iocb waitUntilCompleted];
            }

            id<MTLSharedEvent> evIO  = [dev newSharedEvent];
            id<MTLSharedEvent> evGPU = [dev newSharedEvent];
            evIO.signaledValue = 0; evGPU.signaledValue = 0;
            id<MTLCommandBuffer> gpuRing[2] = {nil, nil};
            id<MTLIOCommandBuffer> ioRing[3] = {nil, nil, nil};

            double tLoop0 = now_sec();
            for (int lay = 0; lay < dit_layers; ++lay) {
                int cur = lay & 1, nxt = (lay + 1) & 1;
                const auto& tm = dit_layer_meta[lay].tensors;

                // Sliding 2-layer window: retire lay-2 before encoding lay so at most 2 MPSCommandBuffers
                // and their MPSHeaps ever coexist in RAM (prevents 10+ GiB queue accumulation on 16 GiB Macs!)
                if (gpuRing[cur]) {
                    [gpuRing[cur] waitUntilCompleted];
                    gpuRing[cur] = nil;
                    ioRing[(lay + 1) % 3] = nil;
                    if ((lay & 3) == 0) peak_fp = std::max(peak_fp, get_footprint_gib());
                }

                @autoreleasepool {
                    // Async NVMe read of layer L+1 into ping[nxt] as soon as GPU finished using ping[nxt]
                    if (lay + 1 < dit_layers) {
                        id<MTLIOCommandBuffer> iocb = [ioQ commandBuffer];
                        if (lay >= 1) [iocb waitForEvent:evGPU value:(uint64_t)lay];
                        [iocb loadBuffer:ping[nxt] offset:0 size:dit_layer_meta[lay + 1].bytes
                            sourceHandle:ioFile sourceHandleOffset:dit_layer_meta[lay + 1].offset];
                        [iocb signalEvent:evIO value:(uint64_t)(lay + 1)];
                        [iocb commit];
                        ioRing[(lay + 1) % 3] = iocb;
                    }

                    MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                    id<MTLCommandBuffer> cb = mcb;
                    if (lay >= 1) [cb encodeWaitForEvent:evIO value:(uint64_t)lay];

                    // 1. AdaLN modulation -> [scale_msa, gate_msa, scale_mlp, gate_mlp] in modAct [4*D] FP32
                    encode_fp8_linear(mcb, 1, adalnIn, 0, ping[cur], tm, "adaln_modulation", wScratch, modRaw, 0, false);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_adaln_act];
                        [enc setBuffer:modRaw offset:0 atIndex:0];
                        [enc setBuffer:ping[cur] offset:tm.at("adaln_modulation.bias").offset atIndex:1];
                        [enc setBuffer:modAct offset:0 atIndex:2];
                        [enc setBytes:&D length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }

                    // 2. Attention: norm1 * scale_msa -> qkv -> QK-RMSNorm + 3D MRoPE -> MPSGraph BF16 SDPA -> o
                    encode_rmsnorm(cb, hBuf, 0, ping[cur], tm.at("attention_norm1.weight").offset,
                                   modAct, 0, true, xNorm, 0, L_cur, D, dit_eps);
                    encode_fp8_linear(mcb, L_cur, xNorm, 0, ping[cur], tm, "attention.qkv", wScratch, qkvBuf, 0);
                    if (!cond_cached_step) {
                        {
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso_dit_qkv_mrope];
                            [enc setBuffer:qkvBuf offset:0 atIndex:0];
                            [enc setBuffer:ping[cur] offset:tm.at("attention.norm_q.weight").offset atIndex:1];
                            [enc setBuffer:ping[cur] offset:tm.at("attention.norm_k.weight").offset atIndex:2];
                            [enc setBuffer:cosBuf offset:0 atIndex:3];
                            [enc setBuffer:sinBuf offset:0 atIndex:4];
                            [enc setBuffer:Qbuf offset:0 atIndex:5];
                            [enc setBuffer:Kbuf offset:0 atIndex:6];
                            [enc setBuffer:Vbuf offset:0 atIndex:7];
                            [enc setBytes:&L length:4 atIndex:8];
                            [enc setBytes:&H length:4 atIndex:9];
                            [enc setBytes:&Dh length:4 atIndex:10];
                            [enc setBytes:&dit_eps length:4 atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(L, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding];
                        }
                        if (use_freeze) {
                            uint32_t cLen32 = (uint32_t)cond_len, restoreFlag = 0u;
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso_dit_kv_cache_io];
                            [enc setBuffer:Kbuf offset:0 atIndex:0];
                            [enc setBuffer:Vbuf offset:0 atIndex:1];
                            [enc setBuffer:kCondCache[lay] offset:0 atIndex:2];
                            [enc setBuffer:vCondCache[lay] offset:0 atIndex:3];
                            [enc setBytes:&cLen32 length:4 atIndex:4];
                            [enc setBytes:&L length:4 atIndex:5];
                            [enc setBytes:&H length:4 atIndex:6];
                            [enc setBytes:&Dh length:4 atIndex:7];
                            [enc setBytes:&restoreFlag length:4 atIndex:8];
                            [enc dispatchThreads:MTLSizeMake(Dh, cLen32, H) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [enc endEncoding];
                        }
                        [sdpaExe encodeToCommandBuffer:mcb inputsArray:@[dQ, dK, dV] resultsArray:@[dO] executionDescriptor:nil];
                    } else {
                        uint32_t cLen32 = (uint32_t)cond_len, restoreFlag = 1u;
                        {
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso_dit_kv_cache_io];
                            [enc setBuffer:Kbuf offset:0 atIndex:0];
                            [enc setBuffer:Vbuf offset:0 atIndex:1];
                            [enc setBuffer:kCondCache[lay] offset:0 atIndex:2];
                            [enc setBuffer:vCondCache[lay] offset:0 atIndex:3];
                            [enc setBytes:&cLen32 length:4 atIndex:4];
                            [enc setBytes:&L length:4 atIndex:5];
                            [enc setBytes:&H length:4 atIndex:6];
                            [enc setBytes:&Dh length:4 atIndex:7];
                            [enc setBytes:&restoreFlag length:4 atIndex:8];
                            [enc dispatchThreads:MTLSizeMake(Dh, cLen32, H) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [enc endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso_dit_qkv_mrope_off];
                            [enc setBuffer:qkvBuf offset:0 atIndex:0];
                            [enc setBuffer:ping[cur] offset:tm.at("attention.norm_q.weight").offset atIndex:1];
                            [enc setBuffer:ping[cur] offset:tm.at("attention.norm_k.weight").offset atIndex:2];
                            [enc setBuffer:cosBuf offset:0 atIndex:3];
                            [enc setBuffer:sinBuf offset:0 atIndex:4];
                            [enc setBuffer:Qbuf offset:0 atIndex:5];
                            [enc setBuffer:Kbuf offset:0 atIndex:6];
                            [enc setBuffer:Vbuf offset:0 atIndex:7];
                            [enc setBytes:&L_cur length:4 atIndex:8];
                            [enc setBytes:&L length:4 atIndex:9];
                            [enc setBytes:&cLen32 length:4 atIndex:10];
                            [enc setBytes:&H length:4 atIndex:11];
                            [enc setBytes:&Dh length:4 atIndex:12];
                            [enc setBytes:&dit_eps length:4 atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake(L_cur, H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc endEncoding];
                        }
                        [sdpaExeCached encodeToCommandBuffer:mcb inputsArray:@[dQCached, dK, dV] resultsArray:@[dOCached] executionDescriptor:nil];
                    }
                    encode_fp8_linear(mcb, L_cur, attnO, 0, ping[cur], tm, "attention.o", wScratch, projO, 0);

                    // 3. Fused attention_norm2 gated add + ffn_norm1 modulated RMSNorm -> SwiGLU FFN
                    encode_rmsnorm_gated_add_and_norm(cb, hBuf, projO, ping[cur],
                                                      tm.at("attention_norm2.weight").offset,
                                                      modAct, (size_t)D * 4,
                                                      tm.at("ffn_norm1.weight").offset,
                                                      (size_t)2 * D * 4,
                                                      xNorm, L_cur, D, dit_eps);
                    encode_fp8_linear(mcb, L_cur, xNorm, 0, ping[cur], tm, "feed_forward.w1", wScratch, mlp1, 0);
                    encode_fp8_linear(mcb, L_cur, xNorm, 0, ping[cur], tm, "feed_forward.w3", wScratch, mlp3, 0);
                    {
                        uint32_t tot = L_cur * Inter;
                        uint32_t tot4 = (tot + 3u) >> 2;
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_silu_mul];
                        [enc setBuffer:mlp1 offset:0 atIndex:0];
                        [enc setBuffer:mlp3 offset:0 atIndex:1];
                        [enc setBuffer:mlp1 offset:0 atIndex:2];
                        [enc setBytes:&tot length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(tot4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_fp8_linear(mcb, L_cur, mlp1, 0, ping[cur], tm, "feed_forward.w2", wScratch, projO, 0);
                    encode_rmsnorm_gated_add(cb, hBuf, projO, ping[cur], tm.at("ffn_norm2.weight").offset,
                                             modAct, (size_t)3 * D * 4, L_cur, D, dit_eps);

                    [cb encodeSignalEvent:evGPU value:(uint64_t)(lay + 1)];
                    [mcb commit];
                    gpuRing[cur] = cb;
                }
            }
            for (int s = 0; s < 3; ++s) { if (ioRing[s])  { [ioRing[s] waitUntilCompleted];  ioRing[s] = nil; } }
            for (int s = 0; s < 2; ++s) { if (gpuRing[s]) { [gpuRing[s] waitUntilCompleted]; gpuRing[s] = nil; } }
            double loopMs = (now_sec() - tLoop0) * 1000.0;
            total_layer_ms += loopMs / (double)dit_layers;

            // D. FinalLayer on output image tokens (offset 0 if cond_cached_step, else cond_len * D * 2)
            {
                uint16_t* ap = (uint16_t*)adalnIn.contents;
                for (int k = 0; k < dit_adaln_dim; ++k) {
                    float v = bf16_to_f32(ap[k]);
                    ap[k] = f32_to_bf16(v / (1.0f + std::exp(-v)));
                }
                MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                encode_fp8_linear(mcb, 1, adalnIn, 0, smallIoBuf, small_meta, "final_layer.adaln_modulation", wScratch, finMod, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];
                const uint16_t* mp = (const uint16_t*)finMod.contents;
                float* sp = (float*)finScale.contents;
                for (uint32_t d = 0; d < D; ++d) sp[d] = 1.0f + bf16_to_f32(mp[d]);

                mcb = [MPSCommandBuffer commandBufferFromCommandQueue:cmdQ];
                float ln_eps = 1e-6f;
                uint32_t ni = (uint32_t)num_img;
                size_t imgByteOff = cond_cached_step ? 0 : (size_t)cond_len * D * 2;
                id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
                [enc setComputePipelineState:pso_layernorm_mod];
                [enc setBuffer:hBuf offset:imgByteOff atIndex:0];
                [enc setBuffer:finScale offset:0 atIndex:1];
                [enc setBuffer:xNorm offset:0 atIndex:2];
                [enc setBytes:&D length:4 atIndex:3];
                [enc setBytes:&ln_eps length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ni, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                encode_fp8_linear(mcb, (size_t)num_img, xNorm, 0, smallIoBuf, small_meta, "final_layer.linear",
                                  wScratch, vOutBuf, 0, true);
                [mcb commit]; [mcb waitUntilCompleted];

                const uint16_t* vp = (const uint16_t*)vOutBuf.contents;
                for (size_t k = 0; k < out_z.size(); ++k) {
                    float vf = bf16_to_f32(vp[k]);
                    v_cur[k] = vf;
                    out_z[k] += vf * delta;
                }
                // Apply Flow-Matching Latent Region Mask: lock unmasked patches to exact forward-noised reference trajectory
                if (has_mask) {
                    float one_m_s = std::max(0.0f, 1.0f - s_val);
                    for (int tok = 0; tok < num_img; ++tok) {
                        for (int sp = 0; sp < 4; ++sp) {
                            float m = mask_sub[(size_t)tok * 4 + sp];
                            if (m >= 0.999f) continue;
                            float inv_m = 1.0f - m;
                            size_t base = (size_t)tok * 128 + (size_t)sp * 32;
                            for (int c = 0; c < 32; ++c) {
                                size_t idx = base + c;
                                float z_ref_s = one_m_s * z_noise_init[idx] + s_val * z_ref_clean[idx];
                                out_z[idx] = m * out_z[idx] + inv_m * z_ref_s;
                            }
                        }
                    }
                }
                // Push (t_val, v_cur) into 3-slot Taylor history
                if (hist_count < 3) {
                    v_hist[hist_count] = v_cur;
                    t_hist[hist_count] = t_val;
                    hist_count++;
                } else {
                    v_hist[0].swap(v_hist[1]); t_hist[0] = t_hist[1];
                    v_hist[1].swap(v_hist[2]); t_hist[1] = t_hist[2];
                    v_hist[2] = v_cur;         t_hist[2] = t_val;
                }
            }

            // Instant 0-RAM (0.4ms) live latent preview updated after every step
            if (!params.live_preview_path.empty()) {
                std::vector<float> z_prev(out_z.size());
                float rem = std::max(0.0f, 1.0f - s_val);
                for (size_t k = 0; k < out_z.size(); ++k) z_prev[k] = out_z[k] + v_cur[k] * rem;
                write_live_latent_preview(z_prev, grid_h, grid_w, params.live_preview_path);
            }

            // Optional full-VAE progressive clean-image preview at steps 4 & 8: x0_est = z + (1 - s_val) * v
            if (!params.preview_dir.empty() && (step_idx == 3 || step_idx == 7)) {
                std::vector<float> z_prev(out_z.size());
                float rem = std::max(0.0f, 1.0f - s_val);
                for (size_t k = 0; k < out_z.size(); ++k) z_prev[k] = out_z[k] + v_cur[k] * rem;
                char pbuf[512];
                snprintf(pbuf, sizeof(pbuf), "%s/step_%02d.png", params.preview_dir.c_str(), step_idx + 1);
                @autoreleasepool {
                    run_vae_decode_png(z_prev, grid_h, grid_w, pbuf, peak_fp, false);
                }
            }

            double fp = get_footprint_gib();
            peak_fp = std::max(peak_fp, fp);
            double stepSec = now_sec() - tStep0;
            if (params.json_events) {
                printf("@@UDIT_EVENT {\"phase\":\"dit\",\"step\":%d,\"total_steps\":%d,\"ms_per_layer\":%.2f,\"step_sec\":%.3f,\"fp_gib\":%.3f,\"thermal\":\"%s\",\"cond_cached\":%s}\n",
                       step_idx + 1, params.num_steps, loopMs / dit_layers, stepSec, fp, thermal_str().c_str(),
                       cond_cached_step ? "true" : "false");
                fflush(stdout);
            }
            if (params.verbose) {
                printf("  [Phase 2: DiT step %2d/%d] t=%.4f->%.4f | %.1f ms/layer | step=%.2fs%s | fp=%.3f GiB | thermal=%s\n",
                       step_idx + 1, params.num_steps, t_val, s_val, loopMs / dit_layers,
                       stepSec, cond_cached_step ? " (cond-KV)" : "", fp, thermal_str().c_str());
                fflush(stdout);
            }
          } // @autoreleasepool per step
        }

        bf16_gemm_cache.clear();
        dit_ms_per_layer = (computed_steps > 0) ? (total_layer_ms / (double)computed_steps) : 0.0;
        close(lfd);
        return true;
    }
};

// =============================================================================
// Public UditEngine API
// =============================================================================
UditEngine::UditEngine() : impl_(new Impl()) {}
UditEngine::~UditEngine() { delete impl_; }

bool UditEngine::load_bundle(const std::string& bundle_dir, const std::string& metal_shader_path) {
    @autoreleasepool {
        impl_->bundle_dir = bundle_dir;
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) { fprintf(stderr, "No Metal device\n"); return false; }
        impl_->cmdQ = [impl_->dev newCommandQueue];

        NSError* err = nil;
        MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        impl_->ioQ = [impl_->dev newIOCommandQueueWithDescriptor:ioDesc error:&err];
        if (!impl_->ioQ) { fprintf(stderr, "MTLIO err: %s\n", err.localizedDescription.UTF8String); return false; }

        // Compile Metal 3.1+ shader library (native bfloat16!)
        NSString* src = [NSString stringWithContentsOfFile:@(metal_shader_path.c_str()) encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "Cannot read shader %s\n", metal_shader_path.c_str()); return false; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", err.localizedDescription.UTF8String); return false; }

        auto mkPso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) { fprintf(stderr, "Missing Metal fn %s\n", name.UTF8String); return nil; }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [impl_->dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) fprintf(stderr, "PSO err %s: %s\n", name.UTF8String, perr.localizedDescription.UTF8String);
            return pso;
        };

        impl_->pso_dequant_fp8                 = mkPso(@"dequant_fp8_to_bf16");
        impl_->pso_dequant_fp8_scalar          = mkPso(@"dequant_fp8_to_bf16_scalar");
        impl_->pso_dequant_fp8_trans           = mkPso(@"dequant_fp8_to_bf16_transposed");
        impl_->pso_rmsnorm_mod                 = mkPso(@"rmsnorm_mod_bf16");
        impl_->pso_rmsnorm_gated_add           = mkPso(@"rmsnorm_gated_add_bf16");
        impl_->pso_rmsnorm_gated_add_and_norm  = mkPso(@"rmsnorm_gated_add_and_norm_bf16");
        impl_->pso_layernorm_mod               = mkPso(@"layernorm_mod_bf16");
        impl_->pso_add_inplace                 = mkPso(@"add_inplace_bf16");
        impl_->pso_silu_mul                    = mkPso(@"silu_mul_bf16");
        impl_->pso_add_bias                    = mkPso(@"add_bias_bf16");
        impl_->pso_adaln_act                   = mkPso(@"adaln_split_act");
        impl_->pso_dit_qkv_mrope               = mkPso(@"dit_qkv_norm_mrope");
        impl_->pso_dit_qkv_mrope_off           = mkPso(@"dit_qkv_norm_mrope_offset");
        impl_->pso_dit_kv_cache_io             = mkPso(@"dit_kv_cache_io");
        impl_->pso_qwen3_qk_rope               = mkPso(@"qwen3_qk_norm_rope");
        impl_->pso_flash_causal_128            = mkPso(@"flash_attn_causal_gqa_d128");
        impl_->pso_vae_gn                      = mkPso(@"vae_groupnorm_f32");
        impl_->pso_f32_to_f16                  = mkPso(@"f32_to_f16_buf");
        impl_->pso_vae_im2col                  = mkPso(@"vae_im2col_strip_f32");
        impl_->pso_vae_im2col_f16              = mkPso(@"vae_im2col_strip_f16");
        impl_->pso_vae_scatter                 = mkPso(@"vae_scatter_strip_f32");
        impl_->pso_vae_scatter_f16             = mkPso(@"vae_scatter_strip_f16_to_f32");
        impl_->pso_vae_up2x                    = mkPso(@"vae_upsample_2x_f32");
        impl_->pso_vae_attn                    = mkPso(@"vae_mid_attn_f32");
        impl_->pso_vae_crop                    = mkPso(@"vae_crop_f32");
        const char* env_fp16 = getenv("UDIT_VAE_FP16");
        impl_->vae_use_fp16_conv = (env_fp16 && env_fp16[0] == '1');

        // Load manifest.json
        std::string mpath = bundle_dir + "/manifest.json";
        NSData* mdata = [NSData dataWithContentsOfFile:@(mpath.c_str())];
        if (!mdata) { fprintf(stderr, "Cannot read %s\n", mpath.c_str()); return false; }
        NSDictionary* m = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
        if (!m || err) { fprintf(stderr, "Bad manifest JSON\n"); return false; }

        // Parse Text Encoder
        NSDictionary* te = m[@"text_encoder"];
        if (!te) { fprintf(stderr, "Manifest missing text_encoder\n"); return false; }
        NSDictionary* tcfg = te[@"config"];
        impl_->txt_layers   = [tcfg[@"num_hidden_layers"] intValue];
        impl_->txt_dim      = [tcfg[@"hidden_size"] intValue];
        impl_->txt_heads    = [tcfg[@"num_attention_heads"] intValue];
        impl_->txt_kv_heads = [tcfg[@"num_key_value_heads"] intValue];
        impl_->txt_head_dim = [tcfg[@"head_dim"] intValue];
        impl_->txt_inter    = [tcfg[@"intermediate_size"] intValue];
        impl_->txt_eps      = [tcfg[@"rms_norm_eps"] floatValue];
        impl_->txt_embed_file  = [te[@"embed_file"] UTF8String];
        impl_->txt_layers_file = [te[@"layers_file"] UTF8String];
        impl_->txt_max_layer_bytes = [te[@"max_layer_bytes"] unsignedLongLongValue];
        impl_->txt_tap_layers.clear();
        for (NSNumber* n in te[@"activation_layers"]) impl_->txt_tap_layers.push_back([n intValue]);
        impl_->txt_layer_meta.clear();
        for (NSDictionary* ld in te[@"layers"]) {
            LayerMeta lm;
            lm.index  = [ld[@"index"] intValue];
            lm.offset = [ld[@"offset"] unsignedLongLongValue];
            lm.bytes  = [ld[@"bytes"] unsignedLongLongValue];
            NSDictionary* ts = ld[@"tensors"];
            for (NSString* k in ts) lm.tensors[k.UTF8String] = parse_tref(ts[k]);
            impl_->txt_layer_meta.push_back(std::move(lm));
        }

        // Parse DiT
        NSDictionary* dit = m[@"dit"];
        if (!dit) { fprintf(stderr, "Manifest missing dit\n"); return false; }
        NSDictionary* dcfg = dit[@"config"];
        impl_->dit_layers    = [dcfg[@"num_layers"] intValue];
        impl_->dit_heads     = [dcfg[@"num_attention_heads"] intValue];
        impl_->dit_head_dim  = [dcfg[@"attention_head_dim"] intValue];
        impl_->dit_dim       = impl_->dit_heads * impl_->dit_head_dim;
        impl_->dit_inter     = [dcfg[@"intermediate_size"] intValue];
        impl_->dit_adaln_dim = [dcfg[@"adaln_dim"] intValue];
        impl_->dit_in_ch     = [dcfg[@"in_channels"] intValue];
        impl_->dit_ref_ch    = [dcfg[@"ref_in_channels"] intValue];
        impl_->dit_llm_dim   = [dcfg[@"llm_features_dim"] intValue];
        impl_->dit_eps       = [dcfg[@"norm_eps"] floatValue];
        impl_->dit_rope_theta = [dcfg[@"rope_theta"] doubleValue];
        NSArray* msec = dcfg[@"mrope_section"];
        if (msec.count == 3) {
            for (int i = 0; i < 3; ++i) impl_->mrope_sec[i] = [msec[i] intValue];
        }
        impl_->dit_io_file   = [dit[@"io_file"] UTF8String];
        impl_->dit_io_bytes  = [dit[@"io_bytes"] unsignedLongLongValue];
        impl_->dit_layers_file = [dit[@"layers_file"] UTF8String];
        impl_->dit_max_layer_bytes = [dit[@"max_layer_bytes"] unsignedLongLongValue];
        impl_->dit_io_meta.clear();
        NSDictionary* iots = dit[@"io_tensors"];
        for (NSString* k in iots) impl_->dit_io_meta[k.UTF8String] = parse_tref(iots[k]);
        impl_->dit_layer_meta.clear();
        for (NSDictionary* ld in dit[@"layers"]) {
            LayerMeta lm;
            lm.index  = [ld[@"index"] intValue];
            lm.offset = [ld[@"offset"] unsignedLongLongValue];
            lm.bytes  = [ld[@"bytes"] unsignedLongLongValue];
            NSDictionary* ts = ld[@"tensors"];
            for (NSString* k in ts) lm.tensors[k.UTF8String] = parse_tref(ts[k]);
            impl_->dit_layer_meta.push_back(std::move(lm));
        }

        // Parse VAE
        NSDictionary* vae = m[@"vae"];
        if (!vae) { fprintf(stderr, "Manifest missing vae\n"); return false; }
        impl_->vae_file  = [vae[@"file"] UTF8String];
        impl_->vae_bytes = [vae[@"bytes"] unsignedLongLongValue];
        impl_->vae_meta.clear();
        NSDictionary* vts = vae[@"tensors"];
        for (NSString* k in vts) impl_->vae_meta[k.UTF8String] = parse_tref(vts[k]);

        // Load tokenizer
        if (!impl_->tokenizer.load(bundle_dir + "/tokenizer.json")) {
            fprintf(stderr, "Failed to load tokenizer.json\n");
            return false;
        }
        return true;
    }
}

bool UditEngine::generate(const UditGenParams& params, UditGenStats* stats_out) {
    @autoreleasepool {
        double tAll0 = now_sec();
        uint64_t sw0 = get_swapouts();
        double peak_fp = get_footprint_gib();
        UditGenStats st;

        bool is_edit = !params.ref_image_path.empty();
        // Snap dimensions cleanly: multiple of 32 when editing so ref_grid*2 == img_grid (masking always aligns!)
        int eff_w = is_edit ? std::max(32, (params.width / 32) * 32)  : std::max(16, (params.width / 16) * 16);
        int eff_h = is_edit ? std::max(32, (params.height / 32) * 32) : std::max(16, (params.height / 16) * 16);
        std::string formatted = "<|im_start|>user\n" + params.prompt + "<|im_end|>\n";
        if (!is_edit) formatted += "<|im_start|>assistant\n";
        std::vector<int32_t> tok_ids = impl_->tokenizer.encode(formatted);
        st.num_text_tokens = (int)tok_ids.size();

        int grid_h = eff_h / 16;
        int grid_w = eff_w / 16;
        st.num_img_tokens = grid_h * grid_w;

        if (params.verbose) {
            printf("Undertow-DiT | %s | %dx%d (%d img + %d text tokens) | steps=%d | seed=%llu\n",
                   is_edit ? "EDIT" : "T2I", eff_w, eff_h, st.num_img_tokens,
                   st.num_text_tokens, params.num_steps, (unsigned long long)params.seed);
        }

        // Phase 1: Text Encoder (streamed 2L ping-pong, immediately freed after!)
        if (params.json_events) {
            printf("@@UDIT_EVENT {\"phase\":\"text\",\"status\":\"start\",\"tokens\":%d}\n", st.num_text_tokens);
            fflush(stdout);
        }
        std::vector<uint16_t> llm_fp16;
        {
            double t0 = now_sec();
            @autoreleasepool {
                if (!impl_->run_text_encoder(tok_ids, llm_fp16, peak_fp, params.verbose)) return false;
            }
            st.text_encode_sec = now_sec() - t0;
        }

        // Phase 1.5: Reference Image Encode (optional img2img, immediately freed after!)
        std::vector<uint16_t> ref_fp16;
        int ref_gh = 0, ref_gw = 0;
        if (is_edit) {
            if (params.json_events) {
                printf("@@UDIT_EVENT {\"phase\":\"ref\",\"status\":\"start\"}\n");
                fflush(stdout);
            }
            double t0 = now_sec();
            int snap_w = std::max(32, (params.width / 32) * 32);
            int snap_h = std::max(32, (params.height / 32) * 32);
            @autoreleasepool {
                if (!impl_->run_vae_encode_ref(params.ref_image_path, snap_w, snap_h, ref_fp16, ref_gh, ref_gw, peak_fp))
                    return false;
            }
            st.num_ref_tokens = ref_gh * ref_gw;
            st.ref_encode_sec = now_sec() - t0;
        }

        // Phase 2: 34-Layer Single-Stream DiT (2L ping-pong MTLIO || Metal GPU, immediately freed after!)
        std::vector<float> z_out;
        {
            double t0 = now_sec();
            @autoreleasepool {
                if (!impl_->run_dit_loop(params, llm_fp16, st.num_text_tokens, ref_fp16, ref_gh, ref_gw,
                                         grid_h, grid_w, z_out, st.dit_ms_per_layer, peak_fp))
                    return false;
            }
            llm_fp16.clear(); llm_fp16.shrink_to_fit();
            ref_fp16.clear(); ref_fp16.shrink_to_fit();
            st.dit_total_sec = now_sec() - t0;
        }

        // Phase 3: Flux2 KL VAE Decoder -> PNG
        if (params.json_events) {
            printf("@@UDIT_EVENT {\"phase\":\"vae\",\"status\":\"start\",\"fp_gib\":%.3f}\n", get_footprint_gib());
            fflush(stdout);
        }
        {
            double t0 = now_sec();
            @autoreleasepool {
                if (!impl_->run_vae_decode_png(z_out, grid_h, grid_w, params.out_image_path, peak_fp, params.verbose))
                    return false;
            }
            st.vae_decode_sec = now_sec() - t0;
        }

        st.total_sec = now_sec() - tAll0;
        st.peak_footprint_gib = peak_fp;
        st.swapouts_delta = get_swapouts() - sw0;
        st.thermal_end = thermal_str();

        if (params.json_events) {
            printf("@@UDIT_EVENT {\"phase\":\"done\",\"total_sec\":%.3f,\"text_sec\":%.3f,\"ref_sec\":%.3f,\"dit_sec\":%.3f,\"ms_per_layer\":%.2f,\"vae_sec\":%.3f,\"peak_fp_gib\":%.3f,\"swapouts\":%llu,\"thermal\":\"%s\"}\n",
                   st.total_sec, st.text_encode_sec, st.ref_encode_sec, st.dit_total_sec,
                   st.dit_ms_per_layer, st.vae_decode_sec, st.peak_footprint_gib,
                   (unsigned long long)st.swapouts_delta, st.thermal_end.c_str());
            fflush(stdout);
        }

        if (params.verbose) {
            printf("DONE %.2fs (text=%.2fs ref=%.2fs dit=%.2fs [%.1f ms/L] vae=%.2fs) | peak_fp=%.3f GiB | swapouts=%llu | thermal=%s\n",
                   st.total_sec, st.text_encode_sec, st.ref_encode_sec, st.dit_total_sec,
                   st.dit_ms_per_layer, st.vae_decode_sec, st.peak_footprint_gib,
                   (unsigned long long)st.swapouts_delta, st.thermal_end.c_str());
        }
        if (stats_out) *stats_out = st;
        return true;
    }
}

bool UditEngine::vae_roundtrip(const std::string& bundle_dir, const std::string& metal_shader_path,
                               const std::string& in_png, const std::string& out_png, int W, int H) {
    @autoreleasepool {
        impl_->bundle_dir = bundle_dir;
        impl_->dev = MTLCreateSystemDefaultDevice();
        impl_->cmdQ = [impl_->dev newCommandQueue];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(metal_shader_path.c_str()) encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        auto mkPso = [&](NSString* n) { return [impl_->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:n] error:&err]; };
        impl_->pso_vae_gn      = mkPso(@"vae_groupnorm_f32");
        impl_->pso_vae_im2col  = mkPso(@"vae_im2col_strip_f32");
        impl_->pso_vae_scatter = mkPso(@"vae_scatter_strip_f32");
        impl_->pso_vae_up2x    = mkPso(@"vae_upsample_2x_f32");
        impl_->pso_vae_attn    = mkPso(@"vae_mid_attn_f32");
        impl_->pso_vae_crop    = mkPso(@"vae_crop_f32");

        NSData* mdata = [NSData dataWithContentsOfFile:@((bundle_dir + "/manifest.json").c_str())];
        NSDictionary* m = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
        NSDictionary* vae = m[@"vae"];
        impl_->vae_file = [vae[@"file"] UTF8String];
        impl_->vae_bytes = [vae[@"bytes"] unsignedLongLongValue];
        impl_->vae_meta.clear();
        for (NSString* k in vae[@"tensors"]) impl_->vae_meta[k.UTF8String] = parse_tref(vae[@"tensors"][k]);

        double peak_fp = 0.0;
        std::vector<uint16_t> ref_fp16;
        int rgh = 0, rgw = 0;
        if (!impl_->run_vae_encode_ref(in_png, W, H, ref_fp16, rgh, rgw, peak_fp)) return false;

        // Convert 4x4 ref patches [rgh*rgw, 512] -> 2x2 output patches [2*rgh * 2*rgw, 128]
        int gh = rgh * 2, gw = rgw * 2;
        std::vector<float> z_tokens((size_t)gh * gw * 128, 0.0f);
        for (int rh = 0; rh < rgh; ++rh) {
            for (int rw = 0; rw < rgw; ++rw) {
                size_t rtok = (size_t)rh * rgw + rw;
                for (int ph = 0; ph < 4; ++ph) {
                    for (int pw = 0; pw < 4; ++pw) {
                        int oh = rh * 2 + (ph / 2), ow = rw * 2 + (pw / 2);
                        int oph = ph % 2, opw = pw % 2;
                        size_t otok = (size_t)oh * gw + ow;
                        for (int c = 0; c < 32; ++c) {
                            float v = bf16_to_f32(ref_fp16[rtok * 512 + (ph * 4 + pw) * 32 + c]);
                            z_tokens[otok * 128 + (oph * 2 + opw) * 32 + c] = v;
                        }
                    }
                }
            }
        }
        bool ok = impl_->run_vae_decode_png(z_tokens, gh, gw, out_png, peak_fp, true);
        if (const char* dump = getenv("UDIT_DUMP_LATENT")) {
            int lH = gh * 2, lW = gw * 2;
            std::vector<float> lat((size_t)lH * lW * 32, 0.0f);
            for (int y = 0; y < gh; ++y)
                for (int x = 0; x < gw; ++x)
                    for (int ph = 0; ph < 2; ++ph)
                        for (int pw = 0; pw < 2; ++pw)
                            for (int c = 0; c < 32; ++c) {
                                int ch = (ph * 2 + pw) * 32 + c;
                                float v = z_tokens[((size_t)y * gw + x) * 128 + ch] * kLatentScale[ch] + kLatentShift[ch];
                                lat[(((size_t)(y * 2 + ph) * lW) + (x * 2 + pw)) * 32 + c] = v;
                            }
            if (FILE* f = fopen(dump, "wb")) { fwrite(lat.data(), 4, lat.size(), f); fclose(f); }
        }
        printf("VAE ROUNDTRIP %s -> %s (%dx%d) peak_fp=%.3f GiB\n", in_png.c_str(), out_png.c_str(), W, H, peak_fp);
        return ok;
    }
}
