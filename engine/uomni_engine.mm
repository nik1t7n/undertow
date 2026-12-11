// uomni engine: Qwen3-Omni-30B-A3B speech-to-speech on bare Metal 3 (see uomni_engine.h for the data flow).
//
// The AuT encoder, CodePredictor and Code2Wav bodies come from the Stage 0 prototypes that were checked
// node by node against MLX on real weights; the MoE decoder generalizes the Stage 0 Talker to the Thinker
// (48L, 32Q/4KV, top-8, no shared expert). Decisions and measurements: docs/decisions.md (D17).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#include "uomni_engine.h"
#include "q4mob_tokenizer.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <mach/mach.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace uomni {

double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

double footprint_mib() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (double)info.phys_footprint / (1024.0 * 1024.0);
    return 0.0;
}

namespace {

struct Tensor {
    size_t offset = 0, nbytes = 0;
    std::string dtype;
    std::vector<uint32_t> shape;
};

// One resident .bin file of the bundle in a shared Metal buffer, plus its tensor table from manifest.json.
struct Slab {
    id<MTLBuffer> buf = nil;
    std::unordered_map<std::string, Tensor> tensors;
    const Tensor& get(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { fprintf(stderr, "uomni: missing tensor %s\n", k.c_str()); exit(1); }
        return it->second;
    }
};

struct Ctx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    // Every engine allocation lives in one residency set attached to the queue. Without it, buffers a phase did
    // not touch for a while (the 16 GiB expert pool during a long Talker run) lose GPU residency and each later
    // command buffer that names them pays to restore it: measured +5 ms per prefill layer, 2.3 -> 5.3 ms/token (D19).
    id<MTLResidencySet> rs = nil;
    bool rs_dirty = false;
    std::vector<std::pair<void*, size_t>> maps;  // file-backed slabs: their RAM is counted by mincore, not phys_footprint
    double mapped_resident_mib() const {
        size_t pg = (size_t)getpagesize(), n = 0;
        for (auto& [p, len] : maps) {
            std::vector<char> v(len / pg);
            if (mincore(p, len, v.data()) == 0)
                for (char x : v) n += (x & MINCORE_INCORE) ? 1 : 0;
        }
        return n * (double)pg / (1024.0 * 1024.0);
    }
    // One queue per stage (Thinker, Talker + CodePredictor, Code2Wav): their command buffers run concurrently on the
    // GPU and a wait on one stage never includes another stage's work (D19).
    std::vector<id<MTLCommandQueue>> queues;
    id<MTLCommandQueue> queue() {
        id<MTLCommandQueue> nq = [dev newCommandQueue];
        if (rs) [nq addResidencySet:rs];
        queues.push_back(nq);
        return nq;
    }
    id<MTLBuffer> buf(size_t n, MTLResourceOptions o) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n, 16) options:o];
        if (!b) return nil;
        if (!rs) {
            MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
            d.label = @"uomni";
            NSError* e = nil;
            rs = [dev newResidencySetWithDescriptor:d error:&e];
            if (rs) {
                [q addResidencySet:rs];
                for (id<MTLCommandQueue> x : queues) [x addResidencySet:rs];
            }
        }
        if (rs) { [rs addAllocation:b]; rs_dirty = true; }
        return b;
    }
    void drop(id<MTLBuffer> b) { if (rs && b) { [rs removeAllocation:b]; rs_dirty = true; } }
    void sync_residency() {
        if (rs && rs_dirty) { [rs commit]; [rs requestResidency]; rs_dirty = false; }
    }
    id<MTLComputePipelineState> pso(const char* fn) {
        id<MTLFunction> f = [lib newFunctionWithName:@(fn)];
        if (!f) { fprintf(stderr, "uomni: missing kernel %s\n", fn); exit(1); }
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) { fprintf(stderr, "uomni: PSO %s: %s\n", fn, e.localizedDescription.UTF8String); exit(1); }
        return p;
    }
};

// mapped: the file is mmap'd and wrapped zero-copy, its pages stay file-backed and clean, so the OS keeps them while
// RAM is free and drops them under pressure (re-read from SSD on next use) instead of the engine holding a private
// copy. Used for weights that run rarely (the audio encoder once per question) or are only read at load (D19).
bool load_slab(Ctx& c, const std::string& dir, NSDictionary* slabs, const char* name, Slab& out, std::string& err,
               bool mapped = false) {
    NSDictionary* s = slabs[@(name)];
    if (!s) { err = std::string("manifest has no slab ") + name; return false; }
    for (NSString* k in s[@"tensors"]) {
        NSDictionary* info = s[@"tensors"][k];
        Tensor t;
        t.offset = [info[@"offset"] unsignedLongLongValue];
        t.nbytes = [info[@"nbytes"] unsignedLongLongValue];
        t.dtype = [info[@"dtype"] UTF8String];
        for (NSNumber* n in info[@"shape"]) t.shape.push_back([n unsignedIntValue]);
        out.tensors[k.UTF8String] = t;
    }
    std::string path = dir + "/" + [s[@"file"] UTF8String];
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    off_t size = lseek(fd, 0, SEEK_END);
    if (mapped) {
        size_t pg = (size_t)getpagesize(), len = ((size_t)size + pg - 1) / pg * pg;
        void* p = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) { err = "mmap failed " + path; return false; }
        c.maps.push_back({p, len});
        out.buf = [c.dev newBufferWithBytesNoCopy:p length:len options:MTLResourceStorageModeShared
                                      deallocator:^(void* q, NSUInteger n) { munmap(q, n); }];
        if (!out.buf) { err = "cannot wrap " + path; return false; }
        return true;
    }
    out.buf = c.buf((size_t)size, MTLResourceStorageModeShared);
    size_t done = 0;
    while (done < (size_t)size) {
        ssize_t r = pread(fd, (char*)out.buf.contents + done, std::min<size_t>(64u << 20, size - done), (off_t)done);
        if (r <= 0) { close(fd); err = "short read " + path; return false; }
        done += (size_t)r;
    }
    close(fd);
    return true;
}

// MLX affine Q4 / Q8 row (group 64, BF16 scales/biases) -> FP32. w: K * bits / 32 words, s/b: K/64 values.
void dequant_q4_row(const uint32_t* w, const uint16_t* s, const uint16_t* b, uint32_t K, float* out, uint32_t bits = 4) {
    auto bf = [](uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; memcpy(&f, &u, 4); return f; };
    const uint32_t vpw = 32 / bits, mask = (1u << bits) - 1u;
    for (uint32_t g = 0; g < K / 64; ++g) {
        float sc = bf(s[g]), bi = bf(b[g]);
        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t k = g * 64 + i;
            out[k] = float((w[k / vpw] >> (bits * (k % vpw))) & mask) * sc + bi;
        }
    }
}

int32_t argmax(const float* x, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return int32_t(best);
}

// Temperature / top-k / top-p draw over logits, in the order HF applies them (temperature, top-k, top-p). One pass keeps
// the k largest logits in a small sorted array (k <= 64), so a 152K vocabulary costs ~0.1 ms per token.
static int32_t sample_logits(const float* x, size_t n, float temp, uint32_t top_k, float top_p, std::mt19937_64& rng) {
    if (temp <= 0.0f || top_k == 1) return argmax(x, n);
    uint32_t k = std::min<uint32_t>(top_k ? top_k : 64, 64);
    float val[64];
    int32_t idx[64];
    uint32_t m = 0;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        if (m == k && v <= val[k - 1]) continue;
        uint32_t j = m < k ? m++ : k - 1;
        while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; --j; }
        val[j] = v;
        idx[j] = int32_t(i);
    }
    double p[64], sum = 0;
    for (uint32_t j = 0; j < m; ++j) sum += p[j] = std::exp(double(val[j] - val[0]) / temp);
    uint32_t keep = m;
    double cum = 0;
    for (uint32_t j = 0; j < m; ++j) {
        cum += p[j] / sum;
        if (cum >= top_p) { keep = j + 1; break; }
    }
    double tot = 0;
    for (uint32_t j = 0; j < keep; ++j) tot += p[j];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    for (uint32_t j = 0; j < keep; ++j) if ((r -= p[j]) <= 0) return idx[j];
    return idx[keep - 1];
}


// Exact Slaney Mel filterbank matching HuggingFace WhisperFeatureExtractor (16kHz, n_fft=400, 128 mels)
static std::vector<float> build_slaney_mel_filters(int n_fft = 400, int n_mels = 128, double sr = 16000.0) {
    int n_freqs = n_fft / 2 + 1; // 201
    auto hz_to_mel = [](double hz) {
        double f_min = 0.0, f_sp = 200.0 / 3.0;
        double min_log_hz = 1000.0;
        double min_log_mel = (min_log_hz - f_min) / f_sp;
        double logstep = std::log(6.4) / 27.0;
        return (hz >= min_log_hz) ? (min_log_mel + std::log(hz / min_log_hz) / logstep) : ((hz - f_min) / f_sp);
    };
    auto mel_to_hz = [](double mel) {
        double f_min = 0.0, f_sp = 200.0 / 3.0;
        double min_log_hz = 1000.0;
        double min_log_mel = (min_log_hz - f_min) / f_sp;
        double logstep = std::log(6.4) / 27.0;
        return (mel >= min_log_mel) ? (min_log_hz * std::exp(logstep * (mel - min_log_mel))) : (f_min + f_sp * mel);
    };
    double m_min = hz_to_mel(0.0);
    double m_max = hz_to_mel(sr / 2.0);
    std::vector<double> f_pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i)
        f_pts[i] = mel_to_hz(m_min + (m_max - m_min) * i / (n_mels + 1));
    std::vector<double> fft_freqs(n_freqs);
    for (int i = 0; i < n_freqs; ++i) fft_freqs[i] = (sr / 2.0) * i / (n_freqs - 1);

    std::vector<float> filters(n_freqs * n_mels, 0.0f); // [201, 128]
    for (int m = 0; m < n_mels; ++m) {
        double f_left = f_pts[m], f_center = f_pts[m + 1], f_right = f_pts[m + 2];
        double enorm = 2.0 / (f_right - f_left);
        for (int f = 0; f < n_freqs; ++f) {
            double down = (fft_freqs[f] - f_left) / (f_center - f_left);
            double up   = (f_right - fft_freqs[f]) / (f_right - f_center);
            double w = std::max(0.0, std::min(down, up)) * enorm;
            filters[f * n_mels + m] = (float)w;
        }
    }
    return filters;
}

// Pure C++ Whisper 128-Mel Spectrogram (exact match to HuggingFace WhisperFeatureExtractor!)
// Input: 16kHz float32 PCM -> Output: [128, T_mel] float32
static std::vector<float> compute_whisper_mel_128(const std::vector<float>& wav, uint32_t& out_T_mel) {
    const int n_fft = 400, hop = 160, n_mels = 128, n_freqs = 201;
    const int pad = n_fft / 2; // 200
    // Reflect pad
    std::vector<float> padded(wav.size() + 2 * pad);
    for (int i = 0; i < pad; ++i) padded[i] = wav[std::min((int)wav.size() - 1, pad - i)];
    memcpy(padded.data() + pad, wav.data(), wav.size() * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        int idx = (int)wav.size() - 2 - i;
        padded[pad + wav.size() + i] = wav[std::max(0, idx)];
    }
    // Periodic Hann window (n_fft=400)
    std::vector<float> win(n_fft);
    for (int i = 0; i < n_fft; ++i)
        win[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / (float)n_fft));

    int n_frames_full = 1 + (int)(padded.size() - n_fft) / hop;
    int T_mel = std::max(1, n_frames_full - 1); // Whisper drops the last frame (stft[:, :-1])
    out_T_mel = (uint32_t)T_mel;

    // Precompute DFT trig tables (400-point real DFT -> 201 bins via cblas_sgemm -> <0.3ms!)
    std::vector<float> cos_tab(n_freqs * n_fft), sin_tab(n_freqs * n_fft);
    for (int k = 0; k < n_freqs; ++k) {
        for (int n = 0; n < n_fft; ++n) {
            double ang = -2.0 * M_PI * k * n / n_fft;
            cos_tab[k * n_fft + n] = (float)std::cos(ang);
            sin_tab[k * n_fft + n] = (float)std::sin(ang);
        }
    }
    // Framed windowed matrix [T_mel, 400]
    std::vector<float> frames((size_t)T_mel * n_fft);
    for (int t = 0; t < T_mel; ++t) {
        const float* src = padded.data() + t * hop;
        float* dst = frames.data() + (size_t)t * n_fft;
        vDSP_vmul(src, 1, win.data(), 1, dst, 1, n_fft);
    }
    // Re = frames @ cos_tab^T, Im = frames @ sin_tab^T -> [T_mel, 201] via Apple AMX BLAS!
    std::vector<float> re((size_t)T_mel * n_freqs), im((size_t)T_mel * n_freqs);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T_mel, n_freqs, n_fft, 1.0f, frames.data(), n_fft, cos_tab.data(), n_fft, 0.0f, re.data(), n_freqs);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T_mel, n_freqs, n_fft, 1.0f, frames.data(), n_fft, sin_tab.data(), n_fft, 0.0f, im.data(), n_freqs);

    // Power spectrum = re^2 + im^2
    std::vector<float> mag2((size_t)T_mel * n_freqs);
    for (size_t i = 0; i < mag2.size(); ++i) mag2[i] = re[i] * re[i] + im[i] * im[i];

    // Mel projection: [T_mel, 201] @ [201, 128] -> [T_mel, 128]
    auto filters = build_slaney_mel_filters(n_fft, n_mels, 16000.0);
    std::vector<float> mel_tm((size_t)T_mel * n_mels);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T_mel, n_mels, n_freqs, 1.0f, mag2.data(), n_freqs, filters.data(), n_mels, 0.0f, mel_tm.data(), n_mels);

    // log10, dynamic range clamp (max - 8.0), normalize (x + 4) / 4, transpose to [128, T_mel]
    float max_log = -1e30f;
    for (float& v : mel_tm) {
        v = std::log10(std::max(v, 1e-10f));
        if (v > max_log) max_log = v;
    }
    std::vector<float> mel_out((size_t)n_mels * T_mel);
    for (int t = 0; t < T_mel; ++t) {
        for (int m = 0; m < n_mels; ++m) {
            float v = std::max(mel_tm[(size_t)t * n_mels + m], max_log - 8.0f);
            mel_out[(size_t)m * T_mel + t] = (v + 4.0f) * 0.25f;
        }
    }
    return mel_out;
}


struct AuTEngine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> cmdQ;
    id<MTLLibrary> lib;
    id<MTLBuffer> slab; // Phase-aliased: load aut.bin (1.21 GiB), run, then release!
    std::unordered_map<std::string, Tensor> tensors;
    id<MTLComputePipelineState> pUnpack, pIm2Col, pBiasGelu, pAddBias, pRearrange, pLN, pAttn, pAdd;
    id<MTLBuffer> scratchW; // 40 MiB (largest single weight in FP32: 5120*1280*4 = 26.2 MiB)

    bool init(Ctx& c, const Slab& s) {
        dev = c.dev; cmdQ = c.q; lib = c.lib; slab = s.buf; tensors = s.tensors;
        pUnpack    = c.pso("aut_unpack_bf16");
        pIm2Col    = c.pso("aut_im2col_3x3_s2");
        pBiasGelu  = c.pso("aut_bias_gelu");
        pAddBias   = c.pso("aut_add_bias");
        pRearrange = c.pso("aut_rearrange_conv_out");
        pLN        = c.pso("aut_layer_norm");
        pAttn      = c.pso("aut_window_attn");
        pAdd       = c.pso("aut_add_inplace");
        scratchW = [dev newBufferWithLength:48ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        return true;
    }

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "Missing AuT tensor: %s\n", name.c_str()); exit(1); }
        return it->second;
    }

    void encode_gemm(id<MTLCommandBuffer> cb, id<MTLBuffer> A, uint32_t M, uint32_t K,
                     id<MTLBuffer> B, uint32_t N, id<MTLBuffer> C) {
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N columns:K rowBytes:K * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 4 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:0 descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B offset:0 descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C offset:0 descriptor:dC];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES
                                                                           resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }

    void encode_linear_bf16(id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t M,
                            const std::string& pfx, id<MTLBuffer> y, bool has_bias, bool apply_gelu = false) {
        const auto& w = get(pfx + ".weight");
        uint32_t N = w.shape[0], K = w.shape[1];
        uint32_t elems = N * K;
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pUnpack];
            [enc setBuffer:slab offset:w.offset atIndex:0];
            [enc setBuffer:scratchW offset:0 atIndex:1];
            [enc setBytes:&elems length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        encode_gemm(cb, x, M, K, scratchW, N, y);
        if (has_bias) {
            const auto& bi = get(pfx + ".bias");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(apply_gelu ? pBiasGelu : pAddBias)];
            [enc setBuffer:y offset:0 atIndex:0];
            [enc setBuffer:slab offset:bi.offset atIndex:1];
            [enc setBytes:&M length:4 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }

    static uint32_t feat_out_len(uint32_t L) {
        uint32_t rem = L % 100;
        if (rem == 0) return (L / 100) * 13;
        uint32_t f1 = (rem - 1) / 2 + 1;
        uint32_t f2 = (f1 - 1) / 2 + 1;
        uint32_t f3 = (f2 - 1) / 2 + 1;
        return (L / 100) * 13 + f3;
    }

    // Encode mel [128, T_mel] -> [T_audio, 2048]
    std::vector<float> encode_mel(const std::vector<float>& mel_128xT, uint32_t T_mel, uint32_t& out_T_audio) {
        @autoreleasepool {
            const uint32_t n_win_step = 100; // n_window * 2
            uint32_t num_chunks = (T_mel + n_win_step - 1) / n_win_step;
            uint32_t max_chunk_len = (num_chunks > 1) ? n_win_step : T_mel;
            // Build NHWC padded_feature [B=num_chunks, H=128, W=max_chunk_len, C=1]
            std::vector<float> feat((size_t)num_chunks * 128 * max_chunk_len, 0.0f);
            std::vector<uint32_t> chunk_lens(num_chunks, n_win_step);
            uint32_t rem = T_mel % n_win_step;
            if (rem != 0) chunk_lens[num_chunks - 1] = rem;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                uint32_t t_start = c * n_win_step;
                uint32_t clen = chunk_lens[c];
                for (uint32_t m = 0; m < 128; ++m) {
                    memcpy(&feat[((size_t)c * 128 + m) * max_chunk_len],
                           &mel_128xT[(size_t)m * T_mel + t_start], clen * sizeof(float));
                }
            }

            uint32_t H0 = 128, W0 = max_chunk_len;
            uint32_t H1 = (H0 + 1) / 2, W1 = (W0 + 1) / 2; // 64, 50
            uint32_t H2 = (H1 + 1) / 2, W2 = (W1 + 1) / 2; // 32, 25
            uint32_t H3 = (H2 + 1) / 2, W3 = (W2 + 1) / 2; // 16, 13

            id<MTLBuffer> bIn = [dev newBufferWithBytes:feat.data() length:feat.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC1 = [dev newBufferWithLength:(size_t)num_chunks * H1 * W1 * 480 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bC2 = [dev newBufferWithLength:(size_t)num_chunks * H2 * W2 * 480 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bC3 = [dev newBufferWithLength:(size_t)num_chunks * H3 * W3 * 480 * 4 options:MTLResourceStorageModePrivate];
            size_t max_col = std::max({(size_t)num_chunks * H1 * W1 * 9, (size_t)num_chunks * H2 * W2 * 9 * 480, (size_t)num_chunks * H3 * W3 * 9 * 480}) * 4;
            id<MTLBuffer> bCol = [dev newBufferWithLength:max_col options:MTLResourceStorageModePrivate];

            auto run_conv2d = [&](id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t Hi, uint32_t Wi, uint32_t Ci,
                                  uint32_t Ho, uint32_t Wo, uint32_t Co, const std::string& pfx, id<MTLBuffer> y) {
                uint32_t rows = num_chunks * Ho * Wo;
                uint32_t col_w = 9 * Ci;
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pIm2Col];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:bCol offset:0 atIndex:1];
                    [enc setBytes:&num_chunks length:4 atIndex:2];
                    [enc setBytes:&Hi length:4 atIndex:3];
                    [enc setBytes:&Wi length:4 atIndex:4];
                    [enc setBytes:&Ci length:4 atIndex:5];
                    [enc setBytes:&Ho length:4 atIndex:6];
                    [enc setBytes:&Wo length:4 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(col_w, rows, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
                const auto& w = get(pfx + ".weight");
                uint32_t welems = Co * col_w;
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pUnpack];
                    [enc setBuffer:slab offset:w.offset atIndex:0];
                    [enc setBuffer:scratchW offset:0 atIndex:1];
                    [enc setBytes:&welems length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(welems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encode_gemm(cb, bCol, rows, col_w, scratchW, Co, y);
                const auto& bi = get(pfx + ".bias");
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pBiasGelu];
                    [enc setBuffer:y offset:0 atIndex:0];
                    [enc setBuffer:slab offset:bi.offset atIndex:1];
                    [enc setBytes:&rows length:4 atIndex:2];
                    [enc setBytes:&Co length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(Co, rows, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
            };

            id<MTLBuffer> bFlat = [dev newBufferWithLength:(size_t)num_chunks * W3 * 7680 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bEmbAll = [dev newBufferWithLength:(size_t)num_chunks * W3 * 1280 * 4 options:MTLResourceStorageModeShared];
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                run_conv2d(cb, bIn, H0, W0, 1,   H1, W1, 480, "conv2d1", bC1);
                run_conv2d(cb, bC1, H1, W1, 480, H2, W2, 480, "conv2d2", bC2);
                run_conv2d(cb, bC2, H2, W2, 480, H3, W3, 480, "conv2d3", bC3);
                {
                    uint32_t C = 480;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pRearrange];
                    [enc setBuffer:bC3 offset:0 atIndex:0];
                    [enc setBuffer:bFlat offset:0 atIndex:1];
                    [enc setBytes:&num_chunks length:4 atIndex:2];
                    [enc setBytes:&H3 length:4 atIndex:3];
                    [enc setBytes:&W3 length:4 atIndex:4];
                    [enc setBytes:&C length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(C * H3, num_chunks * W3, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                }
                encode_linear_bf16(cb, bFlat, num_chunks * W3, "conv_out", bEmbAll, false, false);
                [cb commit];
                [cb waitUntilCompleted];
            }

            // Add SinusoidsPositionEmbedding(W3, 1280) and gather valid indices on CPU (tiny, < 0.05 ms!)
            std::vector<float> pos_emb(W3 * 1280);
            double log_inc = std::log(10000.0) / (640 - 1);
            for (uint32_t t = 0; t < W3; ++t) {
                for (uint32_t i = 0; i < 640; ++i) {
                    double ang = (double)t * std::exp(-log_inc * i);
                    pos_emb[t * 1280 + i]       = (float)std::sin(ang);
                    pos_emb[t * 1280 + 640 + i] = (float)std::cos(ang);
                }
            }
            const float* embAllPtr = (const float*)bEmbAll.contents;
            std::vector<float> h_valid;
            uint32_t T_audio = 0;
            for (uint32_t c = 0; c < num_chunks; ++c) {
                uint32_t valid_w = feat_out_len(chunk_lens[c]);
                for (uint32_t w = 0; w < valid_w; ++w) {
                    const float* src_row = embAllPtr + ((size_t)c * W3 + w) * 1280;
                    const float* pe_row  = pos_emb.data() + (size_t)w * 1280;
                    size_t off = h_valid.size();
                    h_valid.resize(off + 1280);
                    for (uint32_t d = 0; d < 1280; ++d) h_valid[off + d] = src_row[d] + pe_row[d];
                    T_audio++;
                }
            }
            out_T_audio = T_audio;

            // --- 32 Transformer Encoder Layers (d=1280, H=20, Dh=64, ffn=5120, win_sz = W3 * 8 = 104) ---
            uint32_t D = 1280, H = 20, Dh = 64, win_sz = W3 * 8;
            float eps = 1e-5f;
            id<MTLBuffer> bH    = [dev newBufferWithBytes:h_valid.data() length:h_valid.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNorm = [dev newBufferWithLength:(size_t)T_audio * D * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bQ    = [dev newBufferWithLength:(size_t)T_audio * D * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bK    = [dev newBufferWithLength:(size_t)T_audio * D * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bV    = [dev newBufferWithLength:(size_t)T_audio * D * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bO    = [dev newBufferWithLength:(size_t)T_audio * D * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bFFN  = [dev newBufferWithLength:(size_t)T_audio * 5120 * 4 options:MTLResourceStorageModePrivate];

            for (int l = 0; l < 32; ++l) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                    std::string lp = "layers." + std::to_string(l);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pLN];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:slab offset:get(lp + ".self_attn_layer_norm.weight").offset atIndex:1];
                        [enc setBuffer:slab offset:get(lp + ".self_attn_layer_norm.bias").offset atIndex:2];
                        [enc setBuffer:bNorm offset:0 atIndex:3];
                        [enc setBytes:&D length:4 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T_audio, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_bf16(cb, bNorm, T_audio, lp + ".self_attn.q_proj", bQ, true);
                    encode_linear_bf16(cb, bNorm, T_audio, lp + ".self_attn.k_proj", bK, true);
                    encode_linear_bf16(cb, bNorm, T_audio, lp + ".self_attn.v_proj", bV, true);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAttn];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bK offset:0 atIndex:1];
                        [enc setBuffer:bV offset:0 atIndex:2];
                        [enc setBuffer:bO offset:0 atIndex:3];
                        [enc setBytes:&T_audio length:4 atIndex:4];
                        [enc setBytes:&H length:4 atIndex:5];
                        [enc setBytes:&Dh length:4 atIndex:6];
                        [enc setBytes:&win_sz length:4 atIndex:7];
                        [enc dispatchThreads:MTLSizeMake(H, T_audio, 1) threadsPerThreadgroup:MTLSizeMake(20, 4, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_bf16(cb, bO, T_audio, lp + ".self_attn.out_proj", bNorm, true);
                    {
                        uint32_t N = T_audio * D;
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAdd];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:bNorm offset:0 atIndex:1];
                        [enc setBytes:&N length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    // FFN
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pLN];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:slab offset:get(lp + ".final_layer_norm.weight").offset atIndex:1];
                        [enc setBuffer:slab offset:get(lp + ".final_layer_norm.bias").offset atIndex:2];
                        [enc setBuffer:bNorm offset:0 atIndex:3];
                        [enc setBytes:&D length:4 atIndex:4];
                        [enc setBytes:&eps length:4 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(T_audio, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_bf16(cb, bNorm, T_audio, lp + ".fc1", bFFN, true, true);
                    encode_linear_bf16(cb, bFFN, T_audio, lp + ".fc2", bNorm, true, false);
                    {
                        uint32_t N = T_audio * D;
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAdd];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:bNorm offset:0 atIndex:1];
                        [enc setBytes:&N length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    [cb commit];
                }
            }

            // Final ln_post -> proj1 + GELU -> proj2 [T_audio, 2048]
            id<MTLBuffer> bOut = [dev newBufferWithLength:(size_t)T_audio * 2048 * 4 options:MTLResourceStorageModeShared];
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pLN];
                    [enc setBuffer:bH offset:0 atIndex:0];
                    [enc setBuffer:slab offset:get("ln_post.weight").offset atIndex:1];
                    [enc setBuffer:slab offset:get("ln_post.bias").offset atIndex:2];
                    [enc setBuffer:bNorm offset:0 atIndex:3];
                    [enc setBytes:&D length:4 atIndex:4];
                    [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(T_audio, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encode_linear_bf16(cb, bNorm, T_audio, "proj1", bQ, true, true);
                encode_linear_bf16(cb, bQ, T_audio, "proj2", bOut, true, false);
                [cb commit];
                [cb waitUntilCompleted];
            }
            return std::vector<float>((float*)bOut.contents, (float*)bOut.contents + (size_t)T_audio * 2048);
        }
    }
};


// Mirrors GemmP in uomni_kernels.metal
struct GemmParams {
    uint32_t M, K, N, grouped, x_div;
    uint64_t stride;
    uint32_t wo, so, bo;
};
// Mirrors PickP in uomni_kernels.metal
struct PickParams {
    uint32_t V, N;
    int32_t eos;
    uint32_t suppress_from, greedy;
    float temp;
    uint32_t top_k;
    float top_p, rep;
    uint32_t use_counts, seed, counter, out_index;
};

struct CodePredictorEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;
    id<MTLBuffer> slab = nil;
    std::unordered_map<std::string, Tensor> tensors;

    id<MTLComputePipelineState> pRMS, pMatvec, pQKRopeKV, pAttn, pAdd, pSiluMul, pArgmax, pEmbedAcc, pRmsQKV, pRmsGateUp, pMV,
        pAttnRows;
    struct LW { size_t in_norm, post_norm, q_norm, k_norm, q, k, v, o, gate, up, down; };
    LW lw[5];
    size_t head[15], emb[15], final_norm = 0;
    // Q8 copies (D19): qkv stacked [4096,1024], o, gate|up stacked [6144,1024], down, 15 heads. {weights, scales}.
    bool q8 = false;
    id<MTLBuffer> bQ8 = nil;
    id<MTLComputePipelineState> pMVq8, pGateUpQ8, pRopeAttn;
    struct Q8M { size_t w, s; };
    struct Q8L { Q8M qkv, o, gu, down; };
    Q8L ql[5];
    Q8M qhead[15];
    id<MTLBuffer> bQKV = nil;  // q | k | v outputs of the stacked Q8 projection

    // Tiny reusable scratch & 16-pos KV cache (all < 2 MiB total!)
    id<MTLBuffer> bX, bNorm, bQ, bK, bV, bO, bGate, bUp, bLogits, bOutCodes, bSumEmb;
    id<MTLBuffer> kCache[5], vCache[5];

    const Tensor& get(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { fprintf(stderr, "Missing tensor: %s\n", k.c_str()); exit(1); }
        return it->second;
    }

    // BF16 [rows, K] matrices (stacked in order) -> int8 + half scale per 32 inputs, symmetric round-to-nearest.
    Q8M pack_q8(std::vector<size_t> offs, std::vector<uint32_t> rows, uint32_t K, uint8_t* base, size_t& at) {
        uint32_t M = 0;
        for (auto r : rows) M += r;
        Q8M m;
        m.w = at;
        at = (at + (size_t)M * K + 255) & ~(size_t)255;
        m.s = at;
        at = (at + (size_t)M * (K / 32) * 2 + 255) & ~(size_t)255;
        if (!base) return m;
        std::vector<std::pair<const uint16_t*, uint32_t>> src;  // per output row: BF16 row pointer
        const uint8_t* sb = (const uint8_t*)slab.contents;
        int8_t* W = (int8_t*)(base + m.w);
        __fp16* S = (__fp16*)(base + m.s);
        std::vector<const uint16_t*> rowp;
        rowp.reserve(M);
        for (size_t j = 0; j < offs.size(); ++j)
            for (uint32_t r = 0; r < rows[j]; ++r) rowp.push_back((const uint16_t*)(sb + offs[j]) + (size_t)r * K);
        dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const uint16_t* in = rowp[r];
            for (uint32_t g = 0; g < K / 32; ++g) {
                float v[32], mx = 0;
                for (int i = 0; i < 32; ++i) {
                    uint32_t u = (uint32_t)in[g * 32 + i] << 16;
                    memcpy(&v[i], &u, 4);
                    mx = std::max(mx, std::fabs(v[i]));
                }
                __fp16 sc = (__fp16)(mx / 127.0f);
                float scf = (float)sc;
                float inv = scf > 0 ? 1.0f / scf : 0.0f;
                S[r * (K / 32) + g] = sc;
                for (int i = 0; i < 32; ++i)
                    W[r * K + g * 32 + i] = (int8_t)std::max(-127.0f, std::min(127.0f, std::nearbyint(v[i] * inv)));
            }
        });
        return m;
    }

    void build_q8(Ctx& c) {
        for (int pass = 0; pass < 2; ++pass) {
            uint8_t* base = pass ? (uint8_t*)bQ8.contents : nullptr;
            size_t at = 0;
            for (int l = 0; l < 5; ++l) {
                const LW& w = lw[l];
                ql[l].qkv = pack_q8({w.q, w.k, w.v}, {2048, 1024, 1024}, 1024, base, at);
                ql[l].o = pack_q8({w.o}, {1024}, 2048, base, at);
                ql[l].gu = pack_q8({w.gate, w.up}, {3072, 3072}, 1024, base, at);
                ql[l].down = pack_q8({w.down}, {1024}, 3072, base, at);
            }
            for (int i = 0; i < 15; ++i) qhead[i] = pack_q8({head[i]}, {2048}, 1024, base, at);
            if (!pass) bQ8 = c.buf(at, MTLResourceStorageModeShared);
        }
        bQKV = c.buf(4096 * 4, MTLResourceStorageModePrivate);
        c.sync_residency();
    }

    bool init(Ctx& c, const Slab& s, bool use_q8) {
        dev = c.dev; cmdQ = c.q; slab = s.buf; tensors = s.tensors;
        pRMS      = c.pso("cp_rmsnorm_f32");
        pMatvec   = c.pso("cp_bf16_matvec_f32");
        pQKRopeKV = c.pso("cp_qknorm_rope_kv");
        pAttn     = c.pso("cp_gqa_attn_f32");
        pAdd      = c.pso("cp_add_inplace_f32");
        pSiluMul  = c.pso("cp_silu_mul_f32");
        pArgmax   = c.pso("cp_argmax_f32");
        pEmbedAcc = c.pso("cp_embed_and_accum_bf16");
        pRmsQKV   = c.pso("cp_rms_qkv_bf16");
        pRmsGateUp = c.pso("cp_rms_gate_up_bf16");
        pMV       = c.pso("cp_matvec_bf16");
        pAttnRows = c.pso("tk_attn_rows_f32");
        pRopeAttn = c.pso("tk_rope_attn");
        for (int l = 0; l < 5; ++l) {
            std::string lp = "code_predictor.model.layers." + std::to_string(l);
            lw[l] = {get(lp + ".input_layernorm.weight").offset, get(lp + ".post_attention_layernorm.weight").offset,
                     get(lp + ".self_attn.q_norm.weight").offset, get(lp + ".self_attn.k_norm.weight").offset,
                     get(lp + ".self_attn.q_proj.weight").offset, get(lp + ".self_attn.k_proj.weight").offset,
                     get(lp + ".self_attn.v_proj.weight").offset, get(lp + ".self_attn.o_proj.weight").offset,
                     get(lp + ".mlp.gate_proj.weight").offset, get(lp + ".mlp.up_proj.weight").offset,
                     get(lp + ".mlp.down_proj.weight").offset};
        }
        for (int i = 0; i < 15; ++i) {
            head[i] = get("code_predictor.lm_head." + std::to_string(i) + ".weight").offset;
            emb[i] = get("code_predictor.model.codec_embedding." + std::to_string(i) + ".weight").offset;
        }
        final_norm = get("code_predictor.model.norm.weight").offset;
        q8 = use_q8;
        if (q8) {
            pMVq8 = c.pso("cp_matvec_q8");
            pGateUpQ8 = c.pso("cp_rms_gate_up_q8");
            build_q8(c);
        }
        bX        = [dev newBufferWithLength:1024 * 4 options:MTLResourceStorageModeShared];
        bNorm     = [dev newBufferWithLength:1024 * 4 options:MTLResourceStorageModePrivate];
        bQ        = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModePrivate];
        bK        = [dev newBufferWithLength:1024 * 4 options:MTLResourceStorageModePrivate];
        bV        = [dev newBufferWithLength:1024 * 4 options:MTLResourceStorageModePrivate];
        bO        = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModePrivate];
        bGate     = [dev newBufferWithLength:3072 * 4 options:MTLResourceStorageModePrivate];
        bUp       = [dev newBufferWithLength:3072 * 4 options:MTLResourceStorageModePrivate];
        bLogits   = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModeShared];
        bOutCodes = [dev newBufferWithLength:16 * 4   options:MTLResourceStorageModeShared];
        bSumEmb   = [dev newBufferWithLength:1024 * 4 options:MTLResourceStorageModeShared];
        for (int l = 0; l < 5; ++l) {
            kCache[l] = [dev newBufferWithLength:20 * 8 * 128 * 4 options:MTLResourceStorageModePrivate];
            vCache[l] = [dev newBufferWithLength:20 * 8 * 128 * 4 options:MTLResourceStorageModePrivate];
        }
        return true;
    }

    void enc_matvec(id<MTLComputeCommandEncoder> enc, const std::string& wname, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M, uint32_t K) {
        [enc setComputePipelineState:pMatvec];
        [enc setBuffer:slab offset:get(wname).offset atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&K length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Run 1 token through all 5 transformer layers at position `pos`, updating KV cache. Six dispatches per layer:
    // rmsnorm+qkv, qk-norm+rope, attention, o_proj+residual, rmsnorm+gate/up/silu, down+residual (D19).
    void enc_step_5layers(id<MTLComputeCommandEncoder> enc, uint32_t pos) {
        uint32_t D = 1024, F = 3072, Q = 2048, one = 1, zero = 0, nQ = 16, nKV = 8;
        float eps = 1e-6f;
        uint32_t dims[4] = {2048, 1024, 1024, 1024};
        if (q8) { enc_step_q8(enc, pos); return; }
        for (int l = 0; l < 5; ++l) {
            const LW& w = lw[l];
            [enc setComputePipelineState:pRmsQKV];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:w.in_norm atIndex:1];
            [enc setBuffer:slab offset:w.q atIndex:2];
            [enc setBuffer:slab offset:w.k atIndex:3];
            [enc setBuffer:slab offset:w.v atIndex:4];
            [enc setBuffer:bQ offset:0 atIndex:5];
            [enc setBuffer:bK offset:0 atIndex:6];
            [enc setBuffer:bV offset:0 atIndex:7];
            [enc setBytes:dims length:16 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(4096 / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pRopeAttn];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:slab offset:w.q_norm atIndex:3];
            [enc setBuffer:slab offset:w.k_norm atIndex:4];
            [enc setBuffer:kCache[l] offset:0 atIndex:5];
            [enc setBuffer:vCache[l] offset:0 atIndex:6];
            [enc setBuffer:bO offset:0 atIndex:7];
            [enc setBytes:&pos length:4 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc setBytes:&nQ length:4 atIndex:10];
            [enc setBytes:&nKV length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_mv(enc, bO, w.o, bX, D, Q, one);

            [enc setComputePipelineState:pRmsGateUp];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:w.post_norm atIndex:1];
            [enc setBuffer:slab offset:w.gate atIndex:2];
            [enc setBuffer:slab offset:w.up atIndex:3];
            [enc setBuffer:bGate offset:0 atIndex:4];
            [enc setBytes:&F length:4 atIndex:5];
            [enc setBytes:&D length:4 atIndex:6];
            [enc setBytes:&eps length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(F / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_mv(enc, bGate, w.down, bX, D, F, one);
            (void)zero;
        }
    }

    void enc_mv_q8(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, Q8M w, id<MTLBuffer> y, size_t y_off, uint32_t M,
                   uint32_t K, uint32_t accumulate, size_t norm_w = 0, bool norm = false) {
        uint32_t nrm = norm ? 1 : 0;
        float eps = 1e-6f;
        [enc setComputePipelineState:pMVq8];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:bQ8 offset:w.w atIndex:1];
        [enc setBuffer:bQ8 offset:w.s atIndex:2];
        [enc setBuffer:y offset:y_off atIndex:3];
        [enc setBytes:&M length:4 atIndex:4];
        [enc setBytes:&K length:4 atIndex:5];
        [enc setBytes:&accumulate length:4 atIndex:6];
        [enc setBuffer:slab offset:norm ? norm_w : final_norm atIndex:7];
        [enc setBytes:&nrm length:4 atIndex:8];
        [enc setBytes:&eps length:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_step_q8(id<MTLComputeCommandEncoder> enc, uint32_t pos) {
        uint32_t D = 1024, F = 3072, Q = 2048, nQ = 16, nKV = 8;
        float eps = 1e-6f;
        for (int l = 0; l < 5; ++l) {
            const LW& w = lw[l];
            const Q8L& q = ql[l];
            enc_mv_q8(enc, bX, q.qkv, bQKV, 0, 4096, D, 0, w.in_norm, true);

            [enc setComputePipelineState:pRopeAttn];
            [enc setBuffer:bQKV offset:0 atIndex:0];
            [enc setBuffer:bQKV offset:2048 * 4 atIndex:1];
            [enc setBuffer:bQKV offset:3072 * 4 atIndex:2];
            [enc setBuffer:slab offset:w.q_norm atIndex:3];
            [enc setBuffer:slab offset:w.k_norm atIndex:4];
            [enc setBuffer:kCache[l] offset:0 atIndex:5];
            [enc setBuffer:vCache[l] offset:0 atIndex:6];
            [enc setBuffer:bO offset:0 atIndex:7];
            [enc setBytes:&pos length:4 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc setBytes:&nQ length:4 atIndex:10];
            [enc setBytes:&nKV length:4 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_mv_q8(enc, bO, q.o, bX, 0, D, Q, 1);

            [enc setComputePipelineState:pGateUpQ8];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:w.post_norm atIndex:1];
            [enc setBuffer:bQ8 offset:q.gu.w atIndex:2];
            [enc setBuffer:bQ8 offset:q.gu.s atIndex:3];
            [enc setBuffer:bQ8 offset:q.gu.w + (size_t)F * D atIndex:4];
            [enc setBuffer:bQ8 offset:q.gu.s + (size_t)F * (D / 32) * 2 atIndex:5];
            [enc setBuffer:bGate offset:0 atIndex:6];
            [enc setBytes:&F length:4 atIndex:7];
            [enc setBytes:&D length:4 atIndex:8];
            [enc setBytes:&eps length:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(F / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            enc_mv_q8(enc, bGate, q.down, bX, 0, D, F, 1);
        }
    }

    // y (+)= W x; with norm_w, x is rmsnormed first (final norm fused into lm_head)
    void enc_mv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, size_t w, id<MTLBuffer> y, uint32_t M, uint32_t K,
                uint32_t accumulate, size_t norm_w = 0, bool norm = false) {
        uint32_t nrm = norm ? 1 : 0;
        float eps = 1e-6f;
        [enc setComputePipelineState:pMV];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:slab offset:w atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&M length:4 atIndex:3];
        [enc setBytes:&K length:4 atIndex:4];
        [enc setBytes:&accumulate length:4 atIndex:5];
        [enc setBuffer:slab offset:norm ? norm_w : w atIndex:6];
        [enc setBytes:&nrm length:4 atIndex:7];
        [enc setBytes:&eps length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    // final norm + lm_head[step] -> bLogits
    void enc_head(id<MTLComputeCommandEncoder> enc, uint32_t step) {
        if (q8) { enc_mv_q8(enc, bX, qhead[step], bLogits, 0, 2048, 1024, 0, final_norm, true); return; }
        enc_mv(enc, bX, head[step], bLogits, 2048, 1024, 0, final_norm, true);
    }

    // GPU frame: the caller has put the Talker hidden in bX and the c0 embedding in bC0 and bSumEmb. Codebooks
    // 1..15 are drawn on the GPU (tk_pick_token, or argmax when greedy) into codes[codes_off/4 + 1..15]; bSumEmb
    // ends as the sum of all 16 codebook embeddings. Encoded into the caller's encoder: no CPU round trip.
    void encode_frame(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bC0, id<MTLBuffer> codes, size_t codes_off,
                      id<MTLComputePipelineState> pPick, id<MTLComputePipelineState> pCopy, PickParams pk) {
        uint32_t D = 1024, V = 2048;
        float eps = 1e-6f;
        enc_step_5layers(enc, 0);
        [enc setComputePipelineState:pCopy];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bC0 offset:0 atIndex:1];
        [enc setBytes:&D length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        for (uint32_t step = 0; step < 15; ++step) {
            enc_step_5layers(enc, step + 1);
            enc_head(enc, step);
            uint32_t slot = step + 1;
            if (pk.greedy) {
                [enc setComputePipelineState:pArgmax];
                [enc setBuffer:bLogits offset:0 atIndex:0];
                [enc setBuffer:codes offset:codes_off atIndex:1];
                [enc setBytes:&V length:4 atIndex:2];
                [enc setBytes:&slot length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                pk.out_index = slot;
                [enc setComputePipelineState:pPick];
                [enc setBuffer:bLogits offset:0 atIndex:0];
                [enc setBuffer:bLogits offset:0 atIndex:1];  // no repetition counts for the CodePredictor
                [enc setBuffer:codes offset:codes_off atIndex:2];
                [enc setBytes:&pk length:sizeof(pk) atIndex:3];
                [enc setBytes:&slot length:4 atIndex:4];
                uint32_t embp[2] = {1, D};
                [enc setBytes:embp length:8 atIndex:5];
                [enc setBuffer:slab offset:emb[step] atIndex:6];
                [enc setBuffer:bX offset:0 atIndex:7];
                [enc setBuffer:bSumEmb offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                continue;  // the pick also looked up the embedding
            }
            [enc setComputePipelineState:pEmbedAcc];
            [enc setBuffer:slab offset:emb[step] atIndex:0];
            [enc setBuffer:codes offset:codes_off atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bSumEmb offset:0 atIndex:3];
            [enc setBytes:&slot length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void predict_frame(const float* past_hidden_1024, const float* c0_emb_1024, int c0_id, int out_codes_16[16], float* out_sum_1024 = nullptr) {
        id<MTLBuffer> bC0 = [dev newBufferWithBytes:c0_emb_1024 length:1024 * 4 options:MTLResourceStorageModeShared];
        memcpy(bX.contents, past_hidden_1024, 1024 * 4);
        memcpy(bSumEmb.contents, c0_emb_1024, 1024 * 4);
        ((int*)bOutCodes.contents)[0] = c0_id;

        uint32_t D = 1024, V = 2048;
        float eps = 1e-6f;

        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // Position 0: past_hidden -> fills KV[0]
        enc_step_5layers(enc, 0);

        // Copy c0_emb into bX using blit or 1-threadgroup copy? Even simpler: use 1-step add from zeroed or copy via tiny kernel?
        // Wait: use blit encoder cleanly between pos 0 and pos 1!
        [enc endEncoding];
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:bC0 sourceOffset:0 toBuffer:bX destinationOffset:0 size:1024 * 4];
            [blit endEncoding];
        }
        enc = [cb computeCommandEncoder];

        // Positions 1..15 (steps 0..14): ZERO CPU SYNCS!
        for (uint32_t step = 0; step < 15; ++step) {
            enc_step_5layers(enc, step + 1);
            enc_head(enc, step);

            // Argmax -> out_codes[step + 1]
            uint32_t slot = step + 1;
            [enc setComputePipelineState:pArgmax];
            [enc setBuffer:bLogits offset:0 atIndex:0];
            [enc setBuffer:bOutCodes offset:0 atIndex:1];
            [enc setBytes:&V length:4 atIndex:2];
            [enc setBytes:&slot length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Lookup codec_embedding[step][out_codes[step+1]] -> bX AND accumulate into bSumEmb!
            [enc setComputePipelineState:pEmbedAcc];
            [enc setBuffer:slab offset:emb[step] atIndex:0];
            [enc setBuffer:bOutCodes offset:0 atIndex:1];
            [enc setBuffer:bX offset:0 atIndex:2];
            [enc setBuffer:bSumEmb offset:0 atIndex:3];
            [enc setBytes:&slot length:4 atIndex:4];
            [enc setBytes:&D length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(out_codes_16, bOutCodes.contents, 16 * sizeof(int));
        if (out_sum_1024) memcpy(out_sum_1024, bSumEmb.contents, 1024 * sizeof(float));
    }
};


struct Code2WavEngine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> cmdQ;
    id<MTLLibrary> lib;
    id<MTLBuffer> slab; // Entire 194 MiB code2wav.bin slab in Metal GPU memory!
    std::unordered_map<std::string, Tensor> tensors;

    // Pipelines
    id<MTLComputePipelineState> pCodeEmbed, pRMS, pLN, pDequantQ4, pUnpackBF16;
    id<MTLComputePipelineState> pAddBias, pRope, pAttn, pAddLS, pSiluMul, pGelu;
    id<MTLComputePipelineState> pDWConv7, pSnake, pIm2Col, pTransGather, pAddInplace, pClamp;

    // Reusable scratch buffers for strip-tiled Conv1d / dequantized weights (zero per-call malloc!)
    id<MTLBuffer> scratchW;     // up to 32 MiB (largest single weight matrix in FP32: 1536*7*1024*4 = 44 MiB -> 64 MiB!)
    id<MTLBuffer> scratchCol;   // up to 48 MiB (im2col strip or TransConv GEMM G)

    bool init(Ctx& c, const Slab& s) {
        dev = c.dev; cmdQ = c.q; lib = c.lib; slab = s.buf; tensors = s.tensors;
        pCodeEmbed  = c.pso("c2w_code_embed_q4");
        pRMS        = c.pso("rms_norm_f32");
        pLN         = c.pso("layer_norm_f32");
        pDequantQ4  = c.pso("dequant_q4_to_f32");
        pUnpackBF16 = c.pso("unpack_bf16_to_f32");
        pAddBias    = c.pso("add_bias_bf16_f32");
        pRope       = c.pso("rope_c2w_f32");
        pAttn       = c.pso("c2w_attn_f32");
        pAddLS      = c.pso("add_layerscale_bf16_f32");
        pSiluMul    = c.pso("silu_mul_f32");
        pGelu       = c.pso("gelu_inplace_f32");
        pDWConv7    = c.pso("dw_causal_conv1d_k7_f32");
        pSnake      = c.pso("snake_beta_f32");
        pIm2Col     = c.pso("im2col_causal_1d_f32");
        pTransGather= c.pso("transconv1d_gather_f32");
        pAddInplace = c.pso("add_inplace_f32");
        pClamp      = c.pso("clamp_wav_f32");
        scratchW   = [dev newBufferWithLength:76ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        scratchCol = [dev newBufferWithLength:32ULL * 1024 * 1024 options:MTLResourceStorageModePrivate];
        return true;
    }

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        return it->second;
    }

    void encode_gemm(id<MTLCommandBuffer> cb, id<MTLBuffer> A, size_t offA, uint32_t M, uint32_t K,
                     id<MTLBuffer> B, size_t offB, uint32_t N, bool transB,
                     id<MTLBuffer> C, size_t offC) {
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:(transB ? N : K) columns:(transB ? K : N) rowBytes:(transB ? K : N) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * 4 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:A offset:offA descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:B offset:offB descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:C offset:offC descriptor:dC];
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:transB
                                                                           resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
    }

    void encode_linear_q4(id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t T,
                          const std::string& pfx, id<MTLBuffer> y, bool has_bias) {
        const auto& w = get(pfx + ".weight");
        const auto& s = get(pfx + ".scales");
        const auto& b = get(pfx + ".biases");
        uint32_t M = w.shape[0];
        uint32_t K = w.shape[1] * 8u;
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pDequantQ4];
            [enc setBuffer:slab offset:w.offset atIndex:0];
            [enc setBuffer:slab offset:s.offset atIndex:1];
            [enc setBuffer:slab offset:b.offset atIndex:2];
            [enc setBuffer:scratchW offset:0 atIndex:3];
            [enc setBytes:&M length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(K / 8, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
        encode_gemm(cb, x, 0, T, K, scratchW, 0, M, true, y, 0);
        if (has_bias) {
            const auto& bi = get(pfx + ".bias");
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pAddBias];
            [enc setBuffer:y offset:0 atIndex:0];
            [enc setBuffer:slab offset:bi.offset atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&M length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(M, T, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }

    // CausalConv1d: x [T, C_in] -> y [T, C_out], weight [C_out, K, C_in] bf16, strip-tiled!
    void encode_causal_conv1d(id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t T,
                              const std::string& pfx, uint32_t dil, id<MTLBuffer> y) {
        const auto& w = get(pfx + ".conv.weight");
        const auto& bi = get(pfx + ".conv.bias");
        uint32_t C_out = w.shape[0], K = w.shape[1], C_in = w.shape[2];
        uint32_t w_elems = C_out * K * C_in;
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pUnpackBF16];
            [enc setBuffer:slab offset:w.offset atIndex:0];
            [enc setBuffer:scratchW offset:0 atIndex:1];
            [enc setBytes:&w_elems length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(w_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        if (K == 1 && dil == 1) {
            // 1x1 conv = single GEMM [T, C_in] @ [C_out, C_in]^T!
            encode_gemm(cb, x, 0, T, C_in, scratchW, 0, C_out, true, y, 0);
        } else {
            uint32_t col_w = K * C_in;
            uint32_t max_strip = std::max(1u, (uint32_t)((scratchCol.length - 4096ULL) / ((size_t)col_w * 4)));
            for (uint32_t t0 = 0; t0 < T; t0 += max_strip) {
                uint32_t ts = std::min(max_strip, T - t0);
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pIm2Col];
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:scratchCol offset:0 atIndex:1];
                    [enc setBytes:&T length:4 atIndex:2];
                    [enc setBytes:&C_in length:4 atIndex:3];
                    [enc setBytes:&K length:4 atIndex:4];
                    [enc setBytes:&dil length:4 atIndex:5];
                    [enc setBytes:&t0 length:4 atIndex:6];
                    [enc setBytes:&ts length:4 atIndex:7];
                    [enc dispatchThreads:MTLSizeMake(col_w, ts, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
                encode_gemm(cb, scratchCol, 0, ts, col_w, scratchW, 0, C_out, true, y, (size_t)t0 * C_out * 4);
            }
        }
        // Add bias
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pAddBias];
            [enc setBuffer:y offset:0 atIndex:0];
            [enc setBuffer:slab offset:bi.offset atIndex:1];
            [enc setBytes:&T length:4 atIndex:2];
            [enc setBytes:&C_out length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C_out, T, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }

    // CausalTransConvNet: x [T_in, C_in] -> y [T_in * S, C_out], weight [C_out, K, C_in] bf16
    void encode_transconv1d(id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t T_in,
                            const std::string& pfx, uint32_t stride, id<MTLBuffer> y) {
        const auto& w = get(pfx + ".conv.weight");
        const auto& bi = get(pfx + ".conv.bias");
        uint32_t C_out = w.shape[0], K = w.shape[1], C_in = w.shape[2];
        uint32_t w_elems = C_out * K * C_in;
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pUnpackBF16];
            [enc setBuffer:slab offset:w.offset atIndex:0];
            [enc setBuffer:scratchW offset:0 atIndex:1];
            [enc setBytes:&w_elems length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(w_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        // G [T_in, C_out * K] = X [T_in, C_in] @ W [C_out * K, C_in]^T
        size_t g_bytes = (size_t)T_in * C_out * K * 4;
        id<MTLBuffer> gBuf = (g_bytes <= scratchCol.length) ? scratchCol
                             : [dev newBufferWithLength:g_bytes options:MTLResourceStorageModePrivate];
        encode_gemm(cb, x, 0, T_in, C_in, scratchW, 0, C_out * K, true, gBuf, 0);
        {
            uint32_t T_out = T_in * stride;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pTransGather];
            [enc setBuffer:gBuf offset:0 atIndex:0];
            [enc setBuffer:slab offset:bi.offset atIndex:1];
            [enc setBuffer:y offset:0 atIndex:2];
            [enc setBytes:&T_in length:4 atIndex:3];
            [enc setBytes:&C_out length:4 atIndex:4];
            [enc setBytes:&K length:4 atIndex:5];
            [enc setBytes:&stride length:4 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(C_out, T_out, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }

    void encode_snake(id<MTLCommandBuffer> cb, id<MTLBuffer> x, uint32_t T, uint32_t C,
                      const std::string& pfx, id<MTLBuffer> y) {
        const auto& a = get(pfx + ".alpha");
        const auto& b = get(pfx + ".beta");
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pSnake];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:slab offset:a.offset atIndex:1];
        [enc setBuffer:slab offset:b.offset atIndex:2];
        [enc setBuffer:y offset:0 atIndex:3];
        [enc setBytes:&T length:4 atIndex:4];
        [enc setBytes:&C length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, T, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
    }

    struct DebugOut {
        std::vector<float> emb, pre, up, wav;
    };

    std::vector<float> decode_chunk(const int32_t* codes_16xT, uint32_t T, DebugOut* dbg = nullptr) {
        @autoreleasepool {
            id<MTLBuffer> bCodes = [dev newBufferWithBytes:codes_16xT length:(size_t)16 * T * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bH     = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bNorm  = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bQ     = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bK     = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bV     = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bO     = [dev newBufferWithLength:(size_t)T * 1024 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bGate  = [dev newBufferWithLength:(size_t)T * 3072 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bUp    = [dev newBufferWithLength:(size_t)T * 3072 * 4 options:MTLResourceStorageModePrivate];

            // --- Phase A: code_embedding ---
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pCodeEmbed];
                [enc setBuffer:bCodes offset:0 atIndex:0];
                [enc setBuffer:slab offset:get("code_embedding.weight").offset atIndex:1];
                [enc setBuffer:slab offset:get("code_embedding.scales").offset atIndex:2];
                [enc setBuffer:slab offset:get("code_embedding.biases").offset atIndex:3];
                [enc setBuffer:bH offset:0 atIndex:4];
                [enc setBytes:&T length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(1024, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
                [cb commit];
                if (dbg) {
                    [cb waitUntilCompleted];
                    dbg->emb.assign((float*)bH.contents, (float*)bH.contents + (size_t)T * 1024);
                }
            }

            // --- Phase B: pre_transformer (8 layers) ---
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                uint32_t D = 1024, H = 16, Dh = 64, win = 72;
                float eps = 1e-5f, theta = 10000.0f;
                for (int l = 0; l < 8; ++l) {
                    std::string lp = "pre_transformer.layers." + std::to_string(l);
                    // RMSNorm
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pRMS];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:slab offset:get(lp + ".input_layernorm.weight").offset atIndex:1];
                        [enc setBuffer:bNorm offset:0 atIndex:2];
                        [enc setBytes:&D length:4 atIndex:3];
                        [enc setBytes:&eps length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_q4(cb, bNorm, T, lp + ".self_attn.q_proj", bQ, false);
                    encode_linear_q4(cb, bNorm, T, lp + ".self_attn.k_proj", bK, false);
                    encode_linear_q4(cb, bNorm, T, lp + ".self_attn.v_proj", bV, false);
                    // RoPE Q & K
                    for (id<MTLBuffer> qk : {bQ, bK}) {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pRope];
                        [enc setBuffer:qk offset:0 atIndex:0];
                        [enc setBytes:&T length:4 atIndex:1];
                        [enc setBytes:&H length:4 atIndex:2];
                        [enc setBytes:&Dh length:4 atIndex:3];
                        [enc setBytes:&theta length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(Dh / 2, H, T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [enc endEncoding];
                    }
                    // Attention
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAttn];
                        [enc setBuffer:bQ offset:0 atIndex:0];
                        [enc setBuffer:bK offset:0 atIndex:1];
                        [enc setBuffer:bV offset:0 atIndex:2];
                        [enc setBuffer:bO offset:0 atIndex:3];
                        [enc setBytes:&T length:4 atIndex:4];
                        [enc setBytes:&H length:4 atIndex:5];
                        [enc setBytes:&Dh length:4 atIndex:6];
                        [enc setBytes:&win length:4 atIndex:7];
                        [enc dispatchThreads:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_q4(cb, bO, T, lp + ".self_attn.o_proj", bNorm, false);
                    // Residual + self_attn_layer_scale
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAddLS];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:bNorm offset:0 atIndex:1];
                        [enc setBuffer:slab offset:get(lp + ".self_attn_layer_scale.scale").offset atIndex:2];
                        [enc setBytes:&T length:4 atIndex:3];
                        [enc setBytes:&D length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [enc endEncoding];
                    }
                    // Post-attn RMSNorm
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pRMS];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:slab offset:get(lp + ".post_attention_layernorm.weight").offset atIndex:1];
                        [enc setBuffer:bNorm offset:0 atIndex:2];
                        [enc setBytes:&D length:4 atIndex:3];
                        [enc setBytes:&eps length:4 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_q4(cb, bNorm, T, lp + ".mlp.gate_proj", bGate, false);
                    encode_linear_q4(cb, bNorm, T, lp + ".mlp.up_proj", bUp, false);
                    {
                        uint32_t N = T * 3072u;
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pSiluMul];
                        [enc setBuffer:bGate offset:0 atIndex:0];
                        [enc setBuffer:bUp offset:0 atIndex:1];
                        [enc setBuffer:bGate offset:0 atIndex:2];
                        [enc setBytes:&N length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_linear_q4(cb, bGate, T, lp + ".mlp.down_proj", bNorm, false);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAddLS];
                        [enc setBuffer:bH offset:0 atIndex:0];
                        [enc setBuffer:bNorm offset:0 atIndex:1];
                        [enc setBuffer:slab offset:get(lp + ".mlp_layer_scale.scale").offset atIndex:2];
                        [enc setBytes:&T length:4 atIndex:3];
                        [enc setBytes:&D length:4 atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [enc endEncoding];
                    }
                }
                // Final pre_transformer.norm -> into bNorm, then copy back or use bNorm
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pRMS];
                    [enc setBuffer:bH offset:0 atIndex:0];
                    [enc setBuffer:slab offset:get("pre_transformer.norm.weight").offset atIndex:1];
                    [enc setBuffer:bNorm offset:0 atIndex:2];
                    [enc setBytes:&D length:4 atIndex:3];
                    [enc setBytes:&eps length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                // Copy bNorm -> bH
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:bNorm sourceOffset:0 toBuffer:bH destinationOffset:0 size:(size_t)T * 1024 * 4];
                    [bl endEncoding];
                }
                [cb commit];
                if (dbg) {
                    [cb waitUntilCompleted];
                    dbg->pre.assign((float*)bH.contents, (float*)bH.contents + (size_t)T * 1024);
                }
            }

            // --- Phase C: upsample (2x -> 4x, each: CausalTransConvNet(1024,1024,2,2) + ConvNeXtBlock(1024)) ---
            id<MTLBuffer> cur = bH;
            uint32_t curT = T;
            uint32_t curC = 1024;
            for (int u = 0; u < 2; ++u) {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                uint32_t nextT = curT * 2;
                id<MTLBuffer> bNext = [dev newBufferWithLength:(size_t)nextT * curC * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bTmp  = [dev newBufferWithLength:(size_t)nextT * curC * 4 options:MTLResourceStorageModePrivate];
                id<MTLBuffer> bPW   = [dev newBufferWithLength:(size_t)nextT * 4096 * 4 options:MTLResourceStorageModePrivate];
                std::string up = "upsample." + std::to_string(u);
                encode_transconv1d(cb, cur, curT, up + ".0", 2, bNext);
                // ConvNeXtBlock: dwconv(K=7) -> LayerNorm -> pwconv1(1024->4096) -> GELU -> pwconv2(4096->1024) -> *gamma + res
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pDWConv7];
                    [enc setBuffer:bNext offset:0 atIndex:0];
                    [enc setBuffer:slab offset:get(up + ".1.dwconv.conv.weight").offset atIndex:1];
                    [enc setBuffer:slab offset:get(up + ".1.dwconv.conv.bias").offset atIndex:2];
                    [enc setBuffer:bTmp offset:0 atIndex:3];
                    [enc setBytes:&nextT length:4 atIndex:4];
                    [enc setBytes:&curC length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(curC, nextT, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                }
                {
                    float eps = 1e-6f;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pLN];
                    [enc setBuffer:bTmp offset:0 atIndex:0];
                    [enc setBuffer:slab offset:get(up + ".1.norm.weight").offset atIndex:1];
                    [enc setBuffer:slab offset:get(up + ".1.norm.bias").offset atIndex:2];
                    [enc setBuffer:bTmp offset:0 atIndex:3];
                    [enc setBytes:&curC length:4 atIndex:4];
                    [enc setBytes:&eps length:4 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(nextT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encode_linear_q4(cb, bTmp, nextT, up + ".1.pwconv1", bPW, true);
                {
                    uint32_t N = nextT * 4096u;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pGelu];
                    [enc setBuffer:bPW offset:0 atIndex:0];
                    [enc setBytes:&N length:4 atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encode_linear_q4(cb, bPW, nextT, up + ".1.pwconv2", bTmp, true);
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pAddLS];
                    [enc setBuffer:bNext offset:0 atIndex:0];
                    [enc setBuffer:bTmp offset:0 atIndex:1];
                    [enc setBuffer:slab offset:get(up + ".1.gamma").offset atIndex:2];
                    [enc setBytes:&nextT length:4 atIndex:3];
                    [enc setBytes:&curC length:4 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(curC, nextT, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                }
                [cb commit];
                cur = bNext;
                curT = nextT;
                if (u == 1 && dbg) {
                    [cb waitUntilCompleted];
                    dbg->up.assign((float*)cur.contents, (float*)cur.contents + (size_t)curT * curC);
                }
            }

            // --- Phase D: decoder (CausalConv1d 1024->1536, 4x DecoderBlock [8,5,4,3], SnakeBeta(96), CausalConv1d 96->1) ---
            // Allocate two reusable ping-pong activation buffers sized for max [T*1920, 96] (~18 MiB at T=25!)
            size_t max_act = std::max({(size_t)curT * 1536, (size_t)curT * 8 * 768, (size_t)curT * 40 * 384,
                                       (size_t)curT * 160 * 192, (size_t)curT * 480 * 96}) * 4;
            id<MTLBuffer> bA = [dev newBufferWithLength:max_act options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bB = [dev newBufferWithLength:max_act options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bR = [dev newBufferWithLength:max_act options:MTLResourceStorageModePrivate];

            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                encode_causal_conv1d(cb, cur, curT, "decoder.0", 1, bA);
                [cb commit];
            }
            curC = 1536;

            const uint32_t rates[4] = {8, 5, 4, 3};
            const uint32_t dils[3]  = {1, 3, 9};
            for (int bi = 0; bi < 4; ++bi) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                    std::string bp = "decoder." + std::to_string(bi + 1) + ".block";
                    uint32_t outC = curC / 2;
                    uint32_t nextT = curT * rates[bi];
                    // block.0: SnakeBeta(curC): bA -> bB
                    encode_snake(cb, bA, curT, curC, bp + ".0", bB);
                    // block.1: CausalTransConvNet(curC -> outC, K=2*rate, S=rate): bB -> bA
                    encode_transconv1d(cb, bB, curT, bp + ".1", rates[bi], bA);
                    curT = nextT;
                    curC = outC;
                    // block.2, 3, 4: ResUnits (dilation 1, 3, 9): bA = bA + conv2(snake(conv1(snake(bA))))
                    for (int ri = 0; ri < 3; ++ri) {
                        std::string rp = bp + "." + std::to_string(ri + 2);
                        encode_snake(cb, bA, curT, curC, rp + ".act1", bB);
                        encode_causal_conv1d(cb, bB, curT, rp + ".conv1", dils[ri], bR);
                        encode_snake(cb, bR, curT, curC, rp + ".act2", bB);
                        encode_causal_conv1d(cb, bB, curT, rp + ".conv2", 1, bR);
                        uint32_t N = curT * curC;
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pAddInplace];
                        [enc setBuffer:bA offset:0 atIndex:0];
                        [enc setBuffer:bR offset:0 atIndex:1];
                        [enc setBytes:&N length:4 atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    [cb commit];
                }
            }

            // decoder.5: SnakeBeta(96) -> bB, decoder.6: CausalConv1d(96->1, K=7) -> bOut, clamp [-1, 1]
            id<MTLBuffer> bOut = [dev newBufferWithLength:(size_t)curT * 4 options:MTLResourceStorageModeShared];
            {
                id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
                encode_snake(cb, bA, curT, 96, "decoder.5", bB);
                encode_causal_conv1d(cb, bB, curT, "decoder.6", 1, bOut);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pClamp];
                [enc setBuffer:bOut offset:0 atIndex:0];
                [enc setBytes:&curT length:4 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(curT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            std::vector<float> wav((float*)bOut.contents, (float*)bOut.contents + curT);
            if (dbg) dbg->wav = wav;
            return wav;
        }
    }
};


// ---------------------------------------------------------------------------------------------------------------
// MoE decoder shared by the Thinker (48L, d 2048, 32Q/4KV, 128E top-8, no shared expert, lm_head 152064) and the
// Talker (20L, d 1024, 16Q/2KV, 128E top-6, shared expert with sigmoid gate, codec_head 3072).
// Routed experts stream from <name>_experts.bin (one 4 KiB-aligned blob per (layer, expert)) through
// MTLIOCommandQueue into an LRU pool. The decoder waits for the router once per layer, so by the time a slot is
// reused every GPU reader of it has finished (capacity must exceed top-k).
// ---------------------------------------------------------------------------------------------------------------
struct MoECfg {
    std::string name;  // "thinker" | "talker"
    uint32_t L = 0, D = 0, nQ = 0, nKV = 0, nE = 0, topK = 0, inter = 0, shared = 0, vocab = 0;
    std::string head;  // "lm_head" | "codec_head"
    float eps = 1e-6f;
};

struct ExpertPart { size_t w = 0, s = 0, b = 0; };
struct Q4W { size_t w = 0, s = 0, b = 0; uint32_t bits = 4; };  // MLX affine, group 64; bits 4 or 8 (D21)
struct LayerW {
    size_t in_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0;
    Q4W q, k, v, o, router, sh_gate, sh_up, sh_down, sh_sgate;
};
// Mirrors MoEP in uomni_kernels.metal
struct MoEParams {
    uint32_t D, inter, topK, layer_base;
    uint64_t stride;
    uint32_t gw, gs, gb, uw, us, ub, dw, ds, db;
};

// One MoE decoder (Thinker or Talker). A token is encoded as one command stream: the router runs on the GPU and
// the expert kernels find their weights through a GPU slot table, so when every expert is resident a whole token
// (or a whole Talker frame) is one command buffer. When the pool is smaller than the model, the CPU reads the
// router ids once per layer, streams the misses with MTLIO and updates the slot table (D3/D17).
struct MoEDecoder {
    Ctx* c = nullptr;
    id<MTLCommandQueue> q = nil;  // this decoder's own queue
    uint32_t tail_skip = 0;       // decode: drop missed experts of router rank >= this (0 = off)
    uint64_t skipped = 0;
    MoECfg cfg;
    Slab res;
    int fd = -1;
    id<MTLIOCommandQueue> ioQ = nil;
    id<MTLIOFileHandle> fh = nil;
    size_t stride = 0;
    ExpertPart gate, up, down;
    std::vector<LayerW> lw;
    size_t final_norm = 0;
    Q4W head;

    uint32_t cap = 0;
    bool resident = false;  // every expert of the model lives in the pool: no per-layer CPU round trip
    id<MTLBuffer> pool = nil, bSlotOf = nil;
    std::list<uint32_t> order;  // front = most recent, key = layer * nE + expert
    std::unordered_map<uint32_t, std::pair<uint32_t, std::list<uint32_t>::iterator>> map;
    uint32_t next_free = 0;
    uint64_t hits = 0, misses = 0;

    id<MTLComputePipelineState> pRopeAttn;
    id<MTLComputePipelineState> pRMS, pQ4, pQ8, pGemm, pGemm8, pQKRope, pAttn, pRouter, pSilu, pAdd, pAddSig, pBiasAct, pGU, pDown,
        pComb, pCopy;
    static constexpr uint32_t TMAX = 256;  // rows per prefill block
    id<MTLBuffer> bX, bNorm, bQ, bK, bV, bO, bRLogits, bRIds, bRWts, bH, bHu, bYp, bShGate, bShUp, bShOut, bShLogit, bUSlot,
        bUStart, bPairs, bFinal, bLogits, bCap, bPIn, bPMid, bPOut;
    std::vector<id<MTLBuffer>> kc, vc;
    uint32_t max_seq = 0, pos = 0;
    MoEParams mp{};
    bool prof = getenv("UOMNI_PROFILE") != nullptr;  // per-layer sync accounting (prefill, streaming)
    double prof_wait = 0, prof_gpu = 0, prof_moe = 0, prof_moe_wall = 0, prof_cpu = 0;

    // The bit width follows from the tensor shapes: words per row * 32 bits = groups per row * 64 values * bits.
    static uint32_t qbits(const Tensor& w, const Tensor& s) { return w.shape[1] * 32 / (s.shape[1] * 64); }
    Q4W q4w(const std::string& p) const {
        const auto& w = res.get(p + ".weight");
        const auto& sc = res.get(p + ".scales");
        return {w.offset, sc.offset, res.get(p + ".biases").offset, qbits(w, sc)};
    }

    bool init(Ctx& ctx, const std::string& dir, NSDictionary* slabs, const MoECfg& cf, uint32_t slots, uint32_t seq,
              std::string& err, bool mapped = false) {
        c = &ctx;
        q = ctx.queue();
        cfg = cf;
        max_seq = seq;
        if (!load_slab(ctx, dir, slabs, (cfg.name + "_resident").c_str(), res, err, mapped)) return false;
        NSDictionary* ex = slabs[@((cfg.name + "_experts").c_str())];
        stride = [ex[@"blob_stride"] unsignedLongLongValue];
        NSDictionary* lay = ex[@"layout"];
        auto part = [&](const char* p) {
            ExpertPart e;
            e.w = [lay[[NSString stringWithFormat:@"%s.weight", p]][@"offset"] unsignedLongLongValue];
            e.s = [lay[[NSString stringWithFormat:@"%s.scales", p]][@"offset"] unsignedLongLongValue];
            e.b = [lay[[NSString stringWithFormat:@"%s.biases", p]][@"offset"] unsignedLongLongValue];
            return e;
        };
        gate = part("gate_proj");
        up = part("up_proj");
        down = part("down_proj");
        for (uint32_t l = 0; l < cfg.L; ++l) {
            std::string lp = "model.layers." + std::to_string(l);
            LayerW w;
            w.in_norm = res.get(lp + ".input_layernorm.weight").offset;
            w.post_norm = res.get(lp + ".post_attention_layernorm.weight").offset;
            w.q_norm = res.get(lp + ".self_attn.q_norm.weight").offset;
            w.k_norm = res.get(lp + ".self_attn.k_norm.weight").offset;
            w.q = q4w(lp + ".self_attn.q_proj");
            w.k = q4w(lp + ".self_attn.k_proj");
            w.v = q4w(lp + ".self_attn.v_proj");
            w.o = q4w(lp + ".self_attn.o_proj");
            w.router = q4w(lp + ".mlp.gate");
            if (cfg.shared) {
                w.sh_gate = q4w(lp + ".mlp.shared_expert.gate_proj");
                w.sh_up = q4w(lp + ".mlp.shared_expert.up_proj");
                w.sh_down = q4w(lp + ".mlp.shared_expert.down_proj");
                w.sh_sgate = q4w(lp + ".mlp.shared_expert_gate");
            }
            lw.push_back(w);
        }
        final_norm = res.get("model.norm.weight").offset;
        head = q4w(cfg.head);
        mp = {cfg.D, cfg.inter, cfg.topK, 0, (uint64_t)stride, (uint32_t)gate.w, (uint32_t)gate.s, (uint32_t)gate.b,
              (uint32_t)up.w, (uint32_t)up.s, (uint32_t)up.b, (uint32_t)down.w, (uint32_t)down.s, (uint32_t)down.b};

        std::string path = dir + "/" + [ex[@"file"] UTF8String];
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path; return false; }
        fcntl(fd, F_GLOBAL_NOCACHE, 1);  // D3: keep the unified buffer cache from filling with expert reads
        NSError* e = nil;
        MTLIOCommandQueueDescriptor* qd = [MTLIOCommandQueueDescriptor new];
        qd.type = MTLIOCommandQueueTypeConcurrent;
        qd.priority = MTLIOPriorityHigh;
        ioQ = [ctx.dev newIOCommandQueueWithDescriptor:qd error:&e];
        fh = [ctx.dev newIOFileHandleWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&e];
        if (!ioQ || !fh) { err = "MTLIO init failed for " + path; return false; }

        const uint32_t total = cfg.L * cfg.nE;
        cap = std::min(std::max<uint32_t>(slots, cfg.nE), total);  // a prefill block may touch every expert of a layer
        resident = cap == total;
        pool = ctx.buf((size_t)cap * stride, MTLResourceStorageModePrivate);
        if (!pool) { err = "cannot allocate expert pool"; return false; }
        bSlotOf = ctx.buf((size_t)total * 4, MTLResourceStorageModeShared);
        int* so = (int*)bSlotOf.contents;
        for (uint32_t i = 0; i < total; ++i) so[i] = resident ? (int)i : -1;
        if (resident) {  // whole model in RAM: one streamed load at startup, then no expert traffic at all
            id<MTLIOCommandBuffer> io = [ioQ commandBuffer];
            for (uint32_t k = 0; k < total; ++k)
                [io loadBuffer:pool offset:(size_t)k * stride size:stride sourceHandle:fh sourceHandleOffset:(size_t)k * stride];
            [io commit];
            [io waitUntilCompleted];
            if (io.status != MTLIOStatusComplete) { err = "expert preload failed"; return false; }
        }

        pRMS = ctx.pso("tk_rmsnorm_f32");
        pQ4 = ctx.pso("tk_q4_matvec_f32");
        pQ8 = ctx.pso("tk_q8_matvec_f32");
        pGemm8 = ctx.pso("tk_q8_gemm_f32");
        pRopeAttn = ctx.pso("tk_rope_attn");
        pGemm = ctx.pso("tk_q4_gemm_f32");
        pQKRope = ctx.pso("tk_qknorm_rope_kv");
        pAttn = ctx.pso("tk_attn_rows_f32");
        pRouter = ctx.pso("tk_router_topk_f32");
        pSilu = ctx.pso("tk_silu_mul_f32");
        pAdd = ctx.pso("tk_add_inplace_f32");
        pAddSig = ctx.pso("tk_add_sigmoid_gated_f32");
        pBiasAct = ctx.pso("tk_add_bias_act_f32");
        pGU = ctx.pso("tk_moe_gu_f32");
        pDown = ctx.pso("tk_moe_down_f32");
        pComb = ctx.pso("tk_moe_combine_f32");
        pCopy = ctx.pso("tk_copy_f32");

        auto sh = [&](size_t n) { return ctx.buf(std::max<size_t>(n, 1) * 4, MTLResourceStorageModeShared); };
        auto pv = [&](size_t n) { return ctx.buf(std::max<size_t>(n, 1) * 4, MTLResourceStorageModePrivate); };
        const size_t T = TMAX, D = cfg.D, KH = cfg.topK;
        bX = sh(T * D);
        bNorm = pv(T * D);
        bQ = pv(T * cfg.nQ * 128);
        bK = pv(T * cfg.nKV * 128);
        bV = pv(T * cfg.nKV * 128);
        bO = pv(T * cfg.nQ * 128);
        bRLogits = pv(T * cfg.nE);
        bRIds = sh(T * KH);
        bRWts = sh(T * KH);
        bH = pv(T * KH * cfg.inter);
        bHu = pv(T * KH * cfg.inter);
        bYp = pv(T * KH * D);
        bShGate = pv(T * cfg.shared);
        bShUp = pv(T * cfg.shared);
        bShOut = pv(T * D);
        bShLogit = pv(T);
        bUSlot = sh(cfg.nE);
        bUStart = sh(cfg.nE + 1);
        bPairs = sh(T * KH);
        bFinal = sh(D);
        bLogits = sh(cfg.vocab);
        bPIn = sh(T * 4096);
        bPMid = pv(T * 4096);
        bPOut = sh(T * 4096);
        for (uint32_t l = 0; l < cfg.L; ++l) {
            kc.push_back(pv((size_t)max_seq * cfg.nKV * 128));
            vc.push_back(pv((size_t)max_seq * cfg.nKV * 128));
        }
        return true;
    }

    ~MoEDecoder() { if (fd >= 0) close(fd); }

    // Q4 linear over T rows: matvec for one row, tiled simdgroup GEMM for a block.
    void lin(id<MTLComputeCommandEncoder> enc, const Q4W& w, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo,
             uint32_t M, uint32_t K, uint32_t T) {
        if (T > 1) {
            GemmParams g{M, K, T, 0, 1, 0, (uint32_t)w.w, (uint32_t)w.s, (uint32_t)w.b};
            gemm(enc, res.buf, x, xo, y, yo, g, 1, T, w.bits == 8 ? pGemm8 : pGemm);
            return;
        }
        [enc setComputePipelineState:w.bits == 8 ? pQ8 : pQ4];
        [enc setBuffer:res.buf offset:w.w atIndex:0];
        [enc setBuffer:res.buf offset:w.s atIndex:1];
        [enc setBuffer:res.buf offset:w.b atIndex:2];
        [enc setBuffer:x offset:xo atIndex:3];
        [enc setBuffer:y offset:yo atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> base, id<MTLBuffer> x, size_t xo, id<MTLBuffer> y, size_t yo,
              const GemmParams& g, uint32_t groups, uint32_t max_rows, id<MTLComputePipelineState> pso = nil) {
        [enc setComputePipelineState:pso ?: pGemm];
        [enc setBuffer:base offset:0 atIndex:0];
        [enc setBuffer:x offset:xo atIndex:1];
        [enc setBuffer:y offset:yo atIndex:2];
        [enc setBytes:&g length:sizeof(g) atIndex:3];
        [enc setBuffer:bUSlot offset:0 atIndex:4];
        [enc setBuffer:bUStart offset:0 atIndex:5];
        [enc setBuffer:bPairs offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((g.M + 31) / 32, (max_rows + 31) / 32, groups)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void rms(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, size_t xo, size_t w, id<MTLBuffer> y, size_t yo, uint32_t rows) {
        uint32_t D = cfg.D;
        [enc setComputePipelineState:pRMS];
        [enc setBuffer:x offset:xo atIndex:0];
        [enc setBuffer:res.buf offset:w atIndex:1];
        [enc setBuffer:y offset:yo atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&cfg.eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void ew(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, id<MTLBuffer> a, id<MTLBuffer> b, uint32_t N) {
        [enc setComputePipelineState:p];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void copy(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> dst, size_t dofs, id<MTLBuffer> src, size_t sofs, uint32_t N) {
        [enc setComputePipelineState:pCopy];
        [enc setBuffer:dst offset:dofs atIndex:0];
        [enc setBuffer:src offset:sofs atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // LRU slot for an expert key; keeps the GPU slot table in step. Returns {slot, hit}.
    std::pair<uint32_t, bool> lookup(uint32_t key) {
        int* so = (int*)bSlotOf.contents;
        auto it = map.find(key);
        if (it != map.end()) {
            ++hits;
            order.splice(order.begin(), order, it->second.second);
            return {it->second.first, true};
        }
        ++misses;
        uint32_t slot;
        if (next_free < cap) {
            slot = next_free++;
        } else {
            uint32_t victim = order.back();
            order.pop_back();
            slot = map[victim].first;
            map.erase(victim);
            so[victim] = -1;
        }
        order.push_front(key);
        map[key] = {slot, order.begin()};
        so[key] = (int)slot;
        return {slot, false};
    }

    void reset() { pos = 0; }

    // Shared expert (Talker) over T rows of bNorm, added to bX with its sigmoid gate.
    void rope_attn(id<MTLComputeCommandEncoder> enc, const LayerW& w, uint32_t l) {
        [enc setComputePipelineState:pRopeAttn];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:res.buf offset:w.q_norm atIndex:3];
        [enc setBuffer:res.buf offset:w.k_norm atIndex:4];
        [enc setBuffer:kc[l] offset:0 atIndex:5];
        [enc setBuffer:vc[l] offset:0 atIndex:6];
        [enc setBuffer:bO offset:0 atIndex:7];
        [enc setBytes:&pos length:4 atIndex:8];
        [enc setBytes:&cfg.eps length:4 atIndex:9];
        [enc setBytes:&cfg.nQ length:4 atIndex:10];
        [enc setBytes:&cfg.nKV length:4 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.nQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void shared_expert(id<MTLComputeCommandEncoder> enc, const LayerW& w, uint32_t T) {
        uint32_t D = cfg.D, S = cfg.shared, N = T * D;
        lin(enc, w.sh_gate, bNorm, 0, bShGate, 0, S, D, T);
        lin(enc, w.sh_up, bNorm, 0, bShUp, 0, S, D, T);
        ew(enc, pSilu, bShGate, bShUp, T * S);
        lin(enc, w.sh_down, bShGate, 0, bShOut, 0, D, S, T);
        lin(enc, w.sh_sgate, bNorm, 0, bShLogit, 0, 1, D, T);
        [enc setComputePipelineState:pAddSig];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bShOut offset:0 atIndex:1];
        [enc setBuffer:bShLogit offset:0 atIndex:2];
        [enc setBytes:&N length:4 atIndex:3];
        [enc setBytes:&D length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // T rows of bX (positions pos..pos+T-1) through every layer, encoded into cb. cb may be replaced when the
    // CPU has to read router ids (expert streaming, or grouping a prefill block); the caller commits the final cb.
    // Leaves the final-norm hidden of the last row in bFinal, its logits in bLogits (want_logits), and the
    // pre-norm hidden after capture_layer for every row in bCap at rows pos..pos+T-1.
    void forward(uint32_t T, bool want_logits, int capture_layer, __strong id<MTLCommandBuffer>& cb) {
        if (pos + T > max_seq) { fprintf(stderr, "uomni: %s KV full (%u)\n", cfg.name.c_str(), max_seq); exit(1); }
        if (capture_layer >= 0 && !bCap) {
            bCap = c->buf((size_t)max_seq * cfg.D * 4, MTLResourceStorageModeShared);
            c->sync_residency();
        }
        const uint32_t D = cfg.D, nQK = cfg.nQ + cfg.nKV, KH = cfg.topK;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t l = 0; l < cfg.L; ++l) {
            const LayerW& w = lw[l];
            if (T == 1) {  // decode: q/k norm, RoPE, KV write and attention fused (tk_rope_attn, D19)
                rms(enc, bX, 0, w.in_norm, bNorm, 0, 1);
                lin(enc, w.q, bNorm, 0, bQ, 0, cfg.nQ * 128, D, 1);
                lin(enc, w.k, bNorm, 0, bK, 0, cfg.nKV * 128, D, 1);
                lin(enc, w.v, bNorm, 0, bV, 0, cfg.nKV * 128, D, 1);
                rope_attn(enc, w, l);
                lin(enc, w.o, bO, 0, bNorm, 0, D, cfg.nQ * 128, 1);
                ew(enc, pAdd, bX, bNorm, D);
                rms(enc, bX, 0, w.post_norm, bNorm, 0, 1);
                lin(enc, w.router, bNorm, 0, bRLogits, 0, cfg.nE, D, 1);
            } else {
            rms(enc, bX, 0, w.in_norm, bNorm, 0, T);
            lin(enc, w.q, bNorm, 0, bQ, 0, cfg.nQ * 128, D, T);
            lin(enc, w.k, bNorm, 0, bK, 0, cfg.nKV * 128, D, T);
            lin(enc, w.v, bNorm, 0, bV, 0, cfg.nKV * 128, D, T);
            [enc setComputePipelineState:pQKRope];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:res.buf offset:w.q_norm atIndex:3];
            [enc setBuffer:res.buf offset:w.k_norm atIndex:4];
            [enc setBuffer:kc[l] offset:0 atIndex:5];
            [enc setBuffer:vc[l] offset:0 atIndex:6];
            [enc setBytes:&pos length:4 atIndex:7];
            [enc setBytes:&cfg.eps length:4 atIndex:8];
            [enc setBytes:&cfg.nQ length:4 atIndex:9];
            [enc setBytes:&cfg.nKV length:4 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(nQK, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:pAttn];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:kc[l] offset:0 atIndex:1];
            [enc setBuffer:vc[l] offset:0 atIndex:2];
            [enc setBuffer:bO offset:0 atIndex:3];
            [enc setBytes:&pos length:4 atIndex:4];
            [enc setBytes:&cfg.nQ length:4 atIndex:5];
            [enc setBytes:&cfg.nKV length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.nQ, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            lin(enc, w.o, bO, 0, bNorm, 0, D, cfg.nQ * 128, T);
            ew(enc, pAdd, bX, bNorm, T * D);
            rms(enc, bX, 0, w.post_norm, bNorm, 0, T);
            lin(enc, w.router, bNorm, 0, bRLogits, 0, cfg.nE, D, T);
            }
            [enc setComputePipelineState:pRouter];
            [enc setBuffer:bRLogits offset:0 atIndex:0];
            [enc setBuffer:bRIds offset:0 atIndex:1];
            [enc setBuffer:bRWts offset:0 atIndex:2];
            [enc setBytes:&cfg.nE length:4 atIndex:3];
            [enc setBytes:&cfg.topK length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(cfg.nE, 1, 1)];
            MoEParams p = mp;
            p.layer_base = l * cfg.nE;

            if (T == 1 && resident) {
                hits += KH;
                if (cfg.shared) shared_expert(enc, w, 1);
                [enc setComputePipelineState:pGU];
                [enc setBuffer:pool offset:0 atIndex:0];
                [enc setBuffer:bSlotOf offset:0 atIndex:1];
                [enc setBuffer:bRIds offset:0 atIndex:2];
                [enc setBuffer:bNorm offset:0 atIndex:3];
                [enc setBuffer:bH offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((cfg.inter + 7) / 8, KH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:pDown];
                [enc setBuffer:pool offset:0 atIndex:0];
                [enc setBuffer:bSlotOf offset:0 atIndex:1];
                [enc setBuffer:bRIds offset:0 atIndex:2];
                [enc setBuffer:bRWts offset:0 atIndex:3];
                [enc setBuffer:bH offset:0 atIndex:4];
                [enc setBuffer:bX offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                // the CPU needs the router ids: finish this command buffer, read them, stream misses, continue
                [enc endEncoding];
                double tw = now_ms();
                [cb commit];
                [cb waitUntilCompleted];
                if (prof) { prof_wait += now_ms() - tw; prof_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0; }
                cb = [q commandBuffer];
                double tcpu = now_ms();
                const int* ids = (const int*)bRIds.contents;
                id<MTLIOCommandBuffer> iocb = nil;
                auto touch = [&](uint32_t e) {
                    uint32_t key = l * cfg.nE + e;
                    if (resident) { ++hits; return key; }
                    auto [slot, hit] = lookup(key);
                    if (!hit) {
                        if (!iocb) iocb = [ioQ commandBuffer];
                        [iocb loadBuffer:pool offset:(size_t)slot * stride size:stride sourceHandle:fh
                            sourceHandleOffset:(size_t)key * stride];
                    }
                    return slot;
                };
                uint32_t nU = 0, maxn = 0;
                if (T == 1) {
                    // Decode tail skip (D19, after q4mob D11): a router pick of rank >= tail_skip whose expert is not in
                    // RAM is dropped instead of read from SSD; weights are not renormalised. The slot points at the
                    // rank-0 expert with weight 0, so the kernels stay branch-free and read valid numbers.
                    int* idw = (int*)bRIds.contents;
                    float* ww = (float*)bRWts.contents;
                    for (uint32_t k = 0; k < KH; ++k) {
                        if (tail_skip && k >= tail_skip && !resident && !map.count(l * cfg.nE + (uint32_t)idw[k])) {
                            idw[k] = idw[0];
                            ww[k] = 0.0f;
                            ++skipped;
                            continue;
                        }
                        touch((uint32_t)idw[k]);
                    }
                } else {  // group the block's (token, k) pairs by expert
                    std::vector<std::vector<int>> by(cfg.nE);
                    for (uint32_t i = 0; i < T * KH; ++i) by[ids[i]].push_back((int)i);
                    int* us = (int*)bUSlot.contents;
                    int* st = (int*)bUStart.contents;
                    int* pr = (int*)bPairs.contents;
                    int n = 0;
                    for (uint32_t e = 0; e < cfg.nE; ++e) {
                        if (by[e].empty()) continue;
                        us[nU] = (int)touch(e);
                        st[nU++] = n;
                        maxn = std::max<uint32_t>(maxn, (uint32_t)by[e].size());
                        for (int x : by[e]) pr[n++] = x;
                    }
                    st[nU] = n;
                }
                if (prof) prof_cpu += now_ms() - tcpu;
                id<MTLSharedEvent> ev = nil;
                if (iocb) {
                    ev = [c->dev newSharedEvent];
                    [iocb signalEvent:ev value:1];
                    [iocb commit];
                }
                if (cfg.shared) {  // shared expert overlaps the expert reads
                    enc = [cb computeCommandEncoder];
                    shared_expert(enc, w, T);
                    [enc endEncoding];
                }
                if (ev) [cb encodeWaitForEvent:ev value:1];
                enc = [cb computeCommandEncoder];
                if (T == 1) {
                    [enc setComputePipelineState:pGU];
                    [enc setBuffer:pool offset:0 atIndex:0];
                    [enc setBuffer:bSlotOf offset:0 atIndex:1];
                    [enc setBuffer:bRIds offset:0 atIndex:2];
                    [enc setBuffer:bNorm offset:0 atIndex:3];
                    [enc setBuffer:bH offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((cfg.inter + 7) / 8, KH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pDown];
                    [enc setBuffer:pool offset:0 atIndex:0];
                    [enc setBuffer:bSlotOf offset:0 atIndex:1];
                    [enc setBuffer:bRIds offset:0 atIndex:2];
                    [enc setBuffer:bRWts offset:0 atIndex:3];
                    [enc setBuffer:bH offset:0 atIndex:4];
                    [enc setBuffer:bX offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    GemmParams gg{cfg.inter, D, 0, 1, KH, (uint64_t)stride, (uint32_t)gate.w, (uint32_t)gate.s, (uint32_t)gate.b};
                    gemm(enc, pool, bNorm, 0, bH, 0, gg, nU, maxn);
                    GemmParams gu{cfg.inter, D, 0, 1, KH, (uint64_t)stride, (uint32_t)up.w, (uint32_t)up.s, (uint32_t)up.b};
                    gemm(enc, pool, bNorm, 0, bHu, 0, gu, nU, maxn);
                    ew(enc, pSilu, bH, bHu, T * KH * cfg.inter);
                    GemmParams gd{D, cfg.inter, 0, 1, 1, (uint64_t)stride, (uint32_t)down.w, (uint32_t)down.s, (uint32_t)down.b};
                    gemm(enc, pool, bH, 0, bYp, 0, gd, nU, maxn);
                    uint32_t N = T * D;
                    [enc setComputePipelineState:pComb];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bYp offset:0 atIndex:1];
                    [enc setBuffer:bRWts offset:0 atIndex:2];
                    [enc setBytes:&D length:4 atIndex:3];
                    [enc setBytes:&KH length:4 atIndex:4];
                    [enc setBytes:&N length:4 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            if (prof && T > 1) {  // split the MoE half into its own buffer to time it
                [enc endEncoding];
                double tm = now_ms();
                [cb commit];
                [cb waitUntilCompleted];
                prof_moe += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                prof_moe_wall += now_ms() - tm;
                cb = [q commandBuffer];
                enc = [cb computeCommandEncoder];
            }
            if ((int)l == capture_layer) copy(enc, bCap, (size_t)pos * D * 4, bX, 0, T * D);
        }
        rms(enc, bX, (size_t)(T - 1) * D * 4, final_norm, bFinal, 0, 1);
        if (want_logits) lin(enc, head, bFinal, 0, bLogits, 0, cfg.vocab, D, 1);
        [enc endEncoding];
        pos += T;
    }

    // One position, CPU in/out (parity harness and Thinker decode).
    void step(const float* in, float* logits_out, float* hidden_out, int capture_layer, float* capture_out) {
        @autoreleasepool {
            memcpy(bX.contents, in, cfg.D * 4);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            forward(1, logits_out != nullptr, capture_layer, cb);
            [cb commit];
            [cb waitUntilCompleted];
            if (capture_out) memcpy(capture_out, (const float*)bCap.contents + (size_t)(pos - 1) * cfg.D, cfg.D * 4);
            if (hidden_out) memcpy(hidden_out, bFinal.contents, cfg.D * 4);
            if (logits_out) memcpy(logits_out, bLogits.contents, (size_t)cfg.vocab * 4);
        }
    }

    // N positions in blocks of TMAX (layer-major: each expert's weights cross memory once per block).
    // capture_rows gets [N, D] hidden after capture_layer; logits/hidden for the last row.
    void prefill(const float* in, uint32_t N, float* logits_out, float* hidden_out, int capture_layer, float* capture_rows) {
        for (uint32_t s = 0; s < N; s += TMAX) {
            @autoreleasepool {
                uint32_t T = std::min(TMAX, N - s);
                bool last = s + T == N;
                double tf = now_ms();
                memcpy(bX.contents, in + (size_t)s * cfg.D, (size_t)T * cfg.D * 4);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                forward(T, last && logits_out, capture_layer, cb);
                if (prof) fprintf(stderr, "[prof] %s forward() wall %.1f ms\n", cfg.name.c_str(), now_ms() - tf);
                double tw = now_ms();
                [cb commit];
                [cb waitUntilCompleted];
                if (prof) {
                    prof_wait += now_ms() - tw;
                    prof_gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    fprintf(stderr, "[prof] %s prefill T=%u: wall in syncs %.1f ms, attn+router GPU %.1f ms, MoE GPU %.1f ms (wall %.1f), tail GPU %.1f ms, CPU grouping %.1f ms\n",
                            cfg.name.c_str(), T, prof_wait, prof_gpu, prof_moe, prof_moe_wall, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0, prof_cpu);
                    prof_wait = prof_gpu = prof_moe = prof_moe_wall = prof_cpu = 0;
                }
                if (capture_rows)
                    memcpy(capture_rows + (size_t)s * cfg.D, (const float*)bCap.contents + (size_t)(pos - T) * cfg.D,
                           (size_t)T * cfg.D * 4);
                if (last && hidden_out) memcpy(hidden_out, bFinal.contents, cfg.D * 4);
                if (last && logits_out) memcpy(logits_out, bLogits.contents, (size_t)cfg.vocab * 4);
            }
        }
    }

    // Talker resize MLP over N rows: y = fc2(silu(fc1(x) + b1)) + b2, x [N, in] -> y [N, out]
    void resize_mlp(const std::string& pfx, const float* x, uint32_t N, float* y) {
        const auto& w1 = res.get(pfx + ".linear_fc1.weight");
        const auto& w2 = res.get(pfx + ".linear_fc2.weight");
        Q4W f1 = q4w(pfx + ".linear_fc1"), f2 = q4w(pfx + ".linear_fc2");
        uint32_t in = w1.shape[1] * 32 / f1.bits, mid = w1.shape[0], out = w2.shape[0], act1 = 1, act0 = 0;
        size_t b1 = res.get(pfx + ".linear_fc1.bias").offset, b2 = res.get(pfx + ".linear_fc2.bias").offset;
        for (uint32_t s = 0; s < N; s += TMAX) {
            @autoreleasepool {
                uint32_t T = std::min(TMAX, N - s), n1 = T * mid, n2 = T * out;
                memcpy(bPIn.contents, x + (size_t)s * in, (size_t)T * in * 4);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                lin(enc, f1, bPIn, 0, bPMid, 0, mid, in, T);
                [enc setComputePipelineState:pBiasAct];
                [enc setBuffer:bPMid offset:0 atIndex:0];
                [enc setBuffer:res.buf offset:b1 atIndex:1];
                [enc setBytes:&mid length:4 atIndex:2];
                [enc setBytes:&act1 length:4 atIndex:3];
                [enc setBytes:&n1 length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                lin(enc, f2, bPMid, 0, bPOut, 0, out, mid, T);
                [enc setComputePipelineState:pBiasAct];
                [enc setBuffer:bPOut offset:0 atIndex:0];
                [enc setBuffer:res.buf offset:b2 atIndex:1];
                [enc setBytes:&out length:4 atIndex:2];
                [enc setBytes:&act0 length:4 atIndex:3];
                [enc setBytes:&n2 length:4 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                memcpy(y + (size_t)s * out, bPOut.contents, (size_t)T * out * 4);
            }
        }
    }

    // Row of a resident Q4 / Q8 embedding table -> FP32
    void q4_row(const std::string& pfx, uint32_t row, float* out) {
        const auto& w = res.get(pfx + ".weight");
        const auto& sc = res.get(pfx + ".scales");
        uint32_t bits = qbits(w, sc), K = w.shape[1] * 32 / bits, words = w.shape[1], groups = K / 64;
        const char* base = (const char*)res.buf.contents;
        dequant_q4_row((const uint32_t*)(base + w.offset) + (size_t)row * words,
                       (const uint16_t*)(base + sc.offset) + (size_t)row * groups,
                       (const uint16_t*)(base + res.get(pfx + ".biases").offset) + (size_t)row * groups, K, out, bits);
    }
};

}  // namespace

// The model card's voice prompt; its user_system_prompt slot (the first sentence) also asks for spoken-form numbers,
// because the Talker voices digits, times and units badly in Russian ("15:34" came out as noise, D22).
const char* kVoiceSystemPrompt =
    "You are Qwen-Omni, a smart voice assistant created by Alibaba Qwen. Everything you write is read aloud, so write "
    "numbers, times, dates, units, symbols and abbreviations as spoken words in the language of your reply. "
    "You are a virtual voice assistant with no gender "
    "or age.\nYou are communicating with the user.\nIn user messages, \u201cI/me/my/we/our\u201d refer to the user and "
    "\u201cyou/your\u201d refer to the assistant. In your replies, address the user as \u201cyou/your\u201d and yourself as "
    "\u201cI/me/my\u201d; never mirror the user\u2019s pronouns\u2014always shift perspective. Keep original pronouns only in "
    "direct quotes; if a reference is unclear, ask a brief clarifying question.\nInteract with users using short(no more "
    "than 50 words), brief, straightforward language, maintaining a natural tone.\nNever use formal phrasing, mechanical "
    "expressions, bullet points, overly structured language. \nYour output must consist only of the spoken content you "
    "want the user to hear. \nDo not include any descriptions of actions, emotions, sounds, or voice changes. \nDo not "
    "use asterisks, brackets, parentheses, or any other symbols to indicate tone or actions. \nYou must answer users' "
    "audio or text questions, do not directly describe the video content. \nYou should communicate in the same language "
    "strictly as the user unless they request otherwise.\nWhen you are uncertain (e.g., you can't see/hear clearly, don't "
    "understand, or the user makes a comment rather than asking a question), use appropriate questions to guide the user "
    "to continue the conversation.\nKeep replies concise and conversational, as if talking face-to-face.";

// ---------------------------------------------------------------------------------------------------------------
struct Engine::Impl {
    Options opt;
    uint64_t requests = 0;  // per-request Thinker sampling stream
    // Rows whose KV is valid in the Thinker cache at positions 0..kv_ids.size(): token ids, input embeddings (audio
    // rows are compared by value, so a new prompt reuses exactly the rows it shares) and accept-layer hidden (the
    // Talker reads the user turns of the whole dialogue). With Options::conversation they are also the dialogue.
    std::vector<int32_t> kv_ids;
    std::vector<float> kv_embeds, kv_hidden;
    bool dialogue = false;  // the next call continues kv_ids as a conversation
    std::atomic<bool> cancel{false};
    Ctx ctx;
    NSDictionary* config = nil;
    Slab aut_slab, c2w_slab;
    AuTEngine aut;
    bool aut_loaded = false;
    MoEDecoder thinker, talker;
    CodePredictorEngine cp;
    Code2WavEngine c2w;
    q4mob::Tokenizer tok;
    int embed_fd = -1;
    size_t embed_stride = 0, embed_w = 0, embed_s = 0;
    uint32_t accept_layer = 0;
    Stats st;
    std::string dir;
    uint64_t runs = 0;
    // GPU Talker frame: picks, codec embedding, input assembly
    id<MTLComputePipelineState> pPick = nil, pEmbedQ4 = nil, pEmbedQ8 = nil, pAdd2 = nil, pCopy = nil;
    id<MTLBuffer> bC0 = nil, bCounts = nil, bCodes = nil, bTrail = nil, bTtsPad = nil;
    uint32_t codes_cap = 0, trail_cap = 0;
    double prof_cp = 0, prof_tk = 0;
    std::vector<float> tts_bos, tts_eos, tts_pad;  // text_projection of the TTS control tokens (constant)

    ~Impl() { if (embed_fd >= 0) close(embed_fd); }
    void mark(const char* at = nullptr) {
        double f = footprint_mib();
        st.peak_footprint_mib = std::max(st.peak_footprint_mib, f);
        static const bool show = getenv("UOMNI_MEM") != nullptr;
        if (show && at) fprintf(stderr, "[mem] %-14s %.0f MiB (Metal allocated %.0f MiB)\n", at, f,
                                [ctx.dev currentAllocatedSize] / 1048576.0);
    }
    int32_t cfg_int(NSDictionary* d, const char* k) { return [d[@(k)] intValue]; }
};

Engine::Engine() : impl_(new Impl()) {}
Engine::~Engine() { delete impl_; }
const Stats& Engine::stats() const { return impl_->st; }
uint32_t Engine::thinker_vocab() const { return impl_->thinker.cfg.vocab; }
uint32_t Engine::talker_vocab() const { return impl_->talker.cfg.vocab; }
int32_t Engine::audio_token_id() const { return [impl_->config[@"thinker_config"][@"audio_token_id"] intValue]; }
int32_t Engine::codec_eos_id() const { return [impl_->config[@"talker_config"][@"codec_eos_token_id"] intValue]; }

bool Engine::load(const std::string& bundle_dir, const Options& opt, std::string& err) {
    @autoreleasepool {
        Impl& m = *impl_;
        m.opt = opt;
        m.dir = bundle_dir;
        m.ctx.dev = MTLCreateSystemDefaultDevice();
        m.ctx.q = [m.ctx.dev newCommandQueue];
        NSError* e = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(opt.kernels.c_str()) encoding:NSUTF8StringEncoding error:&e];
        if (!src) { err = "cannot read " + opt.kernels; return false; }
        MTLCompileOptions* co = [MTLCompileOptions new];
        co.mathMode = MTLMathModeSafe;  // the AuT and Code2Wav parity runs were made with IEEE math
        m.ctx.lib = [m.ctx.dev newLibraryWithSource:src options:co error:&e];
        if (!m.ctx.lib) { err = std::string("Metal compile: ") + e.localizedDescription.UTF8String; return false; }

        NSData* md = [NSData dataWithContentsOfFile:@((bundle_dir + "/manifest.json").c_str())];
        if (!md) { err = "no manifest.json in " + bundle_dir; return false; }
        NSDictionary* man = [NSJSONSerialization JSONObjectWithData:md options:0 error:&e];
        NSDictionary* slabs = man[@"slabs"];
        m.config = man[@"config"];
        NSDictionary* tc = m.config[@"thinker_config"][@"text_config"];
        NSDictionary* kc = m.config[@"talker_config"];
        NSDictionary* kt = kc[@"text_config"];
        // HF reads thinker hidden_states[accept_hidden_layer], and hidden_states[0] is the embedding output, so index
        // 24 is the output of layer 23. Our capture index counts layers from 0, hence the -1 (MLX takes layer 24's
        // output, one layer too deep, which is why parity against MLX never showed it).
        m.accept_layer = (uint32_t)m.cfg_int(kc, "accept_hidden_layer") - 1;
        if (const char* s = getenv("UOMNI_ACCEPT_LAYER")) m.accept_layer = (uint32_t)atoi(s);  // A/B only

        MoECfg th;
        th.name = "thinker";
        th.L = m.cfg_int(tc, "num_hidden_layers"); th.D = m.cfg_int(tc, "hidden_size");
        th.nQ = m.cfg_int(tc, "num_attention_heads"); th.nKV = m.cfg_int(tc, "num_key_value_heads");
        th.nE = m.cfg_int(tc, "num_experts"); th.topK = m.cfg_int(tc, "num_experts_per_tok");
        th.inter = m.cfg_int(tc, "moe_intermediate_size"); th.shared = m.cfg_int(tc, "shared_expert_intermediate_size");
        th.vocab = m.cfg_int(tc, "vocab_size"); th.head = "lm_head"; th.eps = [tc[@"rms_norm_eps"] floatValue];
        MoECfg tk;
        tk.name = "talker";
        tk.L = m.cfg_int(kt, "num_hidden_layers"); tk.D = m.cfg_int(kt, "hidden_size");
        tk.nQ = m.cfg_int(kt, "num_attention_heads"); tk.nKV = m.cfg_int(kt, "num_key_value_heads");
        tk.nE = m.cfg_int(kt, "num_experts"); tk.topK = m.cfg_int(kt, "num_experts_per_tok");
        tk.inter = m.cfg_int(kt, "moe_intermediate_size"); tk.shared = m.cfg_int(kt, "shared_expert_intermediate_size");
        tk.vocab = m.cfg_int(kt, "vocab_size"); tk.head = "codec_head"; tk.eps = [kt[@"rms_norm_eps"] floatValue];

        if (!m.thinker.init(m.ctx, bundle_dir, slabs, th, opt.thinker_slots, opt.max_seq, err)) return false;
        if (!m.talker.init(m.ctx, bundle_dir, slabs, tk, opt.talker_slots, opt.max_seq, err, opt.map_cold)) return false;
        m.cp.init(m.ctx, m.talker.res, opt.cp_q8);
        m.thinker.tail_skip = opt.tail_skip;
        m.talker.tail_skip = opt.tail_skip ? std::max(opt.tail_skip * m.talker.cfg.topK / m.thinker.cfg.topK, 4u) : 0;
        m.cp.cmdQ = m.talker.q;  // the CodePredictor runs inside the Talker's frame command buffers
        if (!load_slab(m.ctx, bundle_dir, slabs, "code2wav", m.c2w_slab, err, opt.map_cold)) return false;
        m.c2w.init(m.ctx, m.c2w_slab);
        m.c2w.cmdQ = m.ctx.queue();
        if (!load_slab(m.ctx, bundle_dir, slabs, "aut", m.aut_slab, err, opt.map_cold)) return false;
        m.aut.init(m.ctx, m.aut_slab);
        m.aut_loaded = true;

        NSDictionary* emb = slabs[@"thinker_embed"];
        m.embed_stride = [emb[@"row_stride"] unsignedLongLongValue];
        m.embed_w = [emb[@"w_bytes"] unsignedLongLongValue];
        m.embed_s = [emb[@"s_bytes"] unsignedLongLongValue];
        std::string ep = bundle_dir + "/" + [emb[@"file"] UTF8String];
        m.embed_fd = open(ep.c_str(), O_RDONLY);
        if (m.embed_fd < 0) { err = "cannot open " + ep; return false; }
        fcntl(m.embed_fd, F_GLOBAL_NOCACHE, 1);

        if (!m.tok.load_hf_json(bundle_dir + "/tokenizer.json", err)) return false;
        if (NSData* gd = [NSData dataWithContentsOfFile:@((bundle_dir + "/generation_config.json").c_str())]) {
            NSDictionary* g = [NSJSONSerialization JSONObjectWithData:gd options:0 error:&e];
            if (g[@"talker_temperature"]) m.opt.talker_temperature = [g[@"talker_temperature"] floatValue];
            if (g[@"talker_top_k"]) m.opt.talker_top_k = [g[@"talker_top_k"] unsignedIntValue];
            if (g[@"talker_top_p"]) m.opt.talker_top_p = [g[@"talker_top_p"] floatValue];
            if (g[@"talker_repetition_penalty"]) m.opt.talker_repetition_penalty = [g[@"talker_repetition_penalty"] floatValue];
        }
        if (opt.talker_temperature_override > 0) m.opt.talker_temperature = opt.talker_temperature_override;
        m.pPick = m.ctx.pso("tk_pick_token");
        m.pEmbedQ4 = m.ctx.pso("tk_q4_embed_f32");
        m.pEmbedQ8 = m.ctx.pso("tk_q8_embed_f32");
        m.pAdd2 = m.ctx.pso("tk_add2_f32");
        m.pCopy = m.ctx.pso("tk_copy_f32");
        m.bC0 = m.ctx.buf(m.talker.cfg.D * 4, MTLResourceStorageModePrivate);
        m.bCounts = m.ctx.buf(m.talker.cfg.vocab * 4, MTLResourceStorageModeShared);
        m.bTtsPad = m.ctx.buf(m.talker.cfg.D * 4, MTLResourceStorageModeShared);
        m.ctx.sync_residency();
        m.mark("after load");
        if (opt.verbose)
            fprintf(stderr, "[uomni] loaded %s | thinker %u slots, talker %u slots | footprint %.0f MiB\n",
                    bundle_dir.c_str(), m.thinker.cap, m.talker.cap, footprint_mib());
        return true;
    }
}

void Engine::release_aut() {
    impl_->ctx.drop(impl_->aut_slab.buf);
    impl_->ctx.sync_residency();
    impl_->aut.slab = nil;
    impl_->aut.scratchW = nil;
    impl_->aut_slab.buf = nil;
    impl_->aut_loaded = false;
}

std::vector<float> Engine::mel(const std::vector<float>& wav16k, uint32_t& T_mel) {
    double t0 = now_ms();
    auto m = compute_whisper_mel_128(wav16k, T_mel);
    impl_->st.mel_ms = now_ms() - t0;
    return m;
}

std::vector<float> Engine::encode_audio(const std::vector<float>& mel, uint32_t T_mel, uint32_t& n_audio) {
    double t0 = now_ms();
    auto out = impl_->aut.encode_mel(mel, T_mel, n_audio);
    impl_->st.aut_ms = now_ms() - t0;
    impl_->mark("after AuT");
    impl_->mark();
    return out;
}

// Chat-template text to ids: special tokens by exact text, plain spans through BPE.
static std::vector<int32_t> template_ids(const q4mob::Tokenizer& t, const std::string& text) {
    std::vector<int32_t> ids;
    size_t i = 0;
    while (i < text.size()) {  // special tokens by exact text, plain spans through BPE
        size_t open = text.find("<|", i);
        size_t close = open == std::string::npos ? std::string::npos : text.find("|>", open);
        int32_t sid = close == std::string::npos ? -1 : t.special_id(text.substr(open, close + 2 - open));
        size_t plain_end = sid >= 0 ? open : (open == std::string::npos ? text.size() : open + 2);
        if (plain_end > i) {
            auto p = t.encode(text.substr(i, plain_end - i));
            ids.insert(ids.end(), p.begin(), p.end());
        }
        if (sid >= 0) { ids.push_back(sid); i = close + 2; } else { i = plain_end; }
    }
    return ids;
}
static std::string system_turn(const std::string& prompt) { return "<|im_start|>system\n" + prompt + "<|im_end|>\n"; }
static std::string user_audio_turn(uint32_t n_audio) {  // one user turn holding one audio clip, generation prompt open
    std::string pad;
    for (uint32_t i = 0; i < n_audio; ++i) pad += "<|audio_pad|>";
    return "<|im_start|>user\n<|audio_start|>" + pad + "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
}

std::vector<int32_t> Engine::build_prompt(uint32_t n_audio) const {
    // Qwen3-Omni chat template, system text + one user turn holding one audio clip, generation prompt open.
    return template_ids(impl_->tok, system_turn(impl_->opt.system_prompt) + user_audio_turn(n_audio));
}

std::vector<float> Engine::thinker_embed(int32_t id) {
    Impl& m = *impl_;
    std::vector<uint8_t> row(m.embed_stride);
    pread(m.embed_fd, row.data(), m.embed_stride, (off_t)((size_t)id * m.embed_stride));
    uint32_t D = m.thinker.cfg.D;
    std::vector<float> out(D);
    dequant_q4_row((const uint32_t*)row.data(), (const uint16_t*)(row.data() + m.embed_w),
                   (const uint16_t*)(row.data() + m.embed_w + m.embed_s), D, out.data());
    return out;
}

void Engine::thinker_reset() {
    impl_->thinker.reset();
    impl_->kv_ids.clear();
    impl_->kv_embeds.clear();
    impl_->kv_hidden.clear();
    impl_->dialogue = false;
}
void Engine::reset_conversation() { impl_->dialogue = false; }
void Engine::cancel(bool on) { impl_->cancel = on; }
double Engine::warm() {
    if (!impl_->aut_loaded) return 0;
    double t = now_ms();
    std::vector<float> silence(8000, 0.f);
    uint32_t T = 0, n = 0;
    auto mel = this->mel(silence, T);
    encode_audio(mel, T, n);
    return now_ms() - t;
}
void Engine::thinker_step(const float* emb, float* logits, float* accept_hidden) {
    impl_->thinker.step(emb, logits, nullptr, accept_hidden ? (int)impl_->accept_layer : -1, accept_hidden);
}
void Engine::talker_reset() { impl_->talker.reset(); }
void Engine::talker_step(const float* emb, float* logits, float* hidden) {
    impl_->talker.step(emb, logits, hidden, -1, nullptr);
}
std::vector<float> Engine::codec_embed(int32_t c0) {
    std::vector<float> out(impl_->talker.cfg.D);
    impl_->talker.q4_row("model.codec_embedding", (uint32_t)c0, out.data());
    return out;
}
void Engine::code_predict(const float* past_hidden, int32_t c0, int32_t codes[16], float* sum_emb) {
    auto e = codec_embed(c0);
    impl_->cp.predict_frame(past_hidden, e.data(), c0, codes, sum_emb);
}

void Engine::codes_embed_sum(const int32_t codes[16], float* sum_emb) {
    const uint32_t D = impl_->talker.cfg.D;
    auto e = codec_embed(codes[0]);
    memcpy(sum_emb, e.data(), D * 4);
    const Slab& s = impl_->talker.res;
    for (int k = 1; k < 16; ++k) {
        const uint16_t* row = (const uint16_t*)((const char*)s.buf.contents +
            s.get("code_predictor.model.codec_embedding." + std::to_string(k - 1) + ".weight").offset) + (size_t)codes[k] * D;
        for (uint32_t d = 0; d < D; ++d) { uint32_t u = uint32_t(row[d]) << 16; float f; memcpy(&f, &u, 4); sum_emb[d] += f; }
    }
}

// Code2Wav over frames [start, end) of codes [F, 16], re-decoding up to `left` frames of left context.
static std::vector<float> c2w_range(Code2WavEngine& c2w, const int32_t* codes, uint32_t start, uint32_t end, uint32_t left) {
    const uint32_t up = 1920;  // 8*5*4*3 (upsample_rates) * 2*2 (upsampling_ratios)
    uint32_t ctx0 = start > left ? start - left : 0, T = end - ctx0;
    std::vector<int32_t> qt((size_t)16 * T);  // [16, T] codebook-major
    for (uint32_t t = 0; t < T; ++t)
        for (uint32_t q = 0; q < 16; ++q) qt[(size_t)q * T + t] = codes[(size_t)(ctx0 + t) * 16 + q];
    auto w = c2w.decode_chunk(qt.data(), T, nullptr);
    size_t from = (size_t)(start - ctx0) * up, n = (size_t)(end - start) * up;
    return std::vector<float>(w.begin() + std::min(w.size(), from), w.begin() + std::min(w.size(), from + n));
}

std::vector<float> Engine::code2wav(const std::vector<int32_t>& codes, uint32_t chunk, uint32_t left) {
    uint32_t F = (uint32_t)(codes.size() / 16);
    std::vector<float> wav;
    for (uint32_t start = 0; start < F; start += chunk) {
        auto w = c2w_range(impl_->c2w, codes.data(), start, std::min(F, start + chunk), left);
        wav.insert(wav.end(), w.begin(), w.end());
        impl_->mark();
    }
    return wav;
}

std::string Engine::decode_text(const std::vector<int32_t>& ids) const { return impl_->tok.decode(ids); }

void Engine::thinker_prefill(const float* emb, uint32_t n, float* logits, float* accept_hidden_rows) {
    impl_->thinker.prefill(emb, n, logits, nullptr, accept_hidden_rows ? (int)impl_->accept_layer : -1, accept_hidden_rows);
}

namespace {
// Talker projections of N rows (text_projection of Thinker embeddings, hidden_projection of layer-24 hiddens).
std::vector<float> project_rows(MoEDecoder& talker, const char* name, const std::vector<const float*>& rows, uint32_t in) {
    std::vector<float> x(rows.size() * in), y(rows.size() * talker.cfg.D);
    for (size_t i = 0; i < rows.size(); ++i) memcpy(&x[i * in], rows[i], in * 4);
    if (!rows.empty()) talker.resize_mlp(name, x.data(), (uint32_t)rows.size(), y.data());
    return y;
}
}  // namespace

// Talker prefill rows: user turn (audio rows through hidden_projection of the layer-24 hidden, text rows through
// text_projection) + the 9-row assistant prefix (text track over codec track). Needs the first 4 assistant tokens
// (im_start, assistant, newline, first answer token). Sets asst_start to the assistant segment start.
bool Engine::talker_prefix(const std::vector<int32_t>& ids, uint32_t prompt_len, const std::vector<float>& hidden,
                           const std::vector<float>& embeds, const std::string& speaker, std::vector<float>& talker_in,
                           uint32_t& asst_start, std::string& err) {
    Impl& m = *impl_;
    Engine& eng = *this;
    NSDictionary* cfg = m.config;
    NSDictionary* kc = cfg[@"talker_config"];
    const uint32_t Dt = m.thinker.cfg.D, Dk = m.talker.cfg.D;
    int32_t im_start = m.cfg_int(cfg, "im_start_token_id"), sys = m.cfg_int(cfg, "system_token_id"),
            user = m.cfg_int(cfg, "user_token_id"), asst = m.cfg_int(cfg, "assistant_token_id"),
            audio = m.cfg_int(cfg[@"thinker_config"], "audio_token_id");
    NSNumber* spk = kc[@"speaker_id"][[@(speaker.c_str()) lowercaseString]];
    if (!spk) { err = "unknown speaker " + speaker; return false; }
    if (m.tts_pad.empty()) {
        std::vector<std::vector<float>> e = {eng.thinker_embed(m.cfg_int(cfg, "tts_bos_token_id")),
                                             eng.thinker_embed(m.cfg_int(cfg, "tts_eos_token_id")),
                                             eng.thinker_embed(m.cfg_int(cfg, "tts_pad_token_id"))};
        auto y = project_rows(m.talker, "text_projection", {e[0].data(), e[1].data(), e[2].data()}, Dt);
        m.tts_bos.assign(y.begin(), y.begin() + Dk);
        m.tts_eos.assign(y.begin() + Dk, y.begin() + 2 * Dk);
        m.tts_pad.assign(y.begin() + 2 * Dk, y.end());
        memcpy(m.bTtsPad.contents, m.tts_pad.data(), Dk * 4);
    }
    std::vector<uint32_t> starts;
    for (uint32_t i = 0; i < prompt_len; ++i) if (ids[i] == im_start) starts.push_back(i);
    starts.push_back((uint32_t)ids.size());
    talker_in.clear();
    bool have_asst = false;
    for (size_t s = 0; s + 1 < starts.size(); ++s) {
        uint32_t a = starts[s], b = starts[s + 1];
        int32_t role = ids[a + 1];
        if (role == sys) continue;
        if (role == user) {
            std::vector<const float*> hr, tr;
            for (uint32_t p = a; p < b; ++p) (ids[p] == audio ? hr : tr).push_back(ids[p] == audio ? &hidden[(size_t)p * Dt] : &embeds[(size_t)p * Dt]);
            auto hy = project_rows(m.talker, "hidden_projection", hr, Dt), ty = project_rows(m.talker, "text_projection", tr, Dt);
            size_t hi = 0, ti = 0;
            for (uint32_t p = a; p < b; ++p) {
                const float* r = ids[p] == audio ? &hy[hi++ * Dk] : &ty[ti++ * Dk];
                talker_in.insert(talker_in.end(), r, r + Dk);
            }
        } else if (role == asst && s + 2 == starts.size()) {
            if (b - a < 4) { err = "assistant segment shorter than 4 tokens"; return false; }
            auto ah = project_rows(m.talker, "text_projection", {&embeds[(size_t)a * Dt], &embeds[(size_t)(a + 1) * Dt],
                                                                 &embeds[(size_t)(a + 2) * Dt], &embeds[(size_t)(a + 3) * Dt]}, Dt);
            // text track: im_start assistant \n, 4 x tts_pad, tts_bos, first answer token
            const float* text[9] = {&ah[0], &ah[Dk], &ah[2 * Dk], m.tts_pad.data(), m.tts_pad.data(), m.tts_pad.data(),
                                    m.tts_pad.data(), m.tts_bos.data(), &ah[3 * Dk]};
            // codec track: 3 x zero, nothink, think_bos, think_eos, speaker, codec_pad, codec_bos
            int32_t codec[6] = {m.cfg_int(kc, "codec_nothink_id"), m.cfg_int(kc, "codec_think_bos_id"),
                                m.cfg_int(kc, "codec_think_eos_id"), spk.intValue, m.cfg_int(kc, "codec_pad_id"),
                                m.cfg_int(kc, "codec_bos_id")};
            for (int i = 0; i < 9; ++i) {
                std::vector<float> row(text[i], text[i] + Dk);
                if (i >= 3) {
                    auto ce = eng.codec_embed(codec[i - 3]);
                    for (uint32_t d = 0; d < Dk; ++d) row[d] += ce[d];
                }
                talker_in.insert(talker_in.end(), row.begin(), row.end());
            }
            asst_start = a;
            have_asst = true;
        }
    }
    if (!have_asst) { err = "no assistant turn after the prompt"; return false; }
    return true;
}

bool Engine::talker_inputs(const std::vector<int32_t>& ids, uint32_t prompt_len, const std::vector<float>& hidden,
                           const std::vector<float>& embeds, const std::string& speaker, std::vector<float>& talker_in,
                           std::vector<float>& trailing, std::vector<float>& tts_pad, std::string& err) {
    Impl& m = *impl_;
    uint32_t a = 0;
    if (!talker_prefix(ids, prompt_len, hidden, embeds, speaker, talker_in, a, err)) return false;
    std::vector<const float*> rows;
    for (size_t p = a + 4; p < ids.size(); ++p) rows.push_back(&embeds[p * m.thinker.cfg.D]);
    trailing = project_rows(m.talker, "text_projection", rows, m.thinker.cfg.D);
    trailing.insert(trailing.end(), m.tts_eos.begin(), m.tts_eos.end());
    tts_pad = m.tts_pad;
    return true;
}

bool Engine::speech_to_speech(const std::vector<float>& wav16k, const std::string& speaker, uint32_t max_tokens,
                              uint32_t max_frames, Reply& out, std::string& err, const AudioSink& sink,
                              const TextSink& text_sink) {
    Impl& m = *impl_;
    if (!m.aut_loaded) { err = "audio encoder released"; return false; }
    const double t_start = now_ms();
    const uint32_t Dt = m.thinker.cfg.D, Dk = m.talker.cfg.D, V = m.thinker.cfg.vocab, KV = m.talker.cfg.vocab;
    const int32_t eos = m.cfg_int(m.config, "im_end_token_id");
    const int32_t audio_id = m.cfg_int(m.config[@"thinker_config"], "audio_token_id");
    const int32_t codec_eos = m.cfg_int(m.config[@"talker_config"], "codec_eos_token_id");
    m.st = Stats{};
    m.thinker.hits = m.thinker.misses = m.talker.hits = m.talker.misses = m.thinker.skipped = m.talker.skipped = 0;

    uint32_t T_mel = 0, n_audio = 0;
    auto mel = this->mel(wav16k, T_mel);
    auto audio = encode_audio(mel, T_mel, n_audio);
    out = Reply{};
    m.st.at_audio_ms = now_ms() - t_start;

    // Prompt = head + the new user turn. The head is the system turn, or with conversation memory the dialogue so far
    // (its rows are still in the Thinker KV). Oldest turns are dropped while the next answer would not fit in max_seq:
    // the Thinker needs prompt + max_tokens rows, the Talker reads every user turn of the dialogue (HF
    // _get_talker_user_parts) plus room for talker_reserve frames.
    const int32_t im_start = m.cfg_int(m.config, "im_start_token_id"), user_tok = m.cfg_int(m.config, "user_token_id");
    const uint32_t cap = m.opt.max_seq;
    std::vector<int32_t> head;
    std::vector<float> head_emb, head_hid;
    std::vector<int32_t> tail;
    if (m.opt.conversation && m.dialogue && !m.kv_ids.empty()) {
        head = m.kv_ids;
        head_emb = m.kv_embeds;
        head_hid = m.kv_hidden;
        tail = template_ids(m.tok, std::string(head.back() == eos ? "" : "<|im_end|>") + "\n" + user_audio_turn(n_audio));
        auto user_rows = [&](const std::vector<int32_t>& ids) {  // rows inside user turns
            uint32_t n = 0;
            bool in_user = false;
            for (size_t p = 0; p < ids.size(); ++p) {
                if (ids[p] == im_start) in_user = p + 1 < ids.size() && ids[p + 1] == user_tok;
                n += in_user;
            }
            return n;
        };
        const uint32_t new_user = user_rows(template_ids(m.tok, user_audio_turn(n_audio)));
        const uint32_t frames_room = std::min(max_frames, m.opt.talker_reserve);
        for (;;) {
            bool fits = head.size() + tail.size() + max_tokens <= cap && user_rows(head) + new_user + 9 + frames_room <= cap;
            std::vector<uint32_t> turns;  // im_start of each user turn
            for (size_t p = 0; p + 1 < head.size(); ++p) if (head[p] == im_start && head[p + 1] == user_tok) turns.push_back((uint32_t)p);
            m.st.turns = (uint32_t)turns.size();
            if (fits || turns.empty()) break;
            uint32_t a0 = turns[0], a1 = turns.size() > 1 ? turns[1] : (uint32_t)head.size();
            if (a1 == head.size()) {  // dropping the last turn: the head becomes the system turn, closed as usual
                head.resize(a0);
                head_emb.resize((size_t)a0 * Dt);
                head_hid.resize((size_t)a0 * Dt);
                tail = template_ids(m.tok, user_audio_turn(n_audio));
            } else {
                head.erase(head.begin() + a0, head.begin() + a1);
                head_emb.erase(head_emb.begin() + (size_t)a0 * Dt, head_emb.begin() + (size_t)a1 * Dt);
                head_hid.erase(head_hid.begin() + (size_t)a0 * Dt, head_hid.begin() + (size_t)a1 * Dt);
            }
            m.st.dropped_turns++;
        }
    } else {
        head = template_ids(m.tok, system_turn(m.opt.system_prompt));
        head_emb.resize((size_t)head.size() * Dt);
        head_hid.assign((size_t)head.size() * Dt, 0.f);
        for (size_t p = 0; p < head.size(); ++p) {
            auto e = thinker_embed(head[p]);
            memcpy(&head_emb[p * Dt], e.data(), Dt * 4);
        }
        tail = template_ids(m.tok, user_audio_turn(n_audio));
    }
    const uint32_t H = (uint32_t)head.size();
    out.ids = head;
    out.ids.insert(out.ids.end(), tail.begin(), tail.end());
    out.prompt_len = (uint32_t)out.ids.size();
    const uint32_t P = out.prompt_len;
    if (P + 1 >= cap) { err = "question too long for max_seq"; return false; }
    max_tokens = std::min(max_tokens, cap - P);
    uint32_t ai = 0;
    out.thinker_embeds = std::move(head_emb);
    out.thinker_hidden = std::move(head_hid);
    out.thinker_embeds.resize((size_t)P * Dt, 0.f);
    out.thinker_hidden.resize((size_t)P * Dt, 0.f);
    for (uint32_t p = H; p < P; ++p) {
        float* dst = &out.thinker_embeds[(size_t)p * Dt];
        if (out.ids[p] == audio_id) {
            if (ai >= n_audio) { err = "more audio_pad tokens than AuT rows"; return false; }
            memcpy(dst, &audio[(size_t)ai++ * Dt], Dt * 4);
        } else {
            auto e = thinker_embed(out.ids[p]);
            memcpy(dst, e.data(), Dt * 4);
        }
    }

    // Thinker prefill of the rows not already in the KV: the head's rows that match the cache (ids, and audio rows by
    // value) keep their KV, so the system turn (~300 tokens, +0.25-0.4 s of first audio when recomputed) and the
    // dialogue so far are not recomputed. A dropped turn shifts the rows after it, which are then prefilled again
    // from their stored input embeddings. Rows below the reuse point are never written by this request: exact.
    std::vector<float> logits(V);
    double t0 = now_ms();
    uint32_t R = 0;
    while (R < H && R < m.kv_ids.size() && head[R] == m.kv_ids[R] &&
           (head[R] != audio_id || !memcmp(&out.thinker_embeds[(size_t)R * Dt], &m.kv_embeds[(size_t)R * Dt], Dt * 4)))
        ++R;
    for (uint32_t p = 0; p < R; ++p)  // hidden of reused rows (the Talker reads earlier user turns)
        memcpy(&out.thinker_hidden[(size_t)p * Dt], &m.kv_hidden[(size_t)p * Dt], Dt * 4);
    m.thinker.reset();
    m.thinker.pos = R;
    thinker_prefill(&out.thinker_embeds[(size_t)R * Dt], P - R, logits.data(), &out.thinker_hidden[(size_t)R * Dt]);
    m.st.prefix_reused = R;
    m.kv_ids.resize(R);  // rows from R on now hold this request's KV; set in full once it finishes
    m.kv_embeds.resize((size_t)R * Dt);
    m.kv_hidden.resize((size_t)R * Dt);
    m.st.at_prefill_ms = now_ms() - t_start;
    m.st.thinker_prefill_ms = now_ms() - t0;
    m.st.prompt_tokens = P;
    m.mark("after prefill");

    // Thinker decode, one token at a time on demand; the EOS token is embedded and run too (the Talker reads it)
    std::mt19937_64 rng(m.opt.seed * 0x9E3779B97F4A7C15ull + ++m.requests);
    auto pick = [&]() {
        return m.opt.greedy ? argmax(logits.data(), V)
                            : sample_logits(logits.data(), V, m.opt.thinker_temperature, m.opt.thinker_top_k,
                                            m.opt.thinker_top_p, rng);
    };
    int32_t tok = pick();
    bool think_done = false;
    auto think_one = [&]() {
        double t = now_ms();
        out.ids.push_back(tok);
        auto e = thinker_embed(tok);
        out.thinker_embeds.insert(out.thinker_embeds.end(), e.begin(), e.end());
        out.thinker_hidden.resize(out.thinker_hidden.size() + Dt);
        bool last = tok == eos || out.ids.size() - P >= max_tokens;
        thinker_step(e.data(), last ? nullptr : logits.data(), &out.thinker_hidden[out.thinker_hidden.size() - Dt]);
        if (!last) tok = pick();
        think_done = last;
        if (last && text_sink) text_sink(decode_text(std::vector<int32_t>(out.ids.begin() + P, out.ids.end())));
        m.st.thinker_decode_ms += now_ms() - t;
    };
    think_one();

    // Talker prefill as soon as the first answer token exists
    uint32_t a = 0;
    t0 = now_ms();
    if (!talker_prefix(out.ids, P, out.thinker_hidden, out.thinker_embeds, speaker, out.talker_in, a, err)) return false;
    const uint32_t L = (uint32_t)(out.talker_in.size() / Dk);
    max_frames = std::min(max_frames, cap > L + 2 ? cap - L - 2 : 0u);  // + the frame computed after codec EOS
    std::vector<float> clog(KV);
    m.talker.reset();
    m.talker.prefill(out.talker_in.data(), L, clog.data(), nullptr, -1, nullptr);
    m.st.talker_prefill_ms = now_ms() - t0;
    m.st.at_talker_ms = now_ms() - t_start;
    m.mark("after talker pf");

    // GPU frame state
    if (m.codes_cap < max_frames + 1) {
        m.codes_cap = max_frames + 1;
        m.ctx.drop(m.bCodes);
        m.bCodes = m.ctx.buf((size_t)m.codes_cap * 16 * 4, MTLResourceStorageModeShared);
    }
    if (m.trail_cap < max_tokens + 2) {
        m.trail_cap = max_tokens + 2;
        m.ctx.drop(m.bTrail);
        m.bTrail = m.ctx.buf((size_t)m.trail_cap * Dk * 4, MTLResourceStorageModeShared);
    }
    m.ctx.sync_residency();
    memset(m.bCounts.contents, 0, (size_t)KV * 4);
    const Options& o = m.opt;
    const uint32_t seed = (uint32_t)(o.seed * 0x9E3779B97F4A7C15ull >> 32) ^ (uint32_t)(m.runs++ * 0x632BE5ABu);
    PickParams pc0{KV, 1u << (32 - __builtin_clz(KV - 1)), codec_eos, o.greedy ? KV : (KV > 1024 ? KV - 1024 : 0),
                   o.greedy ? 1u : 0u, o.talker_temperature, o.talker_top_k, o.talker_top_p, o.talker_repetition_penalty,
                   o.greedy ? 0u : 1u, seed, 0, 0};
    PickParams pcp{2048, 2048, -1, 2048, o.greedy ? 1u : 0u, o.cp_temperature, o.cp_top_k, o.cp_top_p, 1.0f, 0,
                   seed ^ 0xA5A5A5A5u, 0, 0};
    const auto& ce = m.talker.res;
    const size_t cew = ce.get("model.codec_embedding.weight").offset, ces = ce.get("model.codec_embedding.scales").offset,
                 ceb = ce.get("model.codec_embedding.biases").offset;
    const uint32_t ce_bits = MoEDecoder::qbits(ce.get("model.codec_embedding.weight"), ce.get("model.codec_embedding.scales"));

    // trailing text rows: answer tokens 1.. through text_projection, then tts_eos once the Thinker is done
    uint32_t rows = 0;
    bool eos_row = false;
    auto fill_trailing = [&]() {
        uint32_t G = (uint32_t)out.ids.size() - P;  // generated tokens so far
        std::vector<const float*> pend;
        for (uint32_t g = rows + 1; g < G; ++g) pend.push_back(&out.thinker_embeds[(size_t)(P + g) * Dt]);
        if (!pend.empty()) {
            auto y = project_rows(m.talker, "text_projection", pend, Dt);
            memcpy((float*)m.bTrail.contents + (size_t)rows * Dk, y.data(), y.size() * 4);
            out.trailing.insert(out.trailing.end(), y.begin(), y.end());
            rows += (uint32_t)pend.size();
        }
        if (think_done && !eos_row) {
            memcpy((float*)m.bTrail.contents + (size_t)rows * Dk, m.tts_eos.data(), Dk * 4);
            out.trailing.insert(out.trailing.end(), m.tts_eos.begin(), m.tts_eos.end());
            ++rows;
            eos_row = true;
        }
    };

    // Code2Wav streaming: a short first chunk for time-to-first-audio, then larger chunks
    uint32_t emitted = 0;
    auto emit = [&](uint32_t upto) {
        if (upto <= emitted) return;
        double t = now_ms();
        if (emitted == 0) m.st.at_frames_ms = t - t_start;
        auto w = c2w_range(m.c2w, out.codes.data(), emitted, upto, o.c2w_left_context);
        m.st.code2wav_ms += now_ms() - t;
        if (emitted == 0) { m.st.first_audio_ms = now_ms() - t_start; m.st.first_c2w_ms = now_ms() - t; }
        out.wav.insert(out.wav.end(), w.begin(), w.end());
        if (sink) sink(w.data(), w.size());
        emitted = upto;
        m.mark("after c2w chunk");
    };

    // Frames are pipelined (D19): frame f is encoded on the CPU while frame f - 1 runs on the GPU; the CPU only needs
    // a frame's c0 to stop at codec EOS, so the frame after EOS is computed and dropped.
    auto encode = [&](uint32_t f) -> id<MTLCommandBuffer> {
        id<MTLCommandBuffer> cb = [m.talker.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        PickParams p = pc0;
        p.out_index = f * 16;
        p.counter = f * 16;
        uint32_t zero = 0, idx = 0;
        [enc setComputePipelineState:m.pPick];
        [enc setBuffer:m.talker.bLogits offset:0 atIndex:0];
        [enc setBuffer:m.bCounts offset:0 atIndex:1];
        [enc setBuffer:m.bCodes offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc setBytes:&zero length:4 atIndex:4];
        uint32_t no_emb[2] = {0, 0};
        [enc setBytes:no_emb length:8 atIndex:5];
        [enc setBuffer:m.bCounts offset:0 atIndex:6];
        [enc setBuffer:m.bCounts offset:0 atIndex:7];
        [enc setBuffer:m.bCounts offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [enc setComputePipelineState:ce_bits == 8 ? m.pEmbedQ8 : m.pEmbedQ4];
        [enc setBuffer:ce.buf offset:cew atIndex:0];
        [enc setBuffer:ce.buf offset:ces atIndex:1];
        [enc setBuffer:ce.buf offset:ceb atIndex:2];
        [enc setBuffer:m.bCodes offset:(size_t)f * 64 atIndex:3];
        [enc setBytes:&idx length:4 atIndex:4];
        [enc setBuffer:m.bC0 offset:0 atIndex:5];
        [enc setBuffer:m.cp.bSumEmb offset:0 atIndex:6];
        [enc setBytes:&Dk length:4 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(Dk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        m.talker.copy(enc, m.cp.bX, 0, m.talker.bFinal, 0, Dk);
        PickParams q = pcp;
        q.counter = f * 16;
        m.cp.encode_frame(enc, m.bC0, m.bCodes, (size_t)f * 64, m.pPick, m.pCopy, q);
        [enc setComputePipelineState:m.pAdd2];
        [enc setBuffer:m.talker.bX offset:0 atIndex:0];
        [enc setBuffer:m.cp.bSumEmb offset:0 atIndex:1];
        if (f < rows) [enc setBuffer:m.bTrail offset:(size_t)f * Dk * 4 atIndex:2];
        else [enc setBuffer:m.bTtsPad offset:0 atIndex:2];
        [enc setBytes:&Dk length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Dk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        if (m.talker.prof) {  // time the CodePredictor half and the Talker half separately
            [cb commit];
            [cb waitUntilCompleted];
            m.prof_cp += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            cb = [m.talker.q commandBuffer];
        }
        m.talker.forward(1, true, -1, cb);
        [cb commit];
        return cb;
    };
    id<MTLCommandBuffer> prev = nil;
    auto finish = [&](uint32_t f, id<MTLCommandBuffer> cb) -> bool {  // false at codec EOS
        double t = now_ms();
        [cb waitUntilCompleted];
        m.st.frame_ms += now_ms() - t;
        if (m.talker.prof) m.prof_tk += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        const int32_t* fc = (const int32_t*)m.bCodes.contents + (size_t)f * 16;
        if (fc[0] == codec_eos) return false;
        out.codes.insert(out.codes.end(), fc, fc + 16);
        uint32_t F = f + 1;
        if (emitted == 0 ? F >= o.c2w_first : F - emitted >= o.c2w_chunk) emit(F);
        return true;
    };
    for (uint32_t f = 0; f < max_frames; ++f) {
        if (m.cancel) { m.st.cancelled = true; break; }
        while (!think_done && out.ids.size() - P < f + 2) think_one();  // frame f reads answer token f + 1
        fill_trailing();
        id<MTLCommandBuffer> cb;
        @autoreleasepool {
            double t = now_ms();
            cb = encode(f);
            m.st.frame_ms += now_ms() - t;
        }
        bool more = !prev || finish(f - 1, prev);
        prev = cb;
        if (!more) { [cb waitUntilCompleted]; prev = nil; m.st.talker_eos = true; break; }
    }
    if (prev && !finish((uint32_t)(out.codes.size() / 16), prev)) m.st.talker_eos = true;
    if (!m.st.cancelled) {
        while (!think_done) think_one();
        emit((uint32_t)(out.codes.size() / 16));
    }
    if (m.talker.prof && !out.codes.empty()) {
        double F = (double)(out.codes.size() / 16);
        fprintf(stderr, "[prof] frame GPU: picks+CodePredictor %.2f ms, Talker %.2f ms\n", m.prof_cp / F, m.prof_tk / F);
        m.prof_cp = m.prof_tk = 0;
    }

    m.st.gen_tokens = (uint32_t)out.ids.size() - P;
    m.st.thinker_eos = out.ids.size() > P && out.ids.back() == eos;
    m.st.frames = (uint32_t)(out.codes.size() / 16);
    m.st.thinker_hits = m.thinker.hits;
    m.st.thinker_misses = m.thinker.misses;
    m.st.thinker_skipped = m.thinker.skipped;
    m.st.mapped_resident_mib = m.ctx.mapped_resident_mib();
    m.st.talker_hits = m.talker.hits;
    m.st.talker_misses = m.talker.misses;
    out.text = decode_text(std::vector<int32_t>(out.ids.begin() + P, out.ids.end()));
    if (m.opt.verbose) fprintf(stderr, "[uomni] thinker: %s\n", out.text.c_str());
    // every row of out.ids went through the Thinker (generated tokens included), so they are the KV now
    m.kv_ids = out.ids;
    m.kv_embeds = out.thinker_embeds;
    m.kv_hidden = out.thinker_hidden;
    m.dialogue = m.opt.conversation;
    m.mark();
    return true;
}

}  // namespace uomni
