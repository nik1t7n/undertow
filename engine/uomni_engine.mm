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
#include <unistd.h>
#include <mach/mach.h>
#include <algorithm>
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
    id<MTLComputePipelineState> pso(const char* fn) {
        id<MTLFunction> f = [lib newFunctionWithName:@(fn)];
        if (!f) { fprintf(stderr, "uomni: missing kernel %s\n", fn); exit(1); }
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) { fprintf(stderr, "uomni: PSO %s: %s\n", fn, e.localizedDescription.UTF8String); exit(1); }
        return p;
    }
};

bool load_slab(Ctx& c, const std::string& dir, NSDictionary* slabs, const char* name, Slab& out, std::string& err) {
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
    out.buf = [c.dev newBufferWithLength:(size_t)size options:MTLResourceStorageModeShared];
    size_t done = 0;
    while (done < (size_t)size) {
        ssize_t r = pread(fd, (char*)out.buf.contents + done, std::min<size_t>(64u << 20, size - done), (off_t)done);
        if (r <= 0) { close(fd); err = "short read " + path; return false; }
        done += (size_t)r;
    }
    close(fd);
    return true;
}

// MLX affine Q4 row (group 64, BF16 scales/biases) -> FP32. w: K/8 words, s/b: K/64 values.
void dequant_q4_row(const uint32_t* w, const uint16_t* s, const uint16_t* b, uint32_t K, float* out) {
    auto bf = [](uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; memcpy(&f, &u, 4); return f; };
    for (uint32_t g = 0; g < K / 64; ++g) {
        float sc = bf(s[g]), bi = bf(b[g]);
        for (uint32_t c = 0; c < 8; ++c) {
            uint32_t u = w[g * 8 + c];
            for (uint32_t j = 0; j < 8; ++j) out[g * 64 + c * 8 + j] = float((u >> (4 * j)) & 0xFu) * sc + bi;
        }
    }
}

// HF logits-processor order: repetition penalty and suppression are applied by the caller, then temperature,
// top-k, top-p (smallest set reaching p), renormalize, draw.
int32_t sample(const float* logits, size_t n, float temperature, uint32_t top_k, float top_p, std::mt19937_64& rng) {
    std::vector<std::pair<float, int32_t>> v;
    v.reserve(n);
    for (size_t i = 0; i < n; ++i)
        if (std::isfinite(logits[i])) v.push_back({logits[i] / temperature, (int32_t)i});
    size_t k = top_k ? std::min<size_t>(top_k, v.size()) : v.size();
    std::partial_sort(v.begin(), v.begin() + k, v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    v.resize(k);
    double mx = v[0].first, z = 0;
    std::vector<double> p(k);
    for (size_t i = 0; i < k; ++i) z += p[i] = std::exp(v[i].first - mx);
    double cum = 0;
    size_t keep = k;
    for (size_t i = 0; i < k; ++i) {
        cum += p[i] / z;
        if (cum >= top_p) { keep = i + 1; break; }
    }
    std::discrete_distribution<size_t> d(p.begin(), p.begin() + keep);
    return v[d(rng)].second;
}

int32_t argmax(const float* x, size_t n) {
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) if (x[i] > x[best]) best = i;
    return int32_t(best);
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


struct CodePredictorEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> cmdQ = nil;
    id<MTLBuffer> slab = nil;
    std::unordered_map<std::string, Tensor> tensors;

    id<MTLComputePipelineState> pRMS, pMatvec, pQKRopeKV, pAttn, pAdd, pSiluMul, pArgmax, pEmbedAcc;

    // Tiny reusable scratch & 16-pos KV cache (all < 2 MiB total!)
    id<MTLBuffer> bX, bNorm, bQ, bK, bV, bO, bGate, bUp, bLogits, bOutCodes, bSumEmb;
    id<MTLBuffer> kCache[5], vCache[5];

    const Tensor& get(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { fprintf(stderr, "Missing tensor: %s\n", k.c_str()); exit(1); }
        return it->second;
    }

    bool init(Ctx& c, const Slab& s) {
        dev = c.dev; cmdQ = c.q; slab = s.buf; tensors = s.tensors;
        pRMS      = c.pso("cp_rmsnorm_f32");
        pMatvec   = c.pso("cp_bf16_matvec_f32");
        pQKRopeKV = c.pso("cp_qknorm_rope_kv");
        pAttn     = c.pso("cp_gqa_attn_f32");
        pAdd      = c.pso("cp_add_inplace_f32");
        pSiluMul  = c.pso("cp_silu_mul_f32");
        pArgmax   = c.pso("cp_argmax_f32");
        pEmbedAcc = c.pso("cp_embed_and_accum_bf16");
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

    // Run 1 token through all 5 transformer layers at position `pos`, updating KV cache
    void enc_step_5layers(id<MTLComputeCommandEncoder> enc, uint32_t pos) {
        uint32_t D = 1024, F = 3072, seqLen = pos + 1;
        float eps = 1e-6f;
        for (int l = 0; l < 5; ++l) {
            std::string lp = "code_predictor.model.layers." + std::to_string(l);
            // Input RMSNorm
            [enc setComputePipelineState:pRMS];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:get(lp + ".input_layernorm.weight").offset atIndex:1];
            [enc setBuffer:bNorm offset:0 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Q, K, V
            enc_matvec(enc, lp + ".self_attn.q_proj.weight", bNorm, bQ, 2048, 1024);
            enc_matvec(enc, lp + ".self_attn.k_proj.weight", bNorm, bK, 1024, 1024);
            enc_matvec(enc, lp + ".self_attn.v_proj.weight", bNorm, bV, 1024, 1024);

            // QK-RMSNorm + RoPE + KV Cache write
            [enc setComputePipelineState:pQKRopeKV];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:slab offset:get(lp + ".self_attn.q_norm.weight").offset atIndex:3];
            [enc setBuffer:slab offset:get(lp + ".self_attn.k_norm.weight").offset atIndex:4];
            [enc setBuffer:kCache[l] offset:0 atIndex:5];
            [enc setBuffer:vCache[l] offset:0 atIndex:6];
            [enc setBytes:&pos length:4 atIndex:7];
            [enc setBytes:&eps length:4 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // GQA Attention
            [enc setComputePipelineState:pAttn];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:kCache[l] offset:0 atIndex:1];
            [enc setBuffer:vCache[l] offset:0 atIndex:2];
            [enc setBuffer:bO offset:0 atIndex:3];
            [enc setBytes:&seqLen length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // O proj -> bNorm, residual add to bX
            enc_matvec(enc, lp + ".self_attn.o_proj.weight", bO, bNorm, 1024, 2048);
            [enc setComputePipelineState:pAdd];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bNorm offset:0 atIndex:1];
            [enc setBytes:&D length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Post-attention RMSNorm
            [enc setComputePipelineState:pRMS];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:get(lp + ".post_attention_layernorm.weight").offset atIndex:1];
            [enc setBuffer:bNorm offset:0 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // SwiGLU MLP
            enc_matvec(enc, lp + ".mlp.gate_proj.weight", bNorm, bGate, 3072, 1024);
            enc_matvec(enc, lp + ".mlp.up_proj.weight",   bNorm, bUp,   3072, 1024);
            [enc setComputePipelineState:pSiluMul];
            [enc setBuffer:bGate offset:0 atIndex:0];
            [enc setBuffer:bUp offset:0 atIndex:1];
            [enc setBytes:&F length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(F, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_matvec(enc, lp + ".mlp.down_proj.weight", bGate, bNorm, 1024, 3072);
            [enc setComputePipelineState:pAdd];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bNorm offset:0 atIndex:1];
            [enc setBytes:&D length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Predict ALL 15 residual codebooks c_1..c_15 in ONE SINGLE MTLCommandBuffer!
    // Same 15 steps, but each codebook is drawn on the CPU by `pick` (top-k / top-p sampling); one sync per step.
    template <typename Pick>
    void predict_frame_sampled(const float* past_hidden_1024, const float* c0_emb_1024, int c0_id, int out_codes_16[16],
                               float* out_sum_1024, Pick&& pick) {
        id<MTLBuffer> bC0 = [dev newBufferWithBytes:c0_emb_1024 length:1024 * 4 options:MTLResourceStorageModeShared];
        memcpy(bX.contents, past_hidden_1024, 1024 * 4);
        memcpy(bSumEmb.contents, c0_emb_1024, 1024 * 4);
        ((int*)bOutCodes.contents)[0] = c0_id;
        uint32_t D = 1024, V = 2048;
        float eps = 1e-6f;
        id<MTLCommandBuffer> cb = [cmdQ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        enc_step_5layers(enc, 0);
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:bC0 sourceOffset:0 toBuffer:bX destinationOffset:0 size:1024 * 4];
        [blit endEncoding];
        for (uint32_t step = 0; step < 15; ++step) {
            enc = [cb computeCommandEncoder];
            if (step > 0) {  // embed the code drawn for the previous step
                uint32_t prev = step;
                [enc setComputePipelineState:pEmbedAcc];
                [enc setBuffer:slab offset:get("code_predictor.model.codec_embedding." + std::to_string(step - 1) + ".weight").offset atIndex:0];
                [enc setBuffer:bOutCodes offset:0 atIndex:1];
                [enc setBuffer:bX offset:0 atIndex:2];
                [enc setBuffer:bSumEmb offset:0 atIndex:3];
                [enc setBytes:&prev length:4 atIndex:4];
                [enc setBytes:&D length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_step_5layers(enc, step + 1);
            [enc setComputePipelineState:pRMS];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:get("code_predictor.model.norm.weight").offset atIndex:1];
            [enc setBuffer:bNorm offset:0 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            enc_matvec(enc, "code_predictor.lm_head." + std::to_string(step) + ".weight", bNorm, bLogits, V, D);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ((int*)bOutCodes.contents)[step + 1] = pick((const float*)bLogits.contents, (int)V);
            cb = [cmdQ commandBuffer];
        }
        enc = [cb computeCommandEncoder];
        uint32_t last = 15;
        [enc setComputePipelineState:pEmbedAcc];
        [enc setBuffer:slab offset:get("code_predictor.model.codec_embedding.14.weight").offset atIndex:0];
        [enc setBuffer:bOutCodes offset:0 atIndex:1];
        [enc setBuffer:bX offset:0 atIndex:2];
        [enc setBuffer:bSumEmb offset:0 atIndex:3];
        [enc setBytes:&last length:4 atIndex:4];
        [enc setBytes:&D length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        memcpy(out_codes_16, bOutCodes.contents, 16 * sizeof(int));
        if (out_sum_1024) memcpy(out_sum_1024, bSumEmb.contents, 1024 * sizeof(float));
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
            // Final RMSNorm -> bNorm
            [enc setComputePipelineState:pRMS];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:slab offset:get("code_predictor.model.norm.weight").offset atIndex:1];
            [enc setBuffer:bNorm offset:0 atIndex:2];
            [enc setBytes:&D length:4 atIndex:3];
            [enc setBytes:&eps length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // lm_head[step] -> bLogits
            enc_matvec(enc, "code_predictor.lm_head." + std::to_string(step) + ".weight", bNorm, bLogits, V, D);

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
            [enc setBuffer:slab offset:get("code_predictor.model.codec_embedding." + std::to_string(step) + ".weight").offset atIndex:0];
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

struct MoEDecoder {
    Ctx* c = nullptr;
    MoECfg cfg;
    Slab res;
    int fd = -1;
    id<MTLIOCommandQueue> ioQ = nil;
    id<MTLIOFileHandle> fh = nil;
    size_t stride = 0;
    ExpertPart gate, up, down;

    // LRU expert pool
    uint32_t cap = 0;
    id<MTLBuffer> pool = nil;
    std::list<uint32_t> order;  // front = most recent, key = layer * nE + expert
    std::unordered_map<uint32_t, std::pair<uint32_t, std::list<uint32_t>::iterator>> map;
    uint32_t next_free = 0;
    uint64_t hits = 0, misses = 0;

    id<MTLComputePipelineState> pRMS, pQ4, pQKRope, pAttn, pRouter, pSilu, pAdd, pAddScaled, pAddSig, pBiasAct;
    id<MTLBuffer> bX, bNorm, bQ, bK, bV, bO, bShGate, bShUp, bShLogit, bExpGate, bExpUp, bExpOut, bRLogits, bRIds,
        bRWts, bLogits, bPIn, bPMid, bPOut;
    std::vector<id<MTLBuffer>> kc, vc;
    uint32_t max_seq = 0, pos = 0;

    bool init(Ctx& ctx, const std::string& dir, NSDictionary* slabs, const MoECfg& cf, uint32_t slots, uint32_t seq,
              std::string& err) {
        c = &ctx;
        cfg = cf;
        max_seq = seq;
        if (!load_slab(ctx, dir, slabs, (cfg.name + "_resident").c_str(), res, err)) return false;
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

        cap = std::max<uint32_t>(slots, cfg.topK + 1);
        pool = [ctx.dev newBufferWithLength:(size_t)cap * stride options:MTLResourceStorageModePrivate];
        if (!pool) { err = "cannot allocate expert pool"; return false; }

        pRMS = ctx.pso("tk_rmsnorm_f32");
        pQ4 = ctx.pso("tk_q4_matvec_f32");
        pQKRope = ctx.pso("tk_qknorm_rope_kv");
        pAttn = ctx.pso("tk_gqa_attn_f32");
        pRouter = ctx.pso("tk_router_topk_f32");
        pSilu = ctx.pso("tk_silu_mul_f32");
        pAdd = ctx.pso("tk_add_inplace_f32");
        pAddScaled = ctx.pso("tk_add_scaled_f32");
        pAddSig = ctx.pso("tk_add_sigmoid_gated_f32");
        pBiasAct = ctx.pso("tk_add_bias_act_f32");

        auto sh = [&](size_t n) { return [ctx.dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared]; };
        auto pv = [&](size_t n) { return [ctx.dev newBufferWithLength:std::max<size_t>(n, 1) * 4 options:MTLResourceStorageModePrivate]; };
        bX = sh(cfg.D);
        bNorm = pv(cfg.D);
        bQ = pv(cfg.nQ * 128);
        bK = pv(cfg.nKV * 128);
        bV = pv(cfg.nKV * 128);
        bO = pv(cfg.nQ * 128);
        bShGate = pv(cfg.shared);
        bShUp = pv(cfg.shared);
        bShLogit = pv(1);
        bExpGate = pv(cfg.inter);
        bExpUp = pv(cfg.inter);
        bExpOut = pv(cfg.D);
        bRLogits = pv(cfg.nE);
        bRIds = sh(cfg.topK);
        bRWts = sh(cfg.topK);
        bLogits = sh(cfg.vocab);
        bPIn = sh(4096);
        bPMid = pv(4096);
        bPOut = sh(4096);
        for (uint32_t l = 0; l < cfg.L; ++l) {
            kc.push_back(pv((size_t)max_seq * cfg.nKV * 128));
            vc.push_back(pv((size_t)max_seq * cfg.nKV * 128));
        }
        return true;
    }

    ~MoEDecoder() { if (fd >= 0) close(fd); }

    void q4(id<MTLComputeCommandEncoder> enc, const std::string& pfx, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M,
            uint32_t K) {
        [enc setComputePipelineState:pQ4];
        [enc setBuffer:res.buf offset:res.get(pfx + ".weight").offset atIndex:0];
        [enc setBuffer:res.buf offset:res.get(pfx + ".scales").offset atIndex:1];
        [enc setBuffer:res.buf offset:res.get(pfx + ".biases").offset atIndex:2];
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBuffer:y offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void q4_pool(id<MTLComputeCommandEncoder> enc, size_t base, const ExpertPart& p, id<MTLBuffer> x,
                 id<MTLBuffer> y, uint32_t M, uint32_t K) {
        [enc setComputePipelineState:pQ4];
        [enc setBuffer:pool offset:base + p.w atIndex:0];
        [enc setBuffer:pool offset:base + p.s atIndex:1];
        [enc setBuffer:pool offset:base + p.b atIndex:2];
        [enc setBuffer:x offset:0 atIndex:3];
        [enc setBuffer:y offset:0 atIndex:4];
        [enc setBytes:&M length:4 atIndex:5];
        [enc setBytes:&K length:4 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    void rms(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const std::string& w, id<MTLBuffer> y) {
        uint32_t D = cfg.D;
        [enc setComputePipelineState:pRMS];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:res.buf offset:res.get(w).offset atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&D length:4 atIndex:3];
        [enc setBytes:&cfg.eps length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    void ew(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, id<MTLBuffer> a, id<MTLBuffer> b,
            uint32_t N) {
        [enc setComputePipelineState:p];
        [enc setBuffer:a offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBytes:&N length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    std::pair<uint32_t, bool> lookup(uint32_t key) {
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
        }
        order.push_front(key);
        map[key] = {slot, order.begin()};
        return {slot, false};
    }

    void reset() { pos = 0; }

    // One position through all layers. capture_layer >= 0 copies the hidden after that layer (pre-norm).
    // hidden_out gets the final-norm hidden; logits_out the head output.
    void step(const float* in, float* logits_out, float* hidden_out, int capture_layer, float* capture_out) {
        @autoreleasepool {
            if (pos >= max_seq) { fprintf(stderr, "uomni: %s KV full (%u)\n", cfg.name.c_str(), max_seq); exit(1); }
            memcpy(bX.contents, in, cfg.D * 4);
            uint32_t seqLen = pos + 1, nQK = cfg.nQ + cfg.nKV;
            for (uint32_t l = 0; l < cfg.L; ++l) {
                std::string lp = "model.layers." + std::to_string(l);
                {   // attention + router; wait to read the expert ids
                    id<MTLCommandBuffer> cb = [c->q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    rms(enc, bX, lp + ".input_layernorm.weight", bNorm);
                    q4(enc, lp + ".self_attn.q_proj", bNorm, bQ, cfg.nQ * 128, cfg.D);
                    q4(enc, lp + ".self_attn.k_proj", bNorm, bK, cfg.nKV * 128, cfg.D);
                    q4(enc, lp + ".self_attn.v_proj", bNorm, bV, cfg.nKV * 128, cfg.D);
                    [enc setComputePipelineState:pQKRope];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:bK offset:0 atIndex:1];
                    [enc setBuffer:bV offset:0 atIndex:2];
                    [enc setBuffer:res.buf offset:res.get(lp + ".self_attn.q_norm.weight").offset atIndex:3];
                    [enc setBuffer:res.buf offset:res.get(lp + ".self_attn.k_norm.weight").offset atIndex:4];
                    [enc setBuffer:kc[l] offset:0 atIndex:5];
                    [enc setBuffer:vc[l] offset:0 atIndex:6];
                    [enc setBytes:&pos length:4 atIndex:7];
                    [enc setBytes:&cfg.eps length:4 atIndex:8];
                    [enc setBytes:&cfg.nQ length:4 atIndex:9];
                    [enc setBytes:&cfg.nKV length:4 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(nQK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:pAttn];
                    [enc setBuffer:bQ offset:0 atIndex:0];
                    [enc setBuffer:kc[l] offset:0 atIndex:1];
                    [enc setBuffer:vc[l] offset:0 atIndex:2];
                    [enc setBuffer:bO offset:0 atIndex:3];
                    [enc setBytes:&seqLen length:4 atIndex:4];
                    [enc setBytes:&cfg.nQ length:4 atIndex:5];
                    [enc setBytes:&cfg.nKV length:4 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.nQ, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    q4(enc, lp + ".self_attn.o_proj", bO, bNorm, cfg.D, cfg.nQ * 128);
                    ew(enc, pAdd, bX, bNorm, cfg.D);
                    rms(enc, bX, lp + ".post_attention_layernorm.weight", bNorm);
                    q4(enc, lp + ".mlp.gate", bNorm, bRLogits, cfg.nE, cfg.D);
                    [enc setComputePipelineState:pRouter];
                    [enc setBuffer:bRLogits offset:0 atIndex:0];
                    [enc setBuffer:bRIds offset:0 atIndex:1];
                    [enc setBuffer:bRWts offset:0 atIndex:2];
                    [enc setBytes:&cfg.nE length:4 atIndex:3];
                    [enc setBytes:&cfg.topK length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(cfg.nE, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                // cache lookup, stream the misses
                const int* ids = (const int*)bRIds.contents;
                const float* wts = (const float*)bRWts.contents;
                std::vector<uint32_t> slots(cfg.topK);
                std::vector<float> w(wts, wts + cfg.topK);
                id<MTLIOCommandBuffer> iocb = nil;
                for (uint32_t k = 0; k < cfg.topK; ++k) {
                    uint32_t key = l * cfg.nE + (uint32_t)ids[k];
                    auto [slot, hit] = lookup(key);
                    slots[k] = slot;
                    if (!hit) {
                        if (!iocb) iocb = [ioQ commandBuffer];
                        [iocb loadBuffer:pool offset:(size_t)slot * stride size:stride sourceHandle:fh
                            sourceHandleOffset:(size_t)key * stride];
                    }
                }
                id<MTLSharedEvent> ev = nil;
                if (iocb) {
                    ev = [c->dev newSharedEvent];
                    [iocb signalEvent:ev value:1];
                    [iocb commit];
                }
                bool last = (l + 1 == cfg.L), capture = ((int)l == capture_layer);
                id<MTLCommandBuffer> cb = [c->q commandBuffer];
                if (cfg.shared) {  // shared expert overlaps the expert reads
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    q4(enc, lp + ".mlp.shared_expert.gate_proj", bNorm, bShGate, cfg.shared, cfg.D);
                    q4(enc, lp + ".mlp.shared_expert.up_proj", bNorm, bShUp, cfg.shared, cfg.D);
                    ew(enc, pSilu, bShGate, bShUp, cfg.shared);
                    q4(enc, lp + ".mlp.shared_expert.down_proj", bShGate, bExpOut, cfg.D, cfg.shared);
                    q4(enc, lp + ".mlp.shared_expert_gate", bNorm, bShLogit, 1, cfg.D);
                    [enc setComputePipelineState:pAddSig];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bExpOut offset:0 atIndex:1];
                    [enc setBuffer:bShLogit offset:0 atIndex:2];
                    [enc setBytes:&cfg.D length:4 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(cfg.D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                if (ev) [cb encodeWaitForEvent:ev value:1];
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (uint32_t k = 0; k < cfg.topK; ++k) {
                        size_t base = (size_t)slots[k] * stride;
                        q4_pool(enc, base, gate, bNorm, bExpGate, cfg.inter, cfg.D);
                        q4_pool(enc, base, up, bNorm, bExpUp, cfg.inter, cfg.D);
                        ew(enc, pSilu, bExpGate, bExpUp, cfg.inter);
                        q4_pool(enc, base, down, bExpGate, bExpOut, cfg.D, cfg.inter);
                        float wk = w[k];
                        [enc setComputePipelineState:pAddScaled];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bExpOut offset:0 atIndex:1];
                        [enc setBytes:&wk length:4 atIndex:2];
                        [enc setBytes:&cfg.D length:4 atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(cfg.D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    if (last) {
                        rms(enc, bX, "model.norm.weight", bX);
                        if (logits_out) q4(enc, cfg.head, bX, bLogits, cfg.vocab, cfg.D);
                    }
                    [enc endEncoding];
                }
                [cb commit];
                if (capture || last) {
                    [cb waitUntilCompleted];
                    if (capture && capture_out) memcpy(capture_out, bX.contents, cfg.D * 4);
                }
            }
            if (hidden_out) memcpy(hidden_out, bX.contents, cfg.D * 4);
            if (logits_out) memcpy(logits_out, bLogits.contents, (size_t)cfg.vocab * 4);
            ++pos;
        }
    }

    // Talker resize MLP: y = fc2(silu(fc1(x) + b1)) + b2, x [2048] -> y [1024]
    void resize_mlp(const std::string& pfx, const float* x, float* y) {
        @autoreleasepool {
            const auto& w1 = res.get(pfx + ".linear_fc1.weight");
            const auto& w2 = res.get(pfx + ".linear_fc2.weight");
            uint32_t in = w1.shape[1] * 8, mid = w1.shape[0], out = w2.shape[0], act1 = 1, act0 = 0;
            memcpy(bPIn.contents, x, in * 4);
            id<MTLCommandBuffer> cb = [c->q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            q4(enc, pfx + ".linear_fc1", bPIn, bPMid, mid, in);
            [enc setComputePipelineState:pBiasAct];
            [enc setBuffer:bPMid offset:0 atIndex:0];
            [enc setBuffer:res.buf offset:res.get(pfx + ".linear_fc1.bias").offset atIndex:1];
            [enc setBytes:&mid length:4 atIndex:2];
            [enc setBytes:&act1 length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4(enc, pfx + ".linear_fc2", bPMid, bPOut, out, mid);
            [enc setComputePipelineState:pBiasAct];
            [enc setBuffer:bPOut offset:0 atIndex:0];
            [enc setBuffer:res.buf offset:res.get(pfx + ".linear_fc2.bias").offset atIndex:1];
            [enc setBytes:&out length:4 atIndex:2];
            [enc setBytes:&act0 length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(y, bPOut.contents, out * 4);
        }
    }

    // Row of a resident Q4 embedding table -> FP32
    void q4_row(const std::string& pfx, uint32_t row, float* out) {
        const auto& w = res.get(pfx + ".weight");
        uint32_t K = w.shape[1] * 8, words = w.shape[1], groups = K / 64;
        const char* base = (const char*)res.buf.contents;
        dequant_q4_row((const uint32_t*)(base + w.offset) + (size_t)row * words,
                       (const uint16_t*)(base + res.get(pfx + ".scales").offset) + (size_t)row * groups,
                       (const uint16_t*)(base + res.get(pfx + ".biases").offset) + (size_t)row * groups, K, out);
    }
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
struct Engine::Impl {
    Options opt;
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
    std::mt19937_64 rng;

    ~Impl() { if (embed_fd >= 0) close(embed_fd); }
    void mark() { st.peak_footprint_mib = std::max(st.peak_footprint_mib, footprint_mib()); }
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
        m.accept_layer = (uint32_t)m.cfg_int(kc, "accept_hidden_layer");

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
        if (!m.talker.init(m.ctx, bundle_dir, slabs, tk, opt.talker_slots, opt.max_seq, err)) return false;
        m.cp.init(m.ctx, m.talker.res);
        if (!load_slab(m.ctx, bundle_dir, slabs, "code2wav", m.c2w_slab, err)) return false;
        m.c2w.init(m.ctx, m.c2w_slab);
        if (!load_slab(m.ctx, bundle_dir, slabs, "aut", m.aut_slab, err)) return false;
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
        m.rng.seed(opt.seed);
        m.mark();
        if (opt.verbose)
            fprintf(stderr, "[uomni] loaded %s | thinker %u slots, talker %u slots | footprint %.0f MiB\n",
                    bundle_dir.c_str(), m.thinker.cap, m.talker.cap, footprint_mib());
        return true;
    }
}

void Engine::release_aut() {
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
    impl_->mark();
    return out;
}

std::vector<int32_t> Engine::build_prompt(uint32_t n_audio) const {
    // Qwen3-Omni chat template, system text + one user turn holding one audio clip, generation prompt open.
    const q4mob::Tokenizer& t = impl_->tok;
    std::string pad;
    for (uint32_t i = 0; i < n_audio; ++i) pad += "<|audio_pad|>";
    std::string text = "<|im_start|>system\n" + impl_->opt.system_prompt + "<|im_end|>\n<|im_start|>user\n" +
                       "<|audio_start|>" + pad + "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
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

void Engine::thinker_reset() { impl_->thinker.reset(); }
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

std::vector<float> Engine::code2wav(const std::vector<int32_t>& codes, uint32_t chunk, uint32_t left) {
    const uint32_t up = 1920;  // 8*5*4*3 (upsample_rates) * 2*2 (upsampling_ratios)
    uint32_t F = (uint32_t)(codes.size() / 16);
    std::vector<float> wav;
    wav.reserve((size_t)F * up);
    for (uint32_t start = 0; start < F; start += chunk) {
        uint32_t end = std::min(F, start + chunk), ctx0 = start > left ? start - left : 0, T = end - ctx0;
        std::vector<int32_t> qt((size_t)16 * T);  // [16, T] codebook-major
        for (uint32_t t = 0; t < T; ++t)
            for (uint32_t q = 0; q < 16; ++q) qt[(size_t)q * T + t] = codes[(size_t)(ctx0 + t) * 16 + q];
        auto w = impl_->c2w.decode_chunk(qt.data(), T, nullptr);
        size_t from = (size_t)(start - ctx0) * up, n = (size_t)(end - start) * up;
        wav.insert(wav.end(), w.begin() + from, w.begin() + std::min(w.size(), from + n));
        impl_->mark();
    }
    return wav;
}

std::string Engine::decode_text(const std::vector<int32_t>& ids) const { return impl_->tok.decode(ids); }

bool Engine::talker_inputs(const std::vector<int32_t>& ids, uint32_t prompt_len, const std::vector<float>& hidden,
                           const std::vector<float>& embeds, const std::string& speaker, std::vector<float>& talker_in,
                           std::vector<float>& trailing, std::vector<float>& tts_pad, std::string& err) {
    Impl& m = *impl_;
    NSDictionary* cfg = m.config;
    NSDictionary* kc = cfg[@"talker_config"];
    const uint32_t Dt = m.thinker.cfg.D, Dk = m.talker.cfg.D;
    int32_t im_start = m.cfg_int(cfg, "im_start_token_id"), sys = m.cfg_int(cfg, "system_token_id"),
            user = m.cfg_int(cfg, "user_token_id"), asst = m.cfg_int(cfg, "assistant_token_id"),
            audio = m.cfg_int(cfg[@"thinker_config"], "audio_token_id");
    NSNumber* spk = kc[@"speaker_id"][[@(speaker.c_str()) lowercaseString]];
    if (!spk) { err = "unknown speaker " + speaker; return false; }

    auto text_proj = [&](const float* x) { std::vector<float> y(Dk); m.talker.resize_mlp("text_projection", x, y.data()); return y; };
    auto hidden_proj = [&](const float* x) { std::vector<float> y(Dk); m.talker.resize_mlp("hidden_projection", x, y.data()); return y; };
    auto special = [&](const char* key) { auto e = thinker_embed(m.cfg_int(cfg, key)); return text_proj(e.data()); };
    std::vector<float> tts_bos = special("tts_bos_token_id"), tts_eos = special("tts_eos_token_id");
    tts_pad = special("tts_pad_token_id");

    std::vector<uint32_t> starts;
    for (uint32_t i = 0; i < prompt_len; ++i) if (ids[i] == im_start) starts.push_back(i);
    starts.push_back((uint32_t)ids.size());
    talker_in.clear();
    trailing.clear();
    auto push = [&](std::vector<float>& dst, const std::vector<float>& v) { dst.insert(dst.end(), v.begin(), v.end()); };
    for (size_t s = 0; s + 1 < starts.size(); ++s) {
        uint32_t a = starts[s], b = starts[s + 1];
        int32_t role = ids[a + 1];
        if (role == sys) continue;
        if (role == user) {
            for (uint32_t p = a; p < b; ++p)
                push(talker_in, ids[p] == audio ? hidden_proj(&hidden[(size_t)p * Dt]) : text_proj(&embeds[(size_t)p * Dt]));
        } else if (role == asst && s + 2 == starts.size()) {
            std::vector<std::vector<float>> ah;
            for (uint32_t p = a; p < b; ++p) ah.push_back(text_proj(&embeds[(size_t)p * Dt]));
            if (ah.size() < 5) { err = "assistant segment shorter than 5 tokens"; return false; }
            // text track: im_start assistant \n, 4 x tts_pad, tts_bos, first answer token
            std::vector<std::vector<float>> text = {ah[0], ah[1], ah[2], tts_pad, tts_pad, tts_pad, tts_pad, tts_bos, ah[3]};
            // codec track: 3 x zero, nothink, think_bos, think_eos, speaker, codec_pad, codec_bos
            int32_t codec[6] = {m.cfg_int(kc, "codec_nothink_id"), m.cfg_int(kc, "codec_think_bos_id"),
                                m.cfg_int(kc, "codec_think_eos_id"), spk.intValue, m.cfg_int(kc, "codec_pad_id"),
                                m.cfg_int(kc, "codec_bos_id")};
            for (int i = 0; i < 9; ++i) {
                std::vector<float> row = text[i];
                if (i >= 3) {
                    auto ce = codec_embed(codec[i - 3]);
                    for (uint32_t d = 0; d < Dk; ++d) row[d] += ce[d];
                }
                push(talker_in, row);
            }
            for (size_t i = 4; i < ah.size(); ++i) push(trailing, ah[i]);
            push(trailing, tts_eos);
        }
    }
    if (trailing.empty()) { err = "no assistant turn after the prompt"; return false; }
    return true;
}

bool Engine::speech_to_speech(const std::vector<float>& wav16k, const std::string& speaker, uint32_t max_tokens,
                              uint32_t max_frames, Reply& out, std::string& err) {
    Impl& m = *impl_;
    if (!m.aut_loaded) { err = "audio encoder released"; return false; }
    const uint32_t Dt = m.thinker.cfg.D, Dk = m.talker.cfg.D, V = m.thinker.cfg.vocab;
    const int32_t eos = m.cfg_int(m.config, "im_end_token_id");
    const int32_t audio_id = m.cfg_int(m.config[@"thinker_config"], "audio_token_id");
    const int32_t codec_eos = m.cfg_int(m.config[@"talker_config"], "codec_eos_token_id");

    uint32_t T_mel = 0, n_audio = 0;
    auto mel = this->mel(wav16k, T_mel);
    auto audio = encode_audio(mel, T_mel, n_audio);
    out.ids = build_prompt(n_audio);
    out.prompt_len = (uint32_t)out.ids.size();
    uint32_t P = out.prompt_len, ai = 0;

    // Thinker prefill
    out.thinker_embeds.assign((size_t)P * Dt, 0.f);
    out.thinker_hidden.assign((size_t)P * Dt, 0.f);
    for (uint32_t p = 0; p < P; ++p) {
        float* dst = &out.thinker_embeds[(size_t)p * Dt];
        if (out.ids[p] == audio_id) {
            if (ai >= n_audio) { err = "more audio_pad tokens than AuT rows"; return false; }
            memcpy(dst, &audio[(size_t)ai++ * Dt], Dt * 4);
        } else {
            auto e = thinker_embed(out.ids[p]);
            memcpy(dst, e.data(), Dt * 4);
        }
    }
    std::vector<float> logits(V);
    double t0 = now_ms();
    m.thinker.reset();
    for (uint32_t p = 0; p < P; ++p)
        thinker_step(&out.thinker_embeds[(size_t)p * Dt], p + 1 == P ? logits.data() : nullptr, &out.thinker_hidden[(size_t)p * Dt]);
    m.st.thinker_prefill_ms = now_ms() - t0;
    m.st.prompt_tokens = P;
    m.mark();

    // Thinker greedy decode; the EOS token is embedded and run too (Talker reads its embedding)
    t0 = now_ms();
    int32_t tok = argmax(logits.data(), V);
    for (uint32_t i = 0; i < max_tokens; ++i) {
        out.ids.push_back(tok);
        auto e = thinker_embed(tok);
        out.thinker_embeds.insert(out.thinker_embeds.end(), e.begin(), e.end());
        out.thinker_hidden.resize(out.thinker_hidden.size() + Dt);
        thinker_step(e.data(), tok == eos ? nullptr : logits.data(), &out.thinker_hidden[out.thinker_hidden.size() - Dt]);
        if (tok == eos) break;
        tok = argmax(logits.data(), V);
    }
    m.st.thinker_decode_ms = now_ms() - t0;
    m.st.gen_tokens = (uint32_t)out.ids.size() - P;
    m.st.thinker_hits = m.thinker.hits;
    m.st.thinker_misses = m.thinker.misses;
    out.text = decode_text(std::vector<int32_t>(out.ids.begin() + P, out.ids.end()));
    if (m.opt.verbose) fprintf(stderr, "[uomni] thinker: %s\n", out.text.c_str());

    // Talker + CodePredictor, greedy
    std::vector<float> tts_pad;
    if (!talker_inputs(out.ids, P, out.thinker_hidden, out.thinker_embeds, speaker, out.talker_in, out.trailing, tts_pad, err))
        return false;
    uint32_t L = (uint32_t)(out.talker_in.size() / Dk), R = (uint32_t)(out.trailing.size() / Dk);
    std::vector<float> clog(m.talker.cfg.vocab), hid(Dk), sum(Dk), emb(Dk);
    t0 = now_ms();
    m.talker.reset();
    for (uint32_t p = 0; p < L; ++p)
        talker_step(&out.talker_in[(size_t)p * Dk], p + 1 == L ? clog.data() : nullptr, p + 1 == L ? hid.data() : nullptr);
    m.st.talker_prefill_ms = now_ms() - t0;
    const Options& o = m.opt;
    const size_t KV = clog.size();
    std::vector<int32_t> history;
    auto pick_c0 = [&]() -> int32_t {
        if (o.greedy) return argmax(clog.data(), KV);
        for (size_t i = KV > 1024 ? KV - 1024 : 0; i < KV; ++i)
            if ((int32_t)i != codec_eos) clog[i] = -INFINITY;  // control codes are never sampled
        std::vector<int32_t> seen = history;
        std::sort(seen.begin(), seen.end());
        seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
        for (int32_t t : seen) clog[t] = clog[t] < 0 ? clog[t] * o.talker_repetition_penalty : clog[t] / o.talker_repetition_penalty;
        return sample(clog.data(), KV, o.talker_temperature, o.talker_top_k, o.talker_top_p, m.rng);
    };
    auto pick_cp = [&](const float* l, int n) { return (int)sample(l, (size_t)n, o.cp_temperature, o.cp_top_k, o.cp_top_p, m.rng); };
    int32_t c0 = pick_c0();
    out.codes.clear();
    double cp_ms = 0;
    t0 = now_ms();
    for (uint32_t step = 0; step < max_frames && c0 != codec_eos; ++step) {
        int32_t codes[16];
        double tc = now_ms();
        auto ce = codec_embed(c0);
        if (o.greedy) m.cp.predict_frame(hid.data(), ce.data(), c0, codes, sum.data());
        else m.cp.predict_frame_sampled(hid.data(), ce.data(), c0, codes, sum.data(), pick_cp);
        cp_ms += now_ms() - tc;
        history.push_back(c0);
        const float* text = step < R ? &out.trailing[(size_t)step * Dk] : tts_pad.data();
        for (uint32_t d = 0; d < Dk; ++d) emb[d] = sum[d] + text[d];
        talker_step(emb.data(), clog.data(), hid.data());
        out.codes.insert(out.codes.end(), codes, codes + 16);
        c0 = pick_c0();
    }
    m.st.talker_ms = now_ms() - t0 - cp_ms;
    m.st.cp_ms = cp_ms;
    m.st.frames = (uint32_t)(out.codes.size() / 16);
    m.st.talker_hits = m.talker.hits;
    m.st.talker_misses = m.talker.misses;
    m.mark();

    t0 = now_ms();
    out.wav = code2wav(out.codes, m.opt.c2w_chunk, m.opt.c2w_left_context);
    m.st.code2wav_ms = now_ms() - t0;
    m.mark();
    return true;
}

}  // namespace uomni
