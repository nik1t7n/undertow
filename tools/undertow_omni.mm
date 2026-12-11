// undertow-omni: speech-to-speech with Qwen3-Omni-30B-A3B on the uomni engine.
//
//   undertow_omni BUNDLE --in question.wav --out answer.wav [--speaker ethan|chelsie|aiden]
//                 [--max-tokens 200] [--max-frames 600] [--thinker-slots N] [--talker-slots N]
//                 [--c2w-first 6] [--c2w-chunk 25] [--kernels engine/uomni_kernels.metal] [--greedy] [--seed N]
//                 [--ref DIR] [--json OUT]
//
// --ref DIR (from tools/uomni_ref_dump.py) adds a node-by-node parity report against MLX: mel, AuT, prompt,
// Thinker (teacher-forced), Talker inputs, Talker + CodePredictor (teacher-forced), Code2Wav, then the free run.
#import <AVFoundation/AVFoundation.h>
#import <Foundation/Foundation.h>
#include "uomni_engine.h"
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace uomni;

static bool read_audio_16k(const std::string& path, std::vector<float>& out, std::string& err) {
    @autoreleasepool {
        NSError* e = nil;
        AVAudioFile* f = [[AVAudioFile alloc] initForReading:[NSURL fileURLWithPath:@(path.c_str())] error:&e];
        if (!f) { err = "cannot read " + path; return false; }
        AVAudioFormat* dst = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32 sampleRate:16000
                                                                channels:1 interleaved:NO];
        AVAudioConverter* conv = [[AVAudioConverter alloc] initFromFormat:f.processingFormat toFormat:dst];
        AVAudioPCMBuffer* in = [[AVAudioPCMBuffer alloc] initWithPCMFormat:f.processingFormat
                                                            frameCapacity:(AVAudioFrameCount)f.length];
        if (![f readIntoBuffer:in error:&e]) { err = "decode failed " + path; return false; }
        AVAudioFrameCount cap = (AVAudioFrameCount)(f.length * 16000.0 / f.processingFormat.sampleRate) + 1024;
        AVAudioPCMBuffer* o = [[AVAudioPCMBuffer alloc] initWithPCMFormat:dst frameCapacity:cap];
        __block bool fed = false;
        [conv convertToBuffer:o error:&e withInputFromBlock:^AVAudioBuffer*(AVAudioPacketCount, AVAudioConverterInputStatus* st) {
            if (fed) { *st = AVAudioConverterInputStatus_EndOfStream; return nil; }
            fed = true;
            *st = AVAudioConverterInputStatus_HaveData;
            return in;
        }];
        out.assign(o.floatChannelData[0], o.floatChannelData[0] + o.frameLength);
        return true;
    }
}

static bool write_wav_24k(const std::string& path, const std::vector<float>& w) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    uint32_t n = (uint32_t)w.size(), data = n * 2, riff = 36 + data, sr = 24000, br = sr * 2, fmt = 16;
    uint16_t pcm = 1, ch = 1, ba = 2, bits = 16;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); fwrite(&fmt, 4, 1, f);
    fwrite(&pcm, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f);
    fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f); fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    for (float v : w) { int16_t s = (int16_t)std::lrint(std::fmax(-1.f, std::fmin(1.f, v)) * 32767.f); fwrite(&s, 2, 1, f); }
    fclose(f);
    return true;
}

template <typename T>
static std::vector<T> npy(const std::string& path) {
    std::vector<T> out;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); return out; }
    uint8_t h[10];
    fread(h, 1, 10, f);
    uint16_t hl = h[8] | (h[9] << 8);
    fseek(f, 0, SEEK_END);
    long end = ftell(f);
    fseek(f, 10 + hl, SEEK_SET);
    out.resize((size_t)(end - 10 - hl) / sizeof(T));
    fread(out.data(), sizeof(T), out.size(), f);
    fclose(f);
    return out;
}

struct Cmp { double cos = 0, max_abs = 0, mean_abs = 0, min_row_cos = 1; size_t min_row = 0; };
static Cmp compare(const float* a, const float* b, size_t n, size_t row = 0) {
    Cmp c;
    double dot = 0, na = 0, nb = 0, rd = 0, ra = 0, rb = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = b[i], d = std::fabs(x - y);
        dot += x * y; na += x * x; nb += y * y; c.mean_abs += d;
        if (d > c.max_abs) c.max_abs = d;
        if (row) {
            rd += x * y; ra += x * x; rb += y * y;
            if ((i + 1) % row == 0) {
                double rc = rd / (std::sqrt(ra * rb) + 1e-30);
                if (rc < c.min_row_cos) { c.min_row_cos = rc; c.min_row = i / row; }
                rd = ra = rb = 0;
            }
        }
    }
    c.cos = dot / (std::sqrt(na * nb) + 1e-30);
    c.mean_abs /= (double)std::max<size_t>(n, 1);
    return c;
}
static void line(const char* node, const Cmp& c, const char* extra = "") {
    printf("  %-22s cos %.6f  min-row %.6f (row %zu)  max|d| %.5f  mean|d| %.6f %s\n", node, c.cos, c.min_row_cos,
           c.min_row, c.max_abs, c.mean_abs, extra);
}

static void parity(Engine& eng, const std::string& ref, const std::vector<float>& wav16k) {
    printf("\n=== PARITY vs MLX reference %s ===\n", ref.c_str());
    const size_t Dt = 2048, Dk = 1024;
    // 1. mel
    uint32_t T_mel = 0, n_audio = 0;
    auto mel = eng.mel(wav16k, T_mel);
    auto rmel = npy<float>(ref + "/mel.npy");
    if (rmel.size() == mel.size()) line("mel [128 x T]", compare(mel.data(), rmel.data(), mel.size(), T_mel));
    else printf("  mel size differs: ours %zu ref %zu\n", mel.size(), rmel.size());
    // 2. AuT
    auto aud = eng.encode_audio(mel, T_mel, n_audio);
    auto raud = npy<float>(ref + "/audio_embeds.npy");
    if (raud.size() == aud.size()) line("AuT [N x 2048]", compare(aud.data(), raud.data(), aud.size(), Dt));
    else printf("  AuT rows differ: ours %u ref %zu\n", n_audio, raud.size() / Dt);
    // 3. prompt
    auto rin = npy<int32_t>(ref + "/input_ids.npy");
    auto ids = eng.build_prompt((uint32_t)(raud.size() / Dt));
    printf("  %-22s %s (%zu tokens)\n", "prompt ids", ids == rin ? "identical" : "DIFFERENT", rin.size());
    if (ids != rin) {
        for (size_t i = 0; i < std::min(ids.size(), rin.size()); ++i)
            if (ids[i] != rin[i]) { printf("    first diff at %zu: ours %d ref %d\n", i, ids[i], rin[i]); break; }
    }
    // 4. Thinker teacher-forced on the reference sequence and reference audio rows
    auto rids = npy<int32_t>(ref + "/thinker_ids.npy");
    auto rhid = npy<float>(ref + "/thinker_hidden.npy");
    auto rtop = npy<float>(ref + "/thinker_top2.npy");
    size_t P = rin.size(), N = rids.size();
    std::vector<float> emb(N * Dt), hid(N * Dt), logits(eng.thinker_vocab());
    size_t ai = 0;
    for (size_t p = 0; p < N; ++p) {
        if (p < P && rids[p] == eng.audio_token_id() && ai < raud.size() / Dt) memcpy(&emb[p * Dt], &raud[ai++ * Dt], Dt * 4);
        else { auto e = eng.thinker_embed(rids[p]); memcpy(&emb[p * Dt], e.data(), Dt * 4); }
    }
    eng.thinker_reset();
    int agree = 0, total = 0, near_tie = 0;
    double worst_margin = 1e9;
    double t0 = now_ms();
    for (size_t p = 0; p < N; ++p) {
        bool want = p + 1 >= P && p + 1 < N;
        eng.thinker_step(&emb[p * Dt], want ? logits.data() : nullptr, &hid[p * Dt]);
        if (want) {
            int32_t ours = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
            ++total;
            if (ours == rids[p + 1]) ++agree;
            else {
                double margin = rtop[p * 4 + 1] - rtop[p * 4 + 3];
                worst_margin = std::fmin(worst_margin, margin);
                near_tie += margin < 0.25;
                printf("    thinker pos %zu: ours %d ref %d (ref top1-top2 margin %.3f)\n", p, ours, rids[p + 1], margin);
            }
        }
    }
    double tf_ms = now_ms() - t0;
    char buf[160];
    snprintf(buf, sizeof buf, "| next-token %d/%d agree (%d of the misses at margin < 0.25) | %.0f ms", agree, total,
             near_tie, tf_ms);
    line("Thinker hidden L24", compare(hid.data(), rhid.data(), hid.size(), Dt), buf);
    {   // the same sequence as one layer-major prefill (what speech_to_speech runs on the prompt)
        std::vector<float> hb(N * Dt), lb(eng.thinker_vocab());
        eng.thinker_reset();
        double tp = now_ms();
        eng.thinker_prefill(emb.data(), (uint32_t)N, lb.data(), hb.data());
        snprintf(buf, sizeof buf, "| %zu rows in %.0f ms (%.2f ms/row)", N, now_ms() - tp, (now_ms() - tp) / N);
        line("Thinker prefill L24", compare(hb.data(), rhid.data(), hb.size(), Dt), buf);
    }
    // 5. Talker inputs from the reference Thinker outputs
    std::vector<float> tin, trail, pad;
    std::string err;
    auto rtin = npy<float>(ref + "/talker_in.npy"), rtrail = npy<float>(ref + "/trailing.npy"), rpad = npy<float>(ref + "/tts_pad.npy");
    std::string speaker = "ethan";
    if (FILE* mf = fopen((ref + "/meta.json").c_str(), "r")) {
        char mb[4096] = {0};
        fread(mb, 1, sizeof mb - 1, mf);
        fclose(mf);
        if (strstr(mb, "\"chelsie\"")) speaker = "chelsie";
        if (strstr(mb, "\"aiden\"")) speaker = "aiden";
    }
    std::vector<float> rhid_full = rhid, remb = emb;
    if (eng.talker_inputs(rids, (uint32_t)P, rhid_full, remb, speaker, tin, trail, pad, err)) {
        if (tin.size() == rtin.size()) line("Talker prefill [L x 1024]", compare(tin.data(), rtin.data(), tin.size(), Dk));
        else printf("  talker_in rows differ: ours %zu ref %zu\n", tin.size() / Dk, rtin.size() / Dk);
        if (trail.size() == rtrail.size()) line("trailing text", compare(trail.data(), rtrail.data(), trail.size(), Dk));
        line("tts_pad", compare(pad.data(), rpad.data(), Dk));
    } else printf("  talker_inputs: %s\n", err.c_str());
    // 6. Talker + CodePredictor teacher-forced on reference inputs and codes
    auto rcodes = npy<int32_t>(ref + "/codes.npy");
    auto rttop = npy<float>(ref + "/talker_top2.npy");
    size_t F = rcodes.size() / 16, L = rtin.size() / Dk, R = rtrail.size() / Dk;
    std::vector<float> clog(eng.talker_vocab()), h(Dk), sum(Dk), in(Dk);
    eng.talker_reset();
    t0 = now_ms();
    for (size_t p = 0; p < L; ++p) eng.talker_step(&rtin[p * Dk], p + 1 == L ? clog.data() : nullptr, p + 1 == L ? h.data() : nullptr);
    int c0_ok = 0, cp_ok = 0, cp_total = 0, frame_ok = 0, c0_near = 0;
    for (size_t f = 0; f <= F; ++f) {
        int32_t ours = (int32_t)(std::max_element(clog.begin(), clog.end()) - clog.begin());
        int32_t want = f < F ? rcodes[f * 16] : eng.codec_eos_id();
        if (ours == want) ++c0_ok;
        else if (rttop[f * 4 + 1] - rttop[f * 4 + 3] < 0.25) ++c0_near;
        if (f == F) break;
        int32_t codes[16];
        eng.code_predict(h.data(), want, codes, sum.data());
        bool all = true;
        for (int k = 1; k < 16; ++k) { cp_total++; if (codes[k] == rcodes[f * 16 + k]) cp_ok++; else all = false; }
        frame_ok += all;
        eng.codes_embed_sum(&rcodes[f * 16], sum.data());
        const float* text = f < R ? &rtrail[f * Dk] : rpad.data();
        for (size_t d = 0; d < Dk; ++d) in[d] = sum[d] + text[d];
        eng.talker_step(in.data(), clog.data(), h.data());
    }
    printf("  %-22s c0 %d/%zu agree (%d of the misses at margin < 0.25) | CP c1..c15 %d/%d (%.2f%%), full frames %d/%zu | %.0f ms\n",
           "Talker+CP (forced)", c0_ok, F + 1, c0_near, cp_ok, cp_total, 100.0 * cp_ok / std::max(1, cp_total), frame_ok, F,
           now_ms() - t0);
    // 7. Code2Wav on the reference codes: one full decode, as the reference did, and the streaming chunking
    auto rwav = npy<float>(ref + "/wav.npy");
    t0 = now_ms();
    auto w_full = eng.code2wav(rcodes, (uint32_t)F, 25);
    double full_ms = now_ms() - t0;
    auto w_chunk = eng.code2wav(rcodes, 50, 25);
    size_t n = std::min(w_full.size(), rwav.size());
    snprintf(buf, sizeof buf, "| %zu samples, %.0f ms", n, full_ms);
    line("Code2Wav full", compare(w_full.data(), rwav.data(), n), buf);
    line("Code2Wav chunk 50/25", compare(w_chunk.data(), rwav.data(), std::min(w_chunk.size(), rwav.size())));
}

// ---- Serve mode (D19, D23): the model stays loaded; one JSON request per stdin line, events as stdout lines ----
// in:  {"id": "...", "wav": "/path/question.wav", "session": "...", "max_tokens": 400, "max_frames": 1500,
//       "speaker": "ethan"}            a question; the same "session" as the previous question continues that dialogue
//      {"t": "cancel", "id": "..."}    stop that question's answer now (barge-in); the part already said stays
//      {"t": "warm"}                   a small GPU job, sent when the user starts talking (first GPU job after quiet)
//      {"t": "reset"}                  forget the dialogue
// out: @@UOMNI {"t":"ready"} once, then per question {"t":"text"}, {"t":"audio","pcm":base64 int16 LE 24 kHz} chunks,
//      and {"t":"done", stats} or {"t":"error"}; {"t":"warm","ms"} per warm. undertowd turns these into SSE streams.
// A reader thread takes stdin, so a cancel reaches the engine while an answer runs.
static std::mutex g_out_mu;
static void emit_event(NSDictionary* d) {
    NSData* j = [NSJSONSerialization dataWithJSONObject:d options:0 error:nil];
    std::lock_guard<std::mutex> g(g_out_mu);
    printf("@@UOMNI %.*s\n", (int)j.length, (const char*)j.bytes);
    fflush(stdout);
}

static int serve(Engine& eng, const std::string& default_speaker, uint32_t def_tokens, uint32_t def_frames) {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<NSDictionary*> queue;
    std::string running;  // id of the question being answered
    bool eof = false;
    std::thread reader([&]() {
        char buf[1 << 16];
        while (fgets(buf, sizeof buf, stdin)) {
            @autoreleasepool {
                NSData* raw = [NSData dataWithBytes:buf length:strlen(buf)];
                NSDictionary* req = [NSJSONSerialization JSONObjectWithData:raw options:0 error:nil];
                if (![req isKindOfClass:[NSDictionary class]]) continue;
                std::lock_guard<std::mutex> g(mu);
                if ([req[@"t"] isEqual:@"cancel"]) {  // a cancel for a question still queued drops it there
                    std::string id = [req[@"id"] ?: @"" UTF8String];
                    if (!running.empty() && (id.empty() || id == running)) eng.cancel();
                    for (auto it = queue.begin(); it != queue.end();)
                        it = (!id.empty() && id == [(*it)[@"id"] ?: @"" UTF8String]) ? queue.erase(it) : it + 1;
                    continue;
                }
                queue.push_back(req);
            }
            cv.notify_one();
        }
        std::lock_guard<std::mutex> g(mu);
        eof = true;
        cv.notify_one();
    });
    reader.detach();

    emit_event(@{@"t": @"ready"});
    std::string session;
    double last_gpu = 0;  // end of the last GPU job: a warm right after one is skipped
    for (;;) {
        NSDictionary* req = nil;
        {
            std::unique_lock<std::mutex> g(mu);
            cv.wait(g, [&] { return eof || !queue.empty(); });
            if (queue.empty()) break;
            req = queue.front();
            queue.pop_front();
            if (!req[@"t"] || [req[@"t"] isEqual:@"ask"]) {
                running = [req[@"id"] ?: @"" UTF8String];
                eng.cancel(false);
            }
        }
        @autoreleasepool {
            NSString* rid = req[@"id"] ?: @"";
            NSString* t = req[@"t"] ?: @"ask";
            if ([t isEqual:@"warm"]) {
                bool fresh = now_ms() - last_gpu < 3000;
                double ms = fresh ? 0 : eng.warm();
                if (!fresh) last_gpu = now_ms();
                emit_event(@{@"t": @"warm", @"id": rid, @"ms": @(ms), @"skipped": @(fresh)});
                continue;
            }
            if ([t isEqual:@"reset"]) {
                eng.reset_conversation();
                session.clear();
                emit_event(@{@"t": @"reset", @"id": rid});
                continue;
            }
            std::string sess = req[@"session"] ? [req[@"session"] UTF8String] : "";
            if (sess.empty() || sess != session) eng.reset_conversation();  // a new dialogue
            session = sess;
            std::string path = [req[@"wav"] ?: @"" UTF8String];
            std::string speaker = req[@"speaker"] ? [req[@"speaker"] UTF8String] : default_speaker;
            uint32_t mt = req[@"max_tokens"] ? [req[@"max_tokens"] unsignedIntValue] : def_tokens;
            uint32_t mf = req[@"max_frames"] ? [req[@"max_frames"] unsignedIntValue] : def_frames;
            std::string err;
            std::vector<float> wav;
            auto finish = [&]() {
                std::lock_guard<std::mutex> g(mu);
                running.clear();
                eng.cancel(false);
                last_gpu = now_ms();
            };
            if (!read_audio_16k(path, wav, err)) {
                emit_event(@{@"t": @"error", @"id": rid, @"message": @(err.c_str())});
                finish();
                continue;
            }
            double t0 = now_ms();
            Reply r;
            auto audio = [&](const float* pcm, size_t n) {
                std::vector<int16_t> q(n);
                for (size_t i = 0; i < n; ++i) q[i] = (int16_t)std::lrint(std::max(-1.0f, std::min(1.0f, pcm[i])) * 32767.0f);
                NSData* d = [NSData dataWithBytes:q.data() length:n * 2];
                emit_event(@{@"t": @"audio", @"id": rid, @"sr": @24000, @"pcm": [d base64EncodedStringWithOptions:0],
                             @"at_ms": @((int)(now_ms() - t0))});
            };
            auto text = [&](const std::string& s) { emit_event(@{@"t": @"text", @"id": rid, @"text": @(s.c_str())}); };
            bool ok = eng.speech_to_speech(wav, speaker, mt, mf, r, err, audio, text);
            finish();
            if (!ok) {
                emit_event(@{@"t": @"error", @"id": rid, @"message": @(err.c_str())});
                continue;
            }
            const Stats& s = eng.stats();
            double wall = now_ms() - t0, audio_s = r.wav.size() / 24000.0;
            emit_event(@{@"t": @"done", @"id": rid, @"text": @(r.text.c_str()), @"question_s": @(wav.size() / 16000.0),
                         @"audio_s": @(audio_s), @"wall_ms": @(wall), @"first_audio_ms": @(s.first_audio_ms),
                         @"prefill_ms_per_tok": @(s.thinker_prefill_ms / std::max(1u, s.prompt_tokens - s.prefix_reused)),
                         @"decode_tok_s": @(1000.0 * s.gen_tokens / std::max(1.0, s.thinker_decode_ms)),
                         @"frame_ms": @(s.frame_ms / std::max(1u, s.frames)), @"realtime_x": @(audio_s * 1000.0 / std::max(1.0, wall)),
                         @"peak_fp_gib": @(s.peak_footprint_mib / 1024.0), @"prompt_tokens": @(s.prompt_tokens),
                         @"prefix_reused": @(s.prefix_reused), @"at_audio_ms": @(s.at_audio_ms),
                         @"at_prefill_ms": @(s.at_prefill_ms), @"at_talker_ms": @(s.at_talker_ms),
                         @"at_frames_ms": @(s.at_frames_ms), @"first_c2w_ms": @(s.first_c2w_ms),
                         @"gen_tokens": @(s.gen_tokens), @"frames": @(s.frames), @"thinker_eos": @(s.thinker_eos),
                         @"talker_eos": @(s.talker_eos), @"turns": @(s.turns), @"dropped_turns": @(s.dropped_turns),
                         @"cancelled": @(s.cancelled)});
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        if (argc < 2) { fprintf(stderr, "usage: undertow_omni BUNDLE --in Q.wav --out A.wav [options]\n"); return 2; }
        std::string bundle = argv[1], in, outp, ref, json, speaker = "ethan";
        uint32_t max_tokens = 200, max_frames = 600, repeat = 1;
        bool serve_mode = false, custom_system = false;
        Options opt;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--in") in = next();
            else if (a == "--out") outp = next();
            else if (a == "--speaker") speaker = next();
            else if (a == "--max-tokens") max_tokens = (uint32_t)std::stoul(next());
            else if (a == "--max-frames") max_frames = (uint32_t)std::stoul(next());
            else if (a == "--thinker-slots") opt.thinker_slots = (uint32_t)std::stoul(next());
            else if (a == "--talker-slots") opt.talker_slots = (uint32_t)std::stoul(next());
            else if (a == "--c2w-chunk") opt.c2w_chunk = (uint32_t)std::stoul(next());
            else if (a == "--repeat") repeat = (uint32_t)std::stoul(next());
            else if (a == "--c2w-first") opt.c2w_first = (uint32_t)std::stoul(next());
            else if (a == "--kernels") opt.kernels = next();
            else if (a == "--ref") ref = next();
            else if (a == "--greedy") opt.greedy = true;
            else if (a == "--cp-bf16") opt.cp_q8 = false;
            else if (a == "--no-map") opt.map_cold = false;
            else if (a == "--tail-skip") opt.tail_skip = (uint32_t)std::stoul(next());
            else if (a == "--max-seq") opt.max_seq = (uint32_t)std::stoul(next());
            else if (a == "--seed") opt.seed = std::stoull(next());
            else if (a == "--talker-temp") opt.talker_temperature_override = std::stof(next());  // A/B only: the bundle's generation_config wins otherwise
            else if (a == "--thinker-temp") opt.thinker_temperature = std::stof(next());
            else if (a == "--json") json = next();
            else if (a == "--serve") serve_mode = true;
            else if (a == "--system") { opt.system_prompt = next(); custom_system = true; }
            else if (a == "--voice-prompt") { opt.system_prompt = kVoiceSystemPrompt; custom_system = true; }
            else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
        std::string err;
        std::vector<float> wav;
        if (serve_mode) {
            opt.verbose = false;
            opt.conversation = true;
            if (!custom_system) opt.system_prompt = kVoiceSystemPrompt;  // live voice chat: the model card's prompt
            Engine eng;
            if (!eng.load(bundle, opt, err)) { emit_event(@{@"t": @"error", @"message": @(err.c_str())}); return 1; }
            return serve(eng, speaker, max_tokens, max_frames);
        }
        if (in.empty() || !read_audio_16k(in, wav, err)) { fprintf(stderr, "input: %s\n", err.c_str()); return 1; }
        Engine eng;
        double t0 = now_ms();
        if (!eng.load(bundle, opt, err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        double load_ms = now_ms() - t0;

        if (!ref.empty()) parity(eng, ref, wav);

        Reply r;
        double wall = 0;
        double b_pre = 1e9, b_dec = 0, b_frame = 1e9, b_first = 1e9, b_rt = 0;
        for (uint32_t rep = 0; rep < repeat; ++rep) {  // the model stays loaded: later runs show warm steady state
            t0 = now_ms();
            if (!eng.speech_to_speech(wav, speaker, max_tokens, max_frames, r, err)) { fprintf(stderr, "run: %s\n", err.c_str()); return 1; }
            wall = now_ms() - t0;
            const Stats& s = eng.stats();
            if (repeat > 1)
                printf("RUN %u: prefill %.2f ms/tok | decode %.1f tok/s | frame %.1f ms | first audio %.0f ms | code2wav %.0f ms | answer %.2fs in %.0f ms (%.1fx realtime)\n",
                       rep, s.thinker_prefill_ms / std::max(1u, s.prompt_tokens),
                       1000.0 * s.gen_tokens / std::max(1.0, s.thinker_decode_ms), s.frame_ms / std::max(1u, s.frames),
                       s.first_audio_ms, s.code2wav_ms, r.wav.size() / 24000.0, wall, r.wav.size() / 24.0 / wall);
            b_rt = std::max(b_rt, r.wav.size() / 24.0 / wall);
            b_pre = std::min(b_pre, s.thinker_prefill_ms / std::max(1u, s.prompt_tokens));
            b_dec = std::max(b_dec, 1000.0 * s.gen_tokens / std::max(1.0, s.thinker_decode_ms));
            b_frame = std::min(b_frame, s.frame_ms / std::max(1u, s.frames));
            b_first = std::min(b_first, s.first_audio_ms);
        }
        if (repeat > 1)  // the GPU may be shared: the best run is the closest to the machine's own speed
            printf("BEST of %u: prefill %.2f ms/tok | decode %.1f tok/s | frame %.1f ms | first audio %.0f ms | %.1fx realtime\n",
                   repeat, b_pre, b_dec, b_frame, b_first, b_rt);
        if (!outp.empty()) write_wav_24k(outp, r.wav);
        const Stats& s = eng.stats();
        double audio_s = r.wav.size() / 24000.0, q_s = wav.size() / 16000.0;
        printf("\nTEXT: %s\n", r.text.c_str());
        printf("RESULT question %.2fs -> answer %.2fs | wall %.0f ms (load %.0f) | mel %.1f ms | AuT %.1f ms\n", q_s, audio_s,
               wall, load_ms, s.mel_ms, s.aut_ms);
        printf("  thinker prefill %u tok %.0f ms (%.1f ms/tok) | decode %u tok %.0f ms (%.1f tok/s) | hit %.1f%%\n",
               s.prompt_tokens, s.thinker_prefill_ms, s.thinker_prefill_ms / std::max(1u, s.prompt_tokens), s.gen_tokens,
               s.thinker_decode_ms, 1000.0 * s.gen_tokens / std::max(1.0, s.thinker_decode_ms),
               100.0 * s.thinker_hits / std::max<uint64_t>(1, s.thinker_hits + s.thinker_misses));
        if (s.thinker_skipped) printf("  tail skip: %llu missed experts not read\n", (unsigned long long)s.thinker_skipped);
        printf("  talker prefill %.0f ms | %u frames: %.1f ms/frame (Talker + CP) | code2wav %.0f ms | %.2fx realtime | first audio %.0f ms | hit %.1f%%\n",
               s.talker_prefill_ms, s.frames, s.frame_ms / std::max(1u, s.frames), s.code2wav_ms,
               audio_s * 1000.0 / std::max(1.0, wall), s.first_audio_ms,
               100.0 * s.talker_hits / std::max<uint64_t>(1, s.talker_hits + s.talker_misses));
        printf("  peak footprint %.0f MiB | file-backed weights in RAM %.0f MiB\n", s.peak_footprint_mib, s.mapped_resident_mib);

        if (!ref.empty() && opt.greedy) {  // the MLX reference decodes greedily
            auto rids = npy<int32_t>(ref + "/thinker_ids.npy");
            auto rcodes = npy<int32_t>(ref + "/codes.npy");
            size_t same = 0;
            while (same < std::min(rids.size(), r.ids.size()) && rids[same] == r.ids[same]) ++same;
            size_t fr = std::min(rcodes.size(), r.codes.size()) / 16, c0 = 0, all = 0, first_div = fr;
            for (size_t f = 0; f < fr; ++f) {
                bool eq = true;
                for (int k = 0; k < 16; ++k) eq &= r.codes[f * 16 + k] == rcodes[f * 16 + k];
                c0 += r.codes[f * 16] == rcodes[f * 16];
                all += eq;
                if (!eq && first_div == fr) first_div = f;
            }
            printf("FREE RUN vs MLX: tokens identical %s (%zu/%zu match before first difference) | frames ours %zu ref %zu | "
                   "identical frames before first difference %zu, c0 equal %zu/%zu, all-16 equal %zu/%zu\n",
                   same == rids.size() && rids.size() == r.ids.size() ? "YES" : "NO", same, rids.size(), r.codes.size() / 16,
                   rcodes.size() / 16, first_div, c0, fr, all, fr);
        }
        if (!json.empty()) {
            FILE* f = fopen(json.c_str(), "w");
            if (f) {
                fprintf(f, "{\"question_s\":%.3f,\"answer_s\":%.3f,\"wall_ms\":%.1f,\"mel_ms\":%.2f,\"aut_ms\":%.2f,"
                           "\"prompt_tokens\":%u,\"prefill_ms\":%.1f,\"gen_tokens\":%u,\"decode_ms\":%.1f,\"frames\":%u,"
                           "\"frame_ms\":%.1f,\"first_audio_ms\":%.1f,\"code2wav_ms\":%.1f,\"peak_mib\":%.0f}\n",
                        q_s, audio_s, wall, s.mel_ms, s.aut_ms, s.prompt_tokens, s.thinker_prefill_ms, s.gen_tokens,
                        s.thinker_decode_ms, s.frames, s.frame_ms, s.first_audio_ms, s.code2wav_ms, s.peak_footprint_mib);
                fclose(f);
            }
        }
        return 0;
    }
}
