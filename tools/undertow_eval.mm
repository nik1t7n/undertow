// undertow_eval (D33): teacher-forced quality of a q4mob bundle against a reference bundle, measured by the
// engine itself (the same Metal kernels that decode), so every expert format is judged exactly as it runs.
//
// usage:
//   undertow_eval REF_BUNDLE --text F [--text F2 ...] [--max-tokens N] [--cache C] --save-ref OUT.bin
//   undertow_eval CAND_BUNDLE --text F [...] [--max-tokens N] [--cache C] --ref OUT.bin [--turbo R]
//
// Each text is tokenized as plain text (no chat template) and fed one token at a time (T=1, logits on). The
// reference run stores log-softmax rows as fp16 (N x vocab x 2 bytes). The candidate run reports, per text and
// overall: mean KL(ref || cand) in nats, top-1 agreement (argmax equal), and perplexity of the true next token
// for both. Use --cache large enough for all experts (e.g. 10496) so the measurement does not depend on IO.
#import <Foundation/Foundation.h>
#include "q4mob_engine.h"
#include "q4mob_tokenizer.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static inline uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

static void log_softmax(const float* x, int n, std::vector<float>& out) {
    out.resize(size_t(n));
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp(double(x[i] - mx));
    const float lse = mx + float(std::log(s));
    for (int i = 0; i < n; ++i) out[size_t(i)] = x[i] - lse;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: undertow_eval BUNDLE --text F [...] (--save-ref OUT | --ref IN)\n"); return 2; }
        std::string bundle = argv[1], metal = "engine/q4mob_kernels.metal", save_ref, ref_in;
        std::vector<std::string> texts;
        int max_tokens = 512, cache = 10496, turbo = -1;
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--metal") metal = next();
            else if (a == "--text") texts.push_back(next());
            else if (a == "--max-tokens") max_tokens = atoi(next().c_str());
            else if (a == "--cache") cache = atoi(next().c_str());
            else if (a == "--save-ref") save_ref = next();
            else if (a == "--ref") ref_in = next();
            else if (a == "--turbo") turbo = atoi(next().c_str());
        }
        if (texts.empty() || (save_ref.empty() == ref_in.empty())) { fprintf(stderr, "need --text and exactly one of --save-ref / --ref\n"); return 2; }
        std::string err;
        q4mob::Tokenizer tok;
        if (!tok.load(bundle + "/tiktoken.model", err) && !tok.load_hf_json(bundle + "/tokenizer.json", err)) {
            fprintf(stderr, "tokenizer: %s\n", err.c_str()); return 1;
        }
        std::vector<std::vector<int32_t>> seqs;
        int longest = 0;
        for (auto& t : texts) {
            std::ifstream f(t); std::stringstream ss; ss << f.rdbuf();
            auto ids = tok.encode(ss.str());
            if ((int)ids.size() > max_tokens + 1) ids.resize(size_t(max_tokens + 1));
            longest = std::max(longest, (int)ids.size());
            seqs.push_back(ids);
        }
        q4mob::Engine eng;
        if (!eng.load(bundle, metal, longest + 16, err, cache, false)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
        if (turbo >= 0) eng.set_tail_skip_rank(turbo);
        const int V = eng.vocab_size();
        printf("loaded %s cache=%d active=%d fp=%.2f GiB vocab=%d texts=%zu\n", bundle.c_str(), cache,
               eng.cache_active_slots(), eng.footprint_gib(), V, seqs.size());

        FILE* fref = nullptr;
        if (!save_ref.empty()) fref = fopen(save_ref.c_str(), "wb");
        else fref = fopen(ref_in.c_str(), "rb");
        if (!fref) { fprintf(stderr, "cannot open ref file\n"); return 1; }
        if (!save_ref.empty()) { uint32_t hdr[2] = {0x55455631u, uint32_t(V)}; fwrite(hdr, 4, 2, fref); }
        else {
            uint32_t hdr[2] = {0, 0};
            if (fread(hdr, 4, 2, fref) != 2 || hdr[0] != 0x55455631u || int(hdr[1]) != V) { fprintf(stderr, "bad ref file\n"); return 1; }
        }
        std::vector<float> lp;
        std::vector<uint16_t> row16((size_t)V);
        double tot_kl = 0, tot_nll_c = 0, tot_nll_r = 0; long tot_n = 0, tot_agree = 0;
        double t0 = CFAbsoluteTimeGetCurrent();
        for (size_t si = 0; si < seqs.size(); ++si) {
            const auto& ids = seqs[si];
            eng.reset_state();
            double kl = 0, nll_c = 0, nll_r = 0; long n = 0, agree = 0;
            for (size_t t = 0; t + 1 < ids.size(); ++t) {
                eng.step(ids[t], true);
                log_softmax(eng.logits_row(0), V, lp);
                const int32_t y = ids[t + 1];
                if (fref && !save_ref.empty()) {
                    for (int i = 0; i < V; ++i) row16[size_t(i)] = f2h(std::max(lp[size_t(i)], -60000.0f));
                    fwrite(row16.data(), 2, size_t(V), fref);
                    nll_r += -lp[size_t(y)];
                } else {
                    if (fread(row16.data(), 2, size_t(V), fref) != size_t(V)) { fprintf(stderr, "ref file too short\n"); return 1; }
                    double k = 0; int am_r = 0, am_c = 0; float br = -INFINITY, bc = -INFINITY;
                    for (int i = 0; i < V; ++i) {
                        const float r = h2f(row16[size_t(i)]), c = lp[size_t(i)];
                        if (r > -30.0f) k += std::exp(double(r)) * double(r - c);
                        if (r > br) { br = r; am_r = i; }
                        if (c > bc) { bc = c; am_c = i; }
                    }
                    kl += k; agree += (am_r == am_c);
                    nll_r += -h2f(row16[size_t(y)]);
                }
                nll_c += -lp[size_t(y)];
                n++;
            }
            if (save_ref.empty())
                printf("text %zu (%s): n=%ld KL=%.4f top1=%.1f%% ppl_ref=%.3f ppl=%.3f\n", si, texts[si].c_str(), n, kl / n,
                       100.0 * agree / n, std::exp(nll_r / n), std::exp(nll_c / n));
            else
                printf("text %zu (%s): n=%ld ppl=%.3f\n", si, texts[si].c_str(), n, std::exp(nll_c / n));
            tot_kl += kl; tot_nll_c += nll_c; tot_nll_r += nll_r; tot_n += n; tot_agree += agree;
        }
        fclose(fref);
        const double secs = CFAbsoluteTimeGetCurrent() - t0;
        if (save_ref.empty())
            printf("EVAL n=%ld KL=%.4f top1=%.2f%% ppl_ref=%.3f ppl=%.3f dppl=%+.3f (%.1fs)\n", tot_n, tot_kl / tot_n,
                   100.0 * tot_agree / tot_n, std::exp(tot_nll_r / tot_n), std::exp(tot_nll_c / tot_n),
                   std::exp(tot_nll_c / tot_n) - std::exp(tot_nll_r / tot_n), secs);
        else
            printf("REF n=%ld ppl=%.3f (%.1fs)\n", tot_n, std::exp(tot_nll_c / tot_n), secs);
        return 0;
    }
}
