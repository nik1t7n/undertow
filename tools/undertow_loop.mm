#include "uloop_engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s <bundle.uloop> --prompt \"...\" [options]\n"
            "Options:\n"
            "  --prompt TEXT         User prompt\n"
            "  --system TEXT         Optional system prompt\n"
            "  --max-tokens N        Max generated tokens (default: 256)\n"
            "  --max-seq N           Max KV sequence length (default: 4096)\n"
            "  --kv-quant MODE       KV cache format: fp16 | q8 | q4 | q8h | q4h (h = Hadamard-rotated; default q8h)\n"
            "  --loops N             Override recurrent loop count (0 = bundle default)\n"
            "  --exit-threshold F    Early exit CDF threshold (e.g. 0.5-0.9 for Ouro)\n"
            "  --exit-kv MODE        Early exit KV for skipped loops: copy (last loop's K/V, default) | none\n"
            "  --temp F              Sampling temperature (0.0 = greedy, default: 0.0)\n"
            "  --top-p F             Nucleus top-p (default: 0.95)\n"
            "  --top-k N             Top-k (default: 20)\n"
            "  --seed N              RNG seed (default: 42)\n"
            "  --spec-k N            Self-Speculative Loop batch size (-1=auto, 0=off, 2..8=fixed, default: -1)\n"
            "  --no-burst            Disable BurstEdit context n-gram drafting\n"
            "  --exact               Batched passes bit-identical to plain decode (slower)\n"
            "  --no-thinking         Disable thinking trace\n"
            "  --raw                 Send prompt verbatim without chat template\n"
            "  --shader PATH         Path to uloop_kernels.metal\n",
            prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    std::string bundle = argv[1];
    std::string shader = "engine/uloop_kernels.metal";
    std::string kv_quant = "q8h";
    UloopGenParams p;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", f); exit(2); }
            return argv[++i];
        };
        if (a == "--prompt")              p.prompt = need("--prompt");
        else if (a == "--system")         p.system_prompt = need("--system");
        else if (a == "--max-tokens")     p.max_tokens = atoi(need("--max-tokens").c_str());
        else if (a == "--max-seq")        p.max_seq = atoi(need("--max-seq").c_str());
        else if (a == "--kv-quant")       kv_quant = need("--kv-quant");
        else if (a == "--loops")          p.override_loops = atoi(need("--loops").c_str());
        else if (a == "--exit-threshold") p.early_exit_threshold = (float)atof(need("--exit-threshold").c_str());
        else if (a == "--exit-kv")        p.exit_kv_fill = need("--exit-kv") != "none";
        else if (a == "--temp")           p.temperature = (float)atof(need("--temp").c_str());
        else if (a == "--top-p")          p.top_p = (float)atof(need("--top-p").c_str());
        else if (a == "--top-k")          p.top_k = atoi(need("--top-k").c_str());
        else if (a == "--seed")           p.seed = strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "--spec-k")         p.spec_k = atoi(need("--spec-k").c_str());
        else if (a == "--no-burst")       p.enable_burst_edit = false;
        else if (a == "--exact")          p.exact_batch = true;
        else if (a == "--no-thinking")    p.enable_thinking = false;
        else if (a == "--raw")            p.raw_prompt = true;
        else if (a == "--shader")         shader = need("--shader");
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (p.prompt.empty()) { fprintf(stderr, "Error: --prompt is required\n"); return 2; }

    UloopEngine eng;
    if (!eng.load_bundle(bundle, shader, p.max_seq, kv_quant)) {
        fprintf(stderr, "Failed to load %s\n", bundle.c_str());
        return 1;
    }
    bool ok = eng.generate(p, [](const std::string& piece, int, int) {
        fwrite(piece.data(), 1, piece.size(), stdout);
        fflush(stdout);
        return true;
    });
    return ok ? 0 : 1;
}
