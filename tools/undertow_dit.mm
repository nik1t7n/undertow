#include "udit_engine.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s <bundle.udit> --prompt \"...\" [options]\n"
            "Options:\n"
            "  --prompt TEXT        Text prompt (or JSON structured prompt)\n"
            "  --ref PATH           Reference image (PNG/JPG) for editing\n"
            "  --mask PATH          Grayscale edit mask PNG (white=edit, black=keep original)\n"
            "  --out PATH           Output PNG path (default: out.png)\n"
            "  --width N            Output width, multiple of 16 (default: 512)\n"
            "  --height N           Output height, multiple of 16 (default: 512)\n"
            "  --steps N            Euler flow-matching steps (default: 12)\n"
            "  --seed N             Random seed (default: 42)\n"
            "  --freeze-cond N      Cond-KV Freeze: refresh text+ref KV every N steps (0=off, e.g. 4 or 6)\n"
            "  --taylor             Opt-in 2nd-order TaylorSeer forecasting\n"
            "  --preview-dir DIR    Save full-VAE progressive previews (step_04.png, step_08.png)\n"
            "  --live-preview PATH  Save instant 0-RAM linear latent preview PNG after every step\n"
            "  --json-events        Emit machine-readable @@UDIT_EVENT lines for GUI frontends\n"
            "  --shader PATH        Path to udit_kernels.metal (default: engine/udit_kernels.metal)\n",
            prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    std::string bundle = argv[1];
    std::string shader = "engine/udit_kernels.metal";
    std::string vae_rt_in;
    UditGenParams p;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", flag); exit(2); }
            return argv[++i];
        };
        if (a == "--prompt")          p.prompt = need("--prompt");
        else if (a == "--ref")        p.ref_image_path = need("--ref");
        else if (a == "--mask")       p.mask_image_path = need("--mask");
        else if (a == "--out")        p.out_image_path = need("--out");
        else if (a == "--width")      p.width = atoi(need("--width").c_str());
        else if (a == "--height")     p.height = atoi(need("--height").c_str());
        else if (a == "--steps")      p.num_steps = atoi(need("--steps").c_str());
        else if (a == "--seed")        p.seed = strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "--freeze-cond") p.freeze_cond_period = atoi(need("--freeze-cond").c_str());
        else if (a == "--taylor")      p.taylor_forecast = true;
        else if (a == "--preview-dir") p.preview_dir = need("--preview-dir");
        else if (a == "--live-preview") p.live_preview_path = need("--live-preview");
        else if (a == "--json-events") p.json_events = true;
        else if (a == "--shader")      shader = need("--shader");
        else if (a == "--vae-rt")     vae_rt_in = need("--vae-rt");
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    UditEngine eng;
    if (!vae_rt_in.empty()) {
        return eng.vae_roundtrip(bundle, shader, vae_rt_in, p.out_image_path, p.width, p.height) ? 0 : 1;
    }
    if (p.prompt.empty()) { fprintf(stderr, "Error: --prompt is required\n"); return 2; }

    if (!eng.load_bundle(bundle, shader)) {
        fprintf(stderr, "Failed to load bundle %s\n", bundle.c_str());
        return 1;
    }
    if (!eng.generate(p)) {
        fprintf(stderr, "Generation failed\n");
        return 1;
    }
    return 0;
}
