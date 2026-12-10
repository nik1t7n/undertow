#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct UditGenParams {
    std::string prompt;
    std::string ref_image_path;  // empty for T2I, path to PNG/JPG for image editing
    std::string mask_image_path; // optional grayscale mask PNG (white=edit, black=keep locked) for region inpainting
    std::string out_image_path = "out.png";
    int width  = 512;           // multiple of 16 (32 for edit); default 512 for fast Stage 1 verify, supports up to 4096
    int height = 512;
    int num_steps = 12;         // Ideogram 4.6 default: 12 CFG-free Euler steps
    float mu    = 1.25f;
    float std_v = 2.25f;
    float alpha = 0.25f;
    uint64_t seed = 42;
    bool taylor_forecast = false; // Opt-in: 2nd-order TaylorSeer step forecasting
    int freeze_cond_period = 0;   // Stage 2 Cond-KV Freeze: 0=off, N>0 refreshes cond KV every N steps (e.g. 4 -> recomputes steps 0,4,8)
    std::string preview_dir;      // Optional dir to save full VAE previews (step_04.png, step_08.png)
    std::string live_preview_path;// Stage 2: atomic 0.4ms 0-RAM live latent preview PNG updated after every step
    bool json_events = false;     // Emit @@UDIT_EVENT {...} JSON lines for Undertow.app UI
    bool verbose = true;
};

struct UditGenStats {
    double text_encode_sec = 0.0;
    double ref_encode_sec  = 0.0;
    double dit_total_sec   = 0.0;
    double dit_ms_per_layer = 0.0;
    double vae_decode_sec  = 0.0;
    double total_sec       = 0.0;
    double peak_footprint_gib = 0.0;
    uint64_t swapouts_delta = 0;
    std::string thermal_end;
    int num_text_tokens = 0;
    int num_ref_tokens  = 0;
    int num_img_tokens  = 0;
};

class UditEngine {
public:
    UditEngine();
    ~UditEngine();

    bool load_bundle(const std::string& bundle_dir, const std::string& metal_shader_path);
    bool generate(const UditGenParams& params, UditGenStats* stats_out = nullptr);
    bool vae_roundtrip(const std::string& bundle_dir, const std::string& metal_shader_path,
                       const std::string& in_png, const std::string& out_png, int W, int H);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};
