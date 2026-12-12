<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="112" height="112" />
  <h1>Undertow</h1>
  <p><strong>Stream frontier LLMs off SSD on Apple Silicon.</strong></p>

  <p>
    <a href="#why"><img src="https://img.shields.io/badge/Apple%20Silicon-M--Series%20%2B%20A--Series-0f172a?style=flat-square&logo=apple&logoColor=white" height="20" alt="Apple Silicon" /></a>
    <a href="#how-it-works"><img src="https://img.shields.io/badge/Metal%203-MTLIO%20Streaming-1d4ed8?style=flat-square" height="20" alt="Metal 3 + MTLIO" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Build-Zero%20Xcode-0284c7?style=flat-square" height="20" alt="Zero Xcode" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" height="20" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#why">Why</a> &middot;
    <a href="#how-it-works">Architecture</a> &middot;
    <a href="#real-silicon">Real Silicon</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/low-ram-and-turbo-playbook.md">Docs</a>
  </p>
</div>

---

**Undertow** is an open-source Metal 3 + NVMe streaming inference engine and native SwiftUI app for Apple Silicon. It runs massive Mixture-of-Experts models in a fraction of their RAM footprint - self-tuning to your chip and SSD, with zero swap thrashing and zero Xcode.

## Why

Modern MoE models weigh **30-100+ GB** on disk, yet each token activates only a small slice of parameters. Waiting for RAM to catch up is the wrong game.

**Undertow turns unified memory, Metal 3, and Apple's NVMe flash into one continuous streaming pipeline.** Your RAM holds only a lean backbone and the hottest experts; everything else glides off SSD straight into GPU compute on demand.

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-dark.svg" alt="Undertow streaming inference architecture" width="100%" />
  </picture>
</p>

- **Direct Flash-to-GPU Streaming:** `MTLIOCommandQueue` with `F_GLOBAL_NOCACHE` streams experts straight into Metal buffers under active GPU compute - zero OS page-cache bloat.
- **Model-Agnostic Backbone Compression:** Automated KL-bounded sensitivity calibration ([tools/calibrate_resident.py](tools/calibrate_resident.py)) shrinks the always-resident skeleton ~35-40% without hurting quality, multiplying live cache capacity.
- **Zipfian Hot/Cold Tiering + Hadamard-128 GPTQ:** Hot experts stay Q4; the cold tail uses Walsh-Hadamard-128 rotated `Q2/Q3` with MSE/GPTQ calibration (`tools/cold_quant.py`, `tools/cold_gptq.py`) decoded on the fly in Metal registers, cutting SSD bytes/token by 26-38% while improving quality ([D33](docs/d33_v2_cold_ssd.md)).
- **Zero-Constant Self-Tuning:** Live paired `2*SE` probes tune prefetch depth and speculative drafting (`0..3`) to your exact chip, SSD, and prompt.
- **Polite OS Memory Citizenship:** An eviction-probe RAM governor expands when your Mac is free and yields physical pages back via `MADV_FREE_REUSABLE` the instant other apps need memory.
- **Universal Multi-Slot Continuous Batching & Native HTTP Server:** Architecture-agnostic core (standard GQA-MoE and hybrid GDN+GQA) with GPU-side expert routing, 1-CB all-hit fast path, exact prefix anchors, millisecond state forking, and a zero-dependency C++20 server (`undertow_serve`) speaking OpenAI Chat Completions, OpenAI Responses and Anthropic Messages 1-to-1: tool calls, separated reasoning, schema-constrained JSON, prompt-cache accounting, API keys, queue limits and graceful drain ([D34](docs/d34_v3_serve_api.md)).
- **Native macOS App, Zero Xcode:** Pure SwiftUI + AppKit + Metal (`Undertow.app`) with multi-model switching, RAM ceiling presets, local memory, and a progressive-disclosure live telemetry inspector.

## Real Silicon

Tested across Apple Silicon with a **32 GiB MoE (`Qwen4-35B-A3B`)** capped under **2.9 GiB RAM**, `0` swapouts, nominal thermals:

| Profile | Physical RAM | Decode Speed | Notes |
|---|---:|---:|---|
| Naive NVMe Offload | `2.84 GiB` | `12.6 tok/s` | Baseline streaming |
| **Undertow Exact** | `2.86 GiB` | **`18.6 - 23.8 tok/s`** | Exact routing, auto-compressed + Had-128 cold |
| **Undertow Compact** | **`2.44 GiB`** | **`19.4 tok/s`** | Ultra-low RAM + opt-in decode tail-skip |
| **Undertow Turbo** | **`2.85 GiB`** | **`22.8 - 29.4 tok/s`** | **+82%** over baseline, `0` swapouts |

> The same universal Metal 3 + NVMe core also runs **Qwen3-Next-80B-A3B** (48L, 512 experts, 1.1 GiB resident backbone) at **`14 - 19 tok/s`** off cold SSD in **`~5 GiB` RAM** ([D32](docs/d32_v1_80b.md)), runs **Qwen4-35B-A3B** on an **iPhone 17 Pro (`A19 Pro`)** at **`11.4 tok/s`** inside **`2.69 GiB` RAM**, and powers **Undertow-DiT** (`Ideogram-4.6-dev-fp8`, `16.7 GiB` dense Flow-Matching DiT) at **`11.4s` (`512px`, `2.67 GiB` RAM)** and **`33.1s` (`1024px`, `3.36 GiB` RAM)** with built-in Img2Img editing and LAN/Tailscale remote compute nodes (`undertowd`).

Full ablations, perplexity curves, and rejected experiments: [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md), [docs/dit-streaming-playbook.md](docs/dit-streaming-playbook.md), and [docs/decisions.md](docs/decisions.md).

## Quick Start

Requires any Apple Silicon Mac (**macOS 14+**) and Apple Command Line Tools (`xcode-select --install`) - no Xcode needed.

```bash
git clone https://github.com/nik1t7n/undertow.git
cd undertow

# Build CLI & benchmark tools
make

# Build & install native Undertow.app to /Applications
python3 app/build_app.py --install
open /Applications/Undertow.app
```

### Pack & Optimize a Model

Drop bundles into `~/undertow-data/` for automatic discovery in `Undertow.app`:

```bash
# 1. Pack any MLX/HF safetensors MoE into streaming .q4mob format
python3 tools/pack_universal_moe.py /path/to/checkpoint ~/undertow-data/model.q4mob

# 2. Compress resident backbone (use calibrate_resident.py for new model families)
python3 tools/repack_resident.py ~/undertow-data/model.q4mob docs/qwen4_resident_policy_lite.json ~/undertow-data/model-lite.q4mob

# 3. Tier hot Q4 / cold Hadamard-128 Q2-Q3 experts + warm-start heat profile
python3 tools/repack_experts.py ~/undertow-data/model-lite.q4mob ~/undertow-data/model-turbo.q4mob --hot-ratio 0.35

# Run self-tuning CLI decode
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/model-turbo.q4mob \
  --prompt "Explain how TCP BBR differs from CUBIC." --max-new 256 --cache 768 --mtp --turbo 6

# Or launch the native multi-slot HTTP server (OpenAI Chat + Responses + Anthropic Messages)
./out/undertow_serve ~/undertow-data/model-turbo.q4mob --port 8080 --cache 1024 --max-slots 10 --api-key "$KEY"
```

<details>
<summary><strong>CLI Flags & Environment Variables</strong></summary>

| Option | Effect |
|---|---|
| `--cache N` | Expert pool ceiling in slots (dynamically scaled when governor is active) |
| `--mtp` | Enable Multi-Token Prediction speculative decoding |
| `--max-drafts D` / `--prefetch K` | Override `OnlineTuner` drafts (`0..3`) or prefetch depth (`0..12`) |
| `--turbo R` | Opt-in decode-only miss tail-skip for ranks `>= R` (`6` recommended) |
| `UNDERTOW_RAM_GOVERNOR=1` | Enable live eviction-probe RAM scaling (`MADV_FREE_REUSABLE`) |
| `UNDERTOW_WARM_START=0` | Disable `expert_profile.bin` preloading on model open |
| `UNDERTOW_SPLIT_MOE=1` | Opt-in split hit/miss GPU+SSD dispatch (off by default; see D11) |
| `UNDERTOW_SYNC=1` | Legacy synchronous single-layer path for A/B debugging |

</details>

## Layout & Credits

- `engine/` - Metal 3 + `MTLIOCommandQueue` engine, shaders, RAM governor, `2*SE` autotuner
- `app/` - Native SwiftUI + AppKit desktop app, ObjC++ bridge, icon, zero-Xcode builder
- `tools/` - Packers, KL sensitivity calibrator, Hadamard expert tiering, CLI, and native multi-slot HTTP server (`undertow_serve`)
- `stage0/` & `stage1/` - Apple Silicon probes, cache simulator, parity & acceptance harnesses
- `docs/` - Engineering decision log ([decisions.md](docs/decisions.md), [D32 80B](docs/d32_v1_80b.md), [D33 Cold SSD](docs/d33_v2_cold_ssd.md), [D34 Serve API](docs/d34_v3_serve_api.md)), [low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md), & [dit-streaming-playbook.md](docs/dit-streaming-playbook.md)

Inspired by [lxe/inference-optimization](https://github.com/lxe/inference-optimization) and built alongside the Apple MLX ecosystem. Released under the [MIT License](LICENSE).
