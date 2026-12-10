<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="116" height="116" />
  <h1>Undertow</h1>
  <p><strong>Your RAM shouldn't decide how smart your local AI is.</strong></p>
  <p>A bare-metal Metal 3 + NVMe streaming MoE engine and native SwiftUI app built for the entire Apple Silicon ecosystem.</p>

  <p>
    <a href="#why-undertow"><img src="https://img.shields.io/badge/Apple%20Silicon-M1%20--%20M5%20%2B%20A--Series-0f172a?style=flat-square&logo=apple&logoColor=white" height="20" alt="Apple Silicon" /></a>
    <a href="#how-it-works"><img src="https://img.shields.io/badge/Engine-Metal%203%20%2B%20MTLIO-1d4ed8?style=flat-square" height="20" alt="Metal 3 + MTLIO" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Build-Zero%20Xcode-0284c7?style=flat-square" height="20" alt="Zero Xcode" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" height="20" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#why-undertow">Why Undertow</a> &middot;
    <a href="#how-it-works">How It Works</a> &middot;
    <a href="#proven-on-real-silicon">Real Silicon</a> &middot;
    <a href="#native-macos-app">Native App</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/low-ram-and-turbo-playbook.md">Deep Dive</a>
  </p>
</div>

---

**Undertow** is a bare-metal Metal 3 + NVMe streaming inference engine and native SwiftUI app that runs frontier Mixture-of-Experts LLMs across Apple Silicon inside 2-3 GiB of RAM. It streams sparse experts directly from flash storage into GPU compute with live auto-tuning, zero swap thrashing, and zero Xcode required.

## Why Undertow

Frontier local AI hit a wall: modern Mixture-of-Experts (MoE) models weigh **30 to 100+ GB** on disk, yet every token only touches a tiny slice of parameters. Most runtimes still treat RAM like an all-or-nothing bucket - either buy a maxed-out workstation, crush the model into mush, or watch macOS freeze in swap hell.

**Undertow flips the math.** It treats Apple Silicon's unified memory, Metal 3 GPU, and absurdly fast NVMe flash as one continuous streaming pipeline. The active backbone stays pinned and compressed in a couple gigabytes of RAM, while sparse experts glide straight from SSD into Metal compute on demand - invisible, self-tuning, and polite to every other app running on your machine.

No hardcoded device profiles. No hand-tuned magic constants. No Xcode bloat. Just fast, quiet, native local intelligence on the Apple hardware you already own.

---

## How It Works

```mermaid
flowchart LR
    SSD["NVMe Flash Storage\nHot Q4 + Cold Hadamard Q2/Q3\n(Direct DMA, Zero Page-Cache Bloat)"] --> IO["MTLIOCommandQueue\nAsync L+1 Prefetch"]
    IO --> Cache["Dynamic mmap Expert Pool\nScan-Resistant LFU / LRU"]
    Gov["Live RAM Governor\nReacts to Real OS Pressure"] -. "expands when idle\nyields instantly under load" .-> Cache
    Backbone["Auto-Compressed Backbone\nKL-Calibrated Mixed Precision"] --> Metal["Pipelined Metal 3 Engine\nCoalesced Shaders + On-the-Fly Rotation"]
    Cache --> Metal
    Metal --> Tuner["Self-Tuning OnlineTuner\nLive Prefetch & Speculation Control"]
    Tuner --> App["Native SwiftUI App & CLI\nApple-Native UX + Live Telemetry"]
```

### Built to Generalize Across Models & Apple Silicon

- **Direct NVMe-to-Metal Streaming (`MTLIOCommandQueue`)**
  Experts stream straight from flash into GPU-visible buffers with `F_GLOBAL_NOCACHE`, keeping macOS file cache at zero. Command buffers and next-layer prefetches pipeline directly underneath active GPU compute via `MTLSharedEvent`.

- **Model-Agnostic Backbone Compression**
  Our KL-bounded calibrator ([tools/calibrate_resident.py](tools/calibrate_resident.py)) sweeps *any* MoE checkpoint, measures exact logit sensitivity per tensor role, and assigns mixed `Q4 / Q6 / Q8` automatically - protecting fragile layers while shrinking the always-resident footprint by ~35-40%. Less RAM spent on the skeleton means up to 3x more room for hot experts.

- **Universal Zipfian Hot/Cold Expert Tiering**
  Every MoE model obeys a steep power law: a small core of hot experts handles ~75%+ of real traffic, while the long cold tail fires rarely. Undertow keeps hot experts razor-sharp in Q4 and rotates cold experts through an orthogonal **Walsh-Hadamard-128** transform into compact `Q2/Q3` decoded on the fly in Metal registers - cutting cold SSD traffic by **~37%** without touching hot-path quality.

- **Zero-Constant Live Auto-Tuning (`OnlineTuner` + `SpecGov`)**
  Different chips, different SSDs, different prompts - one adaptive engine. Undertow runs live paired `2*SE` statistical probes to discover optimal prefetch depth and speculative drafting (`0..3` tokens) on the fly, automatically throttling or disabling speculation whenever flash misses outweigh draft gains.

- **Polite OS Memory Citizenship (`RAM Governor`)**
  The expert pool lives in anonymous `mmap` memory wrapped zero-copy into Metal. Undertow watches real system evictions and compression pressure, growing smoothly when your Mac is free and releasing physical pages straight back to macOS (`MADV_FREE_REUSABLE`) the moment another app spikes.

- **Instant Warm-Start + Opt-In Turbo Mode**
  A tiny persisted heat profile pre-warms your hottest experts the instant a model opens (`6-10%` faster first token). Need even more speed? Flip on decode-only **Turbo Tail-Skip** to skip rare low-weight miss tails on the fly for another `+15-23%` boost.

---

## Proven on Real Silicon

Everything in Undertow is engineered to scale across Apple Silicon - from base **16 GiB MacBooks** to **Mac Studio** and **iPhone Pro** (`A`-series Metal 3).

As a real-world stress test, we ran a **32 GiB frontier MoE (`Qwen4-35B-A3B`)** on a standard **16 GiB MacBook Pro (M5)** capped strictly under **2.9 GiB RAM**, zero swapouts, nominal thermals:

| Mode | Physical RAM | Decode Speed | Notes |
|---|---:|---:|---|
| Naive NVMe Offload | `2.84 GiB` | `12.6 tok/s` | Baseline streaming |
| **Undertow Exact** (Auto-Compressed + Had-128 Cold) | `2.86 GiB` | **`18.6 - 23.8 tok/s`** | Exact routing, 13.2 GiB experts on disk |
| **Undertow Ultra-Low RAM** (Compact Pool + Turbo) | **`2.44 GiB`** | **`19.4 tok/s`** | Fits comfortably alongside your full desktop |
| **Undertow Turbo** (Hot/Cold + Auto-Tune + Tail-Skip) | **`2.85 GiB`** | **`22.8 - 29.4 tok/s`** | **+82%** over baseline, `0` swapouts |

> The same Metal 3 + NVMe streaming architecture also powered **Qwen4-35B-A3B** directly on an **iPhone 17 Pro (`A19 Pro`)** at **`11.4 tok/s`** inside **`2.69 GiB` RAM**.

Full ablations, perplexity/KL curves, and every rejected idea live in [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md) and [docs/decisions.md](docs/decisions.md).

---

## Native macOS App

Undertow isn't just a terminal binary - it ships with a first-class native **SwiftUI + AppKit** macOS app (`Undertow.app`) linked directly to the Metal engine with zero Electron, zero Python runtime, and **zero Xcode**:

- **Apple-Native Feel:** Fluid streaming chat, light & dark modes, native gestures, and local persistence (`~/Library/Application Support/Undertow`).
- **Progressive-Disclosure Live Inspector:** Keep the chat dead-clean by default, or pop open live telemetry (`tok/s`, `io / gpu / mtp ms`, hit rate, dynamic pool slots, RAM footprint, thermal state) with plain-English `?` tooltips on every knob.
- **One-Click RAM Ceilings & Multi-Model Switching:** Drop any `.q4mob` / `.utow` bundle into `~/undertow-data/` (or pick any folder), set your RAM ceiling (`2.5G / 3.0G / 4.0G / Max`), and swap models cleanly on the fly.

---

## Quick Start

### Prerequisites
- Any Apple Silicon Mac running **macOS 14.0+**
- **Apple Command Line Tools** (`xcode-select --install`) - full Xcode is not required
- Python 3.10+ with `numpy` (only for offline model packing/compression)

### 1. Build & Install in Seconds

```bash
git clone https://github.com/nik1t7n/undertow.git
cd undertow

# Build CLI + silicon benchmark tools
make

# Build & install native Undertow.app directly to /Applications
python3 app/build_app.py --install
open /Applications/Undertow.app
```

### 2. Pack & Optimize Any Supported MoE Bundle

Use the reusable offline toolchain to turn a quantized MoE checkpoint into a compact, warm-starting Undertow bundle (shown here with our reference 35B checkpoint):

```bash
# 1. Pack safetensors into a streaming .q4mob bundle
python3 tools/pack_q4mob.py /path/to/checkpoint ~/undertow-data/model.q4mob

# 2. Auto-compress the resident backbone using a calibrated KL-bounded policy
python3 tools/repack_resident.py \
  ~/undertow-data/model.q4mob \
  docs/qwen4_resident_policy_lite.json \
  ~/undertow-data/model-lite.q4mob

# 3. Split hot Q4 / cold Hadamard-128 Q2-Q3 experts + build warm-start profile
python3 tools/repack_experts.py \
  ~/undertow-data/model-lite.q4mob \
  ~/undertow-data/model-turbo.q4mob \
  --hot-ratio 0.35
```

Bringing a new model family? Run [tools/calibrate_resident.py](tools/calibrate_resident.py) once to generate a tailored mixed-precision policy automatically.

### 3. Run from the CLI

```bash
# Self-tuning decode (OnlineTuner picks prefetch depth & speculative drafts live)
./out/undertow_cli ~/undertow-data/model-turbo.q4mob \
  --prompt "Explain how TCP BBR differs from CUBIC." \
  --max-new 256 --cache 768 --mtp

# Add opt-in decode-only Turbo Tail-Skip + live RAM Governor
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/model-turbo.q4mob \
  --prompt-file stage0/prompts/chat_en.txt \
  --max-new 256 --cache 768 --mtp --turbo 6
```

<details>
<summary><strong>CLI Flags & Environment Knobs</strong></summary>

| Option | Effect |
|---|---|
| `--cache N` | Expert pool ceiling in slots (auto-scaled dynamically when governor is enabled) |
| `--mtp` | Enable built-in Multi-Token Prediction speculative decoding |
| `--max-drafts D` | Lock draft count (`0..3`); omit for automatic `OnlineTuner` + `SpecGov` |
| `--prefetch K` | Lock layer `L+1` prefetch depth (`0..12`); omit for live `OnlineTuner` |
| `--turbo R` | Opt-in decode-only miss tail-skip for ranks `>= R` (`6` recommended, `renorm=0`) |
| `UNDERTOW_RAM_GOVERNOR=1` | Enable live eviction-probe RAM scaling (`MADV_FREE_REUSABLE`) |
| `UNDERTOW_WARM_START=0` | Disable persisted `expert_profile.bin` preloading on open |
| `UNDERTOW_SPLIT_MOE=1` | Opt-in split hit/miss dispatch experiment (off by default; see D11) |
| `UNDERTOW_SYNC=1` | Legacy synchronous single-layer path for A/B debugging |

</details>

---

## Project Map

```text
undertow/
├── engine/      # Bare-metal Metal 3 + MTLIO engine, shaders, RAM governor, 2*SE autotuner
├── app/         # Native SwiftUI + AppKit desktop app, ObjC++ bridge, icon, zero-Xcode builder
├── tools/       # Model packers, KL sensitivity calibrator, Hadamard expert tiering, CLI
├── stage0/      # Apple Silicon IO/bandwidth probes, cache simulator, benchmark prompts
├── stage1/      # Parity & multi-mode acceptance harnesses
├── docs/        # Full engineering decision log (D1-D11) & optimization playbook
└── assets/      # Brand logo & icon assets
```

---

## Engineering Log & Credits

Every architectural call in Undertow - including experiments that regressed and got cut - is documented transparently in [docs/decisions.md](docs/decisions.md) and [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md).

Inspired by and indebted to [lxe/inference-optimization](https://github.com/lxe/inference-optimization) for pioneering practical low-RAM MoE quantization & routing ideas, and the Apple MLX community for open quantized checkpoints and tooling.

## License

[MIT](LICENSE) - build wild things on Apple Silicon.
