<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="112" height="112" />
  <h1>Undertow</h1>
  <p><strong>Run 35B+ Mixture-of-Experts LLMs off NVMe on Apple Silicon inside 2.8 GiB of RAM.</strong></p>

  <p>
    <a href="#benchmarks"><img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-0f172a?style=flat-square&logo=apple&logoColor=white" alt="macOS 14+ Apple Silicon" /></a>
    <a href="#architecture"><img src="https://img.shields.io/badge/Compute-Metal%203%20%2B%20MTLIO-1d4ed8?style=flat-square" alt="Metal 3 + MTLIO" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Build-Zero%20Xcode-0284c7?style=flat-square" alt="Zero Xcode" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#benchmarks">Benchmarks</a> &middot;
    <a href="#architecture">Architecture</a> &middot;
    <a href="#what-makes-it-fast">Key Innovations</a> &middot;
    <a href="#native-macos-app">Native App</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/low-ram-and-turbo-playbook.md">Engineering Playbook</a>
  </p>
</div>

---

**Undertow** is a bare-metal C++/Objective-C++/Metal 3 inference engine and native SwiftUI desktop app built to run frontier-scale Mixture-of-Experts models (starting with **Qwen4-35B-A3B**, 32 GiB on disk) on everyday **16 GiB Apple Silicon Macs** with zero swapping, zero Xcode dependency, and interactive speed.

Instead of forcing 20+ GiB of sparse experts into unified memory or letting macOS thrash the swap file, Undertow pins a sensitivity-compressed `1.42 GiB` backbone in RAM, streams cold experts straight from NVMe into Metal buffers via `MTLIOCommandQueue` with `F_GLOBAL_NOCACHE`, compresses the cold expert tail with Hadamard-128 Q2/Q3 quantization, and self-tunes prefetch depth and speculative Multi-Token Prediction (MTP) live on every prompt.

---

## Benchmarks

Measured on a **16 GiB MacBook Pro (Apple M5)** running **Qwen4-35B-A3B** (40 layers, 256 experts/layer, top-8 active, built-in MTP head), **0 swapouts**, **nominal thermals**, under a strict **<= 2.86 GiB** physical RAM footprint:

| Configuration | RAM Footprint | Experts on SSD | EN (`tok/s`) | RU (`tok/s`) | Code (`tok/s`) | vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| Full Q8/Q6 Resident + Q4 Experts (`256` slots) | `2.84 GiB` | `17.30 GiB` | `12.55` | - | - | `1.00x` |
| **Lite** Auto-Q4/Q6 Resident (`768` slots) | `2.85 GiB` | `17.30 GiB` | `15.88` | - | - | `+26.5%` |
| **Turbo Exact** Hot Q4 + Cold Had-128 Q2/Q3 (`768` slots) | `2.86 GiB` | `13.24 GiB` | `18.59` | `23.81` | `20.10` | `+48.1%` |
| **Turbo + Tail-Skip** (`--turbo 6`, `512` slots, ultra-low RAM) | **`2.44 GiB`** | `13.24 GiB` | **`19.43`** | - | - | **`+54.8%`** |
| **Turbo + Tail-Skip** (`--turbo 6`, `768` slots) | **`2.85 GiB`** | `13.24 GiB` | **`22.82`** | **`29.35`** | **`19.79`** | **`+81.8%`** |

Full ablations, perplexity/KL measurements, and rejected experiments are documented in [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md) and [docs/decisions.md](docs/decisions.md).

---

## Architecture

```mermaid
flowchart LR
    NVMe["NVMe SSD\nHot Q4 + Cold Had-128 Q2/Q3\n(F_GLOBAL_NOCACHE)"] --> MTLIO["MTLIOCommandQueue\nDirect DMA + L+1 Prefetch"]
    MTLIO --> Pool["Anonymous mmap Expert Pool\nScan-Resistant LFU / LRU\n(MADV_FREE_REUSABLE)"]
    Gov["Eviction-Probe RAM Governor\nLive VM Pressure + Swap Delta"] -. "grow / shrink\nbetween tokens" .-> Pool
    Res["Pinned Backbone (1.42 GiB)\nAuto-Q4/Q6 + Coalesced uint2"] --> Metal["Metal 3 Pipelined Forward\nShared + Routed MoE + Had-128"]
    Pool --> Metal
    Metal --> Tuner["2*SE OnlineTuner + SpecGov\nAuto Prefetch Depth & MTP (0..3)"]
    Tuner --> UI["Native SwiftUI App & CLI\nStreaming Chat + Live Inspector"]
```

---

## What Makes It Fast

### 1. Metal 3 Direct-to-GPU Pipelined Streaming
Expert weights never touch the macOS file cache (`F_GLOBAL_NOCACHE`). Layer `L+1` command buffers and `MTLIOCommandQueue` prefetches are encoded and dispatched while the GPU executes layer `L`'s shared expert and routed MoE kernels, synchronized through `MTLSharedEvent` with zero redundant CPU-GPU stalls.

### 2. Sensitivity-Aware Resident Compression (`2.24 -> 1.42 GiB`)
A model-agnostic greedy KL-bounded calibrator ([tools/calibrate_resident.py](tools/calibrate_resident.py)) measures exact logit sensitivity per tensor role and allocates mixed `Q4 / Q6 / Q8` bitwidths automatically, protecting sensitive projections (such as residual hyper-connection up-projections and K/V) while compressing bulk weights. Re-packing with [tools/repack_resident.py](tools/repack_resident.py) saves **848 MiB** of permanent RAM with `-0.06` delta perplexity and triples the expert cache budget under a 3 GiB ceiling. Custom coalesced `uint2` Metal Q4 kernels run **2.17x faster** than naive Q4 reads on M5.

### 3. Hotness-Split + Hadamard-128 Cold Experts (`-37.3%` SSD Bytes/Miss)
Routing heat is sharply Zipfian: across disjoint unseen EN, RU, and Code text, the top **35%** hottest experts per layer absorb **76.4%** of all expert activations. [tools/repack_experts.py](tools/repack_experts.py) keeps those hot experts at full Q4 and rotates the remaining 65% cold experts with an orthogonal **Walsh-Hadamard-128** transform (`H_128 / sqrt(128)`) before packing them to **Q2 (`gate/up`) + Q3 (`down`)**. Metal kernels perform the inverse Hadamard rotation in threadgroup registers on the fly (`hadamard128_rotate_h_t1/tn`), cutting cold expert reads from `1.69 MiB` to `1.06 MiB` and shrinking `experts.bin` from `17.30 GiB` to `13.24 GiB`.

### 4. Statistical `2*SE` OnlineTuner + Speculation Governor
No hardcoded machine constants. [engine/online_tuner.h](engine/online_tuner.h) probes neighboring prefetch depths and MTP draft counts (`0..3`) in paired live blocks and only switches when throughput beats the baseline by more than `2 * standard error`. When SSD misses outweigh draft acceptance on hard prompts, SpecGov drops drafts to `0` automatically while keeping MTP KV state cleanly synchronized.

### 5. Eviction-Probe Memory Governor
[engine/memory_governor.h](engine/memory_governor.h) wraps the expert cache in an anonymous `mmap` Metal buffer and monitors real system pageouts and compression delta. When another application suddenly allocates gigabytes of RAM, Undertow shrinks its pool and hands physical pages straight back to macOS via `MADV_FREE_REUSABLE`, then smoothly probes back up once the machine is calm.

### 6. Warm-Start Profiles & Opt-In Turbo Tail-Skip
- **Warm-Start (`expert_profile.bin`, 41 KiB):** Pre-loads the hottest layer-0..39 experts on model open, cutting prefill TTFT by **6-10%** before the first token is generated.
- **Decode-Only Turbo Tail-Skip (`--turbo 6`):** Skips SSD reads for missed low-weight tail experts (ranks 6-7 of top-8, ~6-8% of router weight) during decode only without renormalizing (`renorm=0`, 2x lower KL than renormalized skipping), unlocking **+15-23%** extra decode speed on demand.

---

## Native macOS App

Undertow ships with a native **SwiftUI + AppKit** macOS app (`Undertow.app`) linked directly against the C++/Metal engine via a thin Objective-C++ bridge ([app/bridge/undertow_bridge.mm](app/bridge/undertow_bridge.mm)):

- **Zero Xcode required:** Compiles cleanly with Apple Command Line Tools (`swiftc` + `clang++`) in a few seconds.
- **Progressive-disclosure Inspector:** Toggle live `tok/s`, `tok/step`, `io / gpu / mtp ms`, expert cache hit rate, dynamic pool size, RAM footprint, and thermal state, with plain-English `?` tooltips on every engine knob.
- **RAM Ceiling Presets:** One-click `2.5G`, `3.0G`, `4.0G`, or `Max` presets plus live toggles for `Auto-Tune`, `MTP`, `Turbo Tail-Skip`, and `RAM Governor`.
- **Multi-Model & Local Memory:** Auto-discovers `.q4mob` / `.utow` bundles in `~/undertow-data/` (or any custom folder), persists chat threads and user memory facts locally in `~/Library/Application Support/Undertow`.

---

## Quick Start

### Requirements
- Apple Silicon Mac (M1-M5) running **macOS 14.0+**
- **Apple Command Line Tools** (`xcode-select --install`) - full Xcode is not needed
- Python 3.10+ with `numpy` (for packing/compressing model bundles)

### 1. Build the CLI & Native macOS App

```bash
git clone https://github.com/nik1t7n/undertow.git
cd undertow

# Build CLI + benchmark binaries (out/undertow_cli, out/replay, out/probe_io, out/cache_sim)
make

# Build Undertow.app (add --install to copy straight into /Applications/Undertow.app)
python3 app/build_app.py --install
open /Applications/Undertow.app
```

### 2. Pack & Optimize a Model Bundle

Place bundles in `~/undertow-data/` so `Undertow.app` discovers them automatically:

```bash
# A. Pack a HuggingFace MLX-quantized Qwen4-35B-A3B checkpoint into .q4mob format
python3 tools/pack_q4mob.py /path/to/Qwen4-35B-A3B-oQ4e-mtp ~/undertow-data/qwen4-35b-a3b.q4mob

# B. Compress the resident backbone (2.24 GiB -> 1.42 GiB) using the calibrated policy (APFS-clones experts)
python3 tools/repack_resident.py \
  ~/undertow-data/qwen4-35b-a3b.q4mob \
  docs/qwen4_resident_policy_lite.json \
  ~/undertow-data/qwen4-35b-a3b-lite.q4mob

# C. Build the Turbo bundle (Hotness-Split 35% Q4 + 65% Hadamard-128 Q2/Q3 cold experts + warm-start profile)
python3 tools/repack_experts.py \
  ~/undertow-data/qwen4-35b-a3b-lite.q4mob \
  ~/undertow-data/qwen4-35b-a3b-turbo.q4mob \
  --hot-ratio 0.35
```

To calibrate a resident compression policy for a different model architecture with MLX, run [tools/calibrate_resident.py](tools/calibrate_resident.py).

### 3. Run from the CLI

```bash
# Exact Turbo decode inside ~2.85 GiB RAM (auto prefetch + auto MTP via OnlineTuner)
./out/undertow_cli ~/undertow-data/qwen4-35b-a3b-turbo.q4mob \
  --prompt "Explain how TCP BBR differs from CUBIC." \
  --max-new 256 --cache 768 --mtp

# Max speed with decode-only Turbo Tail-Skip (--turbo 6)
./out/undertow_cli ~/undertow-data/qwen4-35b-a3b-turbo.q4mob \
  --prompt-file stage0/prompts/chat_en.txt \
  --max-new 256 --cache 768 --mtp --turbo 6

# Enable live dynamic RAM governor (scales cache between 128 and --cache slots)
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/qwen4-35b-a3b-turbo.q4mob \
  --prompt-file stage0/prompts/chat_code.txt \
  --max-new 256 --cache 1024 --mtp
```

#### Useful CLI Flags & Environment Variables

| Option | Description |
|---|---|
| `--cache N` | Expert cache pool capacity in slots (e.g. `512` ~= `2.44 GiB`, `768` ~= `2.85 GiB` on Lite/Turbo) |
| `--mtp` | Enable built-in Multi-Token Prediction speculative decoding |
| `--max-drafts D` | Fix MTP drafts (`0..3`); omit or `0` to let `OnlineTuner` choose dynamically |
| `--prefetch K` | Fix layer `L+1` prefetch depth (`0..12`); omit to let `OnlineTuner` tune live |
| `--turbo R` | Decode-only miss tail-skip for experts at rank `>= R` (`R=6` recommended, `renorm=0`) |
| `UNDERTOW_RAM_GOVERNOR=1` | Enable eviction-probe dynamic RAM scaling (`MADV_FREE_REUSABLE`) |
| `UNDERTOW_WARM_START=0` | Disable `expert_profile.bin` warm-start preloading |
| `UNDERTOW_SPLIT_MOE=1` | Opt-in split hit/miss GPU+SSD overlap dispatch (off by default; see D11) |
| `UNDERTOW_SYNC=1` | Legacy synchronous single-layer execution path for A/B debugging |

---

## Repository Layout

```text
undertow/
├── engine/
│   ├── q4mob_engine.mm        # Pipelined Metal 3 + MTLIOCommandQueue MoE engine
│   ├── q4mob_kernels.metal    # Coalesced Q4/Q6/Q8, Hadamard-128 Q2/Q3, GDN & MoE shaders
│   ├── memory_governor.h      # Eviction-probe dynamic mmap pool governor
│   ├── online_tuner.h         # 2*SE statistical autotuner for prefetch depth & MTP drafts
│   └── q4mob_tokenizer.mm     # Fast native BPE / tiktoken tokenizer
├── app/
│   ├── Sources/               # Native SwiftUI + AppKit desktop app (zero Xcode)
│   ├── bridge/                # Objective-C++ C-ABI bridge to the Metal engine
│   ├── Resources/AppIcon.icns # macOS app icon
│   └── build_app.py           # Standalone swiftc + clang++ bundler & installer
├── tools/
│   ├── undertow_cli.mm        # Command-line runner & benchmark harness
│   ├── pack_q4mob.py          # Full safetensors -> .q4mob packer
│   ├── pack_incremental.py    # Streaming low-disk-footprint shard packer
│   ├── calibrate_resident.py  # Model-agnostic KL-bounded resident bitwidth calibrator
│   ├── repack_resident.py     # Pure-NumPy resident compressor (APFS clone for experts)
│   ├── repack_experts.py      # Hotness-split + Hadamard-128 Q2/Q3 cold expert packer
│   └── verify_q4mob.py        # Bundle integrity verifier
├── stage0/ & stage1/          # Silicon probes, cache simulator, prompts & baseline reports
├── docs/
│   ├── low-ram-and-turbo-playbook.md  # End-to-end compression & optimization playbook
│   ├── decisions.md                   # Engineering decision log (D1-D11) with full numbers
│   └── qwen4_resident_policy_lite.json
├── assets/                    # Vector logo & 512px icon
└── Makefile
```

---

## Engineering Notes & Acknowledgments

Every major architectural choice in Undertow - including approaches that failed benchmarks and were rejected - is logged with measured numbers in [docs/decisions.md](docs/decisions.md) and [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md).

Special thanks to [lxe/inference-optimization](https://github.com/lxe/inference-optimization) for open-sourcing practical low-memory MoE optimization research (hotness-split Hadamard quantization, decode tail-skipping, warm-start profiling, and speculation governing), and to the Apple MLX community for quantized checkpoints and reference tooling.

## License

Released under the [MIT License](LICENSE).
