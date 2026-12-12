<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="112" height="112" />
  <h1>Undertow</h1>
  <p><strong>Bare-metal Metal 3 + NVMe streaming inference engine for massive MoE models on Apple Silicon.</strong></p>

  <p>
    <a href="#why"><img src="https://img.shields.io/badge/Apple%20Silicon-M--Series%20%2B%20A--Series-0f172a?style=flat-square&logo=apple&logoColor=white" height="20" alt="Apple Silicon" /></a>
    <a href="#core-architecture"><img src="https://img.shields.io/badge/Metal%203-MTLIO%20Streaming-1d4ed8?style=flat-square&logo=apple&logoColor=white" height="20" alt="Metal 3 + MTLIO" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Pure%20C%2B%2B20-Zero%20Python%20%7C%20Zero%20Xcode-0284c7?style=flat-square" height="20" alt="Pure C++20, Zero Python, Zero Xcode" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" height="20" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#why">Why</a> &middot;
    <a href="#core-architecture">Core Engine</a> &middot;
    <a href="#optional-add-ons">Add-Ons</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/decisions.md">Experiments &amp; Docs</a>
  </p>
</div>

---

**Undertow** is a bare-metal C++20 and Metal 3 inference engine for Apple Silicon. It runs massive Mixture-of-Experts models far larger than available RAM by streaming experts straight off NVMe flash into GPU compute - self-tuning to your chip and SSD, with zero swap thrashing, zero Python in the runtime, and zero Xcode.

Embed the C++ engine (`engine/q4mob_engine.h`) directly into your own stack, or drop in the included optional add-ons (CLI, multi-slot OpenAI/Anthropic/Responses server, native SwiftUI app).

## Why

Modern frontier models are sparse: enormous total weights on disk, tiny active compute per token. Yet almost every local runtime still treats unified memory like an all-or-nothing bucket - forcing you to buy maxed-out workstations, crush weights into mush, or watch macOS freeze in swap.

**Undertow is built around the hardware as it actually works.** It fuses Apple Silicon's unified memory, custom Metal 3 shaders, and multi-gigabyte-per-second NVMe flash into one continuous execution pipeline. RAM keeps only a lean resident backbone and the hottest experts; everything else glides off flash straight into GPU registers on demand.

No hardcoded model dimensions. No machine-specific magic constants. One generalized engine that scales from a thin laptop or phone under a tight RAM ceiling to high-concurrency multi-slot batching on a desktop workstation.

## Core Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-dark.svg" alt="Undertow streaming inference architecture" width="100%" />
  </picture>
</p>

- **Direct Flash-to-GPU Streaming:** `MTLIOCommandQueue` streams LBA-sorted expert misses directly into Metal buffers overlapped with active GPU compute - bypassing OS page-cache bloat.
- **Universal MoE Core:** Manifest-driven engine supporting both standard GQA-MoE and hybrid Gated-DeltaNet + Attention architectures, arbitrary dimensions, gated shared experts, partial RoPE, and data-driven chat templates.
- **Hot/Cold Tiering + Hadamard GPTQ Tail:** Hot experts stay high-precision; the cold tail uses Walsh-Hadamard rotated low-bit quantization calibrated with damped GPTQ/MSE and decoded on the fly in Metal registers inside a traffic-sized dual arena.
- **GPU-Side Routing & Single-Command-Buffer Fast Path:** Expert routing resolves directly on the GPU with zero per-layer CPU roundtrips when experts fit in RAM.
- **Wide Batched Prefill & Load-Time LoRA:** Tiled simdgroup-MMA GEMM and expert-grouped MoE saturate NVMe and GPU bandwidth during prompt ingestion, while MLX/PEFT LoRA adapters merge into resident weights at load time with zero runtime overhead.
- **Exact Multi-Slot Continuous Batching & State Forking:** Custom batched Metal kernels stay bit-for-bit identical between solo runs and concurrent batches, with exact prefix anchors, millisecond state forking across hybrid GDN+Attention layers, and elastic anonymous-VM slot reclaim.
- **Built-In Speculative Decoding:** Generalized multi-token verification supporting native MTP heads, zero-RAM prompt/history N-gram drafting, and block-diffusion drafters.
- **Polite OS Memory Citizenship:** Live eviction-probe RAM scaling and `2*SE` autotuning yield physical pages back to macOS via `MADV_FREE_REUSABLE` the instant other apps need memory.

## Optional Add-Ons

The engine lives cleanly behind `engine/q4mob_engine.h`. Build your own server or UI on top of it, or use the thin reference add-ons shipped in this repo:

- **HTTP Server (`tools/undertow_serve.mm`):** Zero-Python C++20 multi-slot server speaking OpenAI `/v1/chat/completions`, OpenAI `/v1/responses` (with `previous_response_id` on Prefix Store), Anthropic `/v1/messages` + `count_tokens`, and `/v1/parallel`, complete with streaming tool calls, separated reasoning, byte-level JSON Schema constrained decoding, and prompt-cache accounting.
- **Native Desktop App (`app/`):** Pure SwiftUI + AppKit + Metal client (`Undertow.app`) with multi-model discovery, RAM ceiling presets, and progressive-disclosure live telemetry - compiled with zero Xcode.
- **CLI & Evaluator (`tools/undertow_cli.mm`, `tools/undertow_eval.mm`):** Direct single/batched decode, teacher-forced KL/perplexity evaluation, and live SSD/GPU telemetry.

## Quick Start

Requires any Apple Silicon Mac (**macOS 14+**) and Apple Command Line Tools (`xcode-select --install`) - no Xcode needed.

```bash
git clone https://github.com/nik1t7n/undertow.git
cd undertow

# Build engine binaries (CLI, optional HTTP server, evaluator)
make

# Pack any MLX/HF MoE checkpoint into streaming .q4mob format
python3 tools/pack_universal_moe.py /path/to/checkpoint ~/undertow-data/model.q4mob

# Optional: build a GPTQ/MSE tiered hot/cold bundle for maximum SSD throughput
python3 tools/repack_experts.py ~/undertow-data/model.q4mob ~/undertow-data/model-tiered.q4mob \
  --hot-frac 0.05 --gptq-calib /path/to/calib_dumps

# Run the engine directly via CLI with live RAM governor
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/model-tiered.q4mob \
  --prompt "Explain how TCP BBR differs from CUBIC." --max-new 256 --cache 768 --mtp
```

Optional add-ons:

```bash
# Run the optional multi-slot HTTP server (OpenAI Chat + Responses + Anthropic Messages)
./out/undertow_serve ~/undertow-data/model-tiered.q4mob \
  --port 8080 --cache 1024 --max-slots 10

# Or build & install the optional native SwiftUI app to /Applications
python3 app/build_app.py --install
open /Applications/Undertow.app
```

<details>
<summary><strong>Engine Flags &amp; Environment Variables</strong></summary>

| Option | Effect |
|---|---|
| `--cache N` | Expert pool ceiling in slots (dynamically scaled when governor is active) |
| `--mtp` / `--spec` / `--dflash PATH` | Speculative decoding: MTP head, zero-RAM N-gram, or block-diffusion drafter |
| `--max-slots N` / `--spec-max-b B` | Concurrent batch slots and speculation batch crossover |
| `--kv-quant q8\|bf16` | Per-(pos,head) INT8 KV cache (default `q8`) |
| `--lora PATH` | Merge MLX or PEFT LoRA adapters into resident weights at load time |
| `UNDERTOW_RAM_GOVERNOR=1` | Eviction-probe live RAM scaling with `MADV_FREE_REUSABLE` reclaim |
| `UNDERTOW_PREFIX_STORE_MIB=N` | Exact prefix anchor budget in MiB for instant multi-turn/swarm TTFT |

</details>

## Experiments & Documentation

Every benchmark, hardware measurement, ablation, perplexity curve, and rejected dead end lives in `docs/`:

- [docs/decisions.md](docs/decisions.md) - Full engineering decision log from Stage 0 through multi-slot serving
- [docs/d32_v1_80b.md](docs/d32_v1_80b.md) - Universal MLX MoE packing and 80B-class NVMe streaming experiments
- [docs/d33_v2_cold_ssd.md](docs/d33_v2_cold_ssd.md) - Cold-SSD GPTQ/MSE quantizer, traffic-sized dual arena, and quality/speed ablations
- [docs/d34_v3_serve_api.md](docs/d34_v3_serve_api.md) - Optional OpenAI Chat, Responses, and Anthropic Messages server architecture & SDK suite
- [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md) & [docs/dit-streaming-playbook.md](docs/dit-streaming-playbook.md) - Compression, iPhone, and DiT streaming playbooks

## Layout & Credits

- `engine/` - The core C++20 + Metal 3 + `MTLIO` streaming inference engine (`q4mob_engine.h`, shaders, RAM governor, `2*SE` autotuner)
- `tools/` - Universal MoE packer, GPTQ/MSE cold quantizer, optional HTTP server (`undertow_serve.mm` + `tools/serve/`), CLI, evaluator, and parity suites
- `app/` - Optional native SwiftUI + AppKit desktop client (`Undertow.app`), ObjC++ bridge, zero-Xcode builder

Inspired by [lxe/inference-optimization](https://github.com/lxe/inference-optimization) and built alongside the Apple MLX ecosystem. Released under the [MIT License](LICENSE).
