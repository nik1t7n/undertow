<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="112" height="112" />
  <h1>Undertow</h1>
  <p><strong>Stream massive MoE models and parallel agent swarms off Apple Silicon flash in a fraction of their RAM.</strong></p>

  <p>
    <a href="#why"><img src="https://img.shields.io/badge/Apple%20Silicon-M--Series%20%2B%20A--Series-0f172a?style=flat-square&logo=apple&logoColor=white" height="20" alt="Apple Silicon" /></a>
    <a href="#how-it-works"><img src="https://img.shields.io/badge/Metal%203-MTLIO%20Streaming-1d4ed8?style=flat-square&logo=apple&logoColor=white" height="20" alt="Metal 3 + MTLIO" /></a>
    <a href="#swarm-server"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Responses%20%2B%20Anthropic-0d9488?style=flat-square&logoColor=white" height="20" alt="OpenAI + Responses + Anthropic" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Zero%20Xcode-Zero%20Python-0284c7?style=flat-square" height="20" alt="Zero Xcode, Zero Python" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" height="20" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#why">Why</a> &middot;
    <a href="#how-it-works">Architecture</a> &middot;
    <a href="#swarm-server">Swarm Server</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/decisions.md">Experiments &amp; Docs</a>
  </p>
</div>

---

**Undertow** is a bare-metal C++20 and Metal 3 streaming inference engine, multi-slot HTTP server, and native SwiftUI app for Apple Silicon. It runs massive Mixture-of-Experts models far larger than available RAM by streaming experts straight off NVMe flash into GPU compute - self-tuning to your chip and SSD, with zero swap thrashing, zero Python in the loop, and zero Xcode.

## Why

Modern frontier models are sparse: enormous total weights on disk, tiny active compute per token. Yet almost every local runtime still treats unified memory like an all-or-nothing bucket - forcing you to buy maxed-out workstations, crush weights into mush, or watch macOS grind to a halt in swap.

**Undertow flips the math.** It fuses Apple Silicon's unified memory, custom Metal 3 kernels, and multi-gigabyte-per-second NVMe flash into one continuous execution pipeline. RAM keeps only a lean resident backbone and the hottest experts; everything else glides off flash straight into GPU registers on demand.

No hardcoded model dimensions. No machine-specific magic numbers. One generalized engine that scales seamlessly from a thin laptop or phone under a tight RAM ceiling to a multi-agent workstation serving parallel coding swarms.

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-dark.svg" alt="Undertow streaming inference architecture" width="100%" />
  </picture>
</p>

- **Direct Flash-to-GPU Streaming:** `MTLIOCommandQueue` streams LBA-sorted expert misses straight into Metal buffers overlapped with active GPU compute - bypassing OS page-cache bloat.
- **Universal MoE Architecture:** Manifest-driven core supporting both standard GQA-MoE and hybrid Gated-DeltaNet + Attention families, arbitrary dimensions, gated shared experts, partial RoPE, and data-driven chat templates.
- **Hot/Cold Tiering + Hadamard GPTQ Tail:** Hot experts stay high-precision; the cold tail uses Walsh-Hadamard rotated low-bit quantization calibrated with damped GPTQ/MSE and decoded on the fly in Metal registers inside a traffic-sized dual arena.
- **GPU-Side Routing & Single-Command-Buffer Fast Path:** Expert routing resolves directly on the GPU with zero per-layer CPU roundtrips when experts fit in RAM.
- **Wide Batched Prefill & Load-Time LoRA:** Tiled simdgroup-MMA GEMM and expert-grouped MoE saturate NVMe and GPU bandwidth during prompt ingestion, while MLX/PEFT LoRA adapters merge into resident weights at load time with zero runtime overhead.
- **Built-In Speculative Decoding:** Generalized multi-token verification supporting native MTP heads, zero-RAM prompt/history N-gram drafting, and block-diffusion drafters.
- **Polite OS Memory Citizenship:** Live eviction-probe RAM scaling and elastic anonymous-VM slots yield physical pages back to macOS via `MADV_FREE_REUSABLE` the instant other apps need memory.
- **Native macOS App:** Pure SwiftUI + AppKit + Metal (`Undertow.app`) with multi-model discovery, RAM ceiling presets, local memory, and progressive-disclosure live telemetry.

## Swarm Server

`undertow_serve` turns any Apple Silicon Mac into a drop-in local inference backend for parallel agent swarms (Claude Code, Codex, OpenAI/Anthropic SDKs, Cursor, custom harnesses) out of one native binary:

- **1-to-1 Industrial APIs:** OpenAI `/v1/chat/completions`, OpenAI `/v1/responses` (with stateful `previous_response_id`), Anthropic `/v1/messages` + `/v1/messages/count_tokens`, and `/v1/parallel` (one prefill forked into `K` concurrent lanes).
- **Agent-Native Primitives:** Streaming tool calls, separated reasoning/thinking blocks, byte-level JSON Schema constrained decoding, prompt-cache accounting, API key auth, queue backpressure, and instant slot cancellation on client disconnect.
- **Exact Multi-Slot Continuous Batching:** Custom batched Metal kernels stay bit-for-bit identical between solo runs and concurrent load. Active agents share one set of weights and one expert pool, chunked prefill slips new prompts between active decode steps, and exact prefix anchors let swarms fork shared context in milliseconds.

## Quick Start

Requires any Apple Silicon Mac (**macOS 14+**) and Apple Command Line Tools (`xcode-select --install`) - no Xcode needed.

```bash
git clone https://github.com/nik1t7n/undertow.git
cd undertow

# Build CLI, HTTP Swarm Server, evaluator, and tools
make

# Build & install native SwiftUI Undertow.app to /Applications
python3 app/build_app.py --install
open /Applications/Undertow.app
```

### Pack Any MoE Model & Run

Drop packed bundles into `~/undertow-data/` for automatic discovery in `Undertow.app`:

```bash
# 1. Pack any MLX/HF MoE checkpoint into streaming .q4mob format
python3 tools/pack_universal_moe.py /path/to/checkpoint ~/undertow-data/model.q4mob

# 2. Optional: build a GPTQ/MSE tiered hot/cold bundle for maximum SSD throughput
python3 tools/repack_experts.py ~/undertow-data/model.q4mob ~/undertow-data/model-tiered.q4mob \
  --hot-frac 0.05 --gptq-calib /path/to/calib_dumps

# 3. Single-stream CLI with live RAM governor
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/model-tiered.q4mob \
  --prompt "Explain how TCP BBR differs from CUBIC." --max-new 256 --cache 768 --mtp

# 4. Multi-slot HTTP server (OpenAI Chat + Responses + Anthropic Messages + /v1/parallel)
./out/undertow_serve ~/undertow-data/model-tiered.q4mob \
  --port 8080 --cache 1024 --max-slots 10 --api-key "$UNDERTOW_KEY"
```

<details>
<summary><strong>Key Flags &amp; Environment Variables</strong></summary>

| Option | Effect |
|---|---|
| `--cache N` | Expert pool ceiling in slots (dynamically scaled when governor is active) |
| `--mtp` / `--spec` / `--dflash PATH` | Speculative decoding: MTP head, zero-RAM N-gram, or block-diffusion drafter |
| `--max-slots N` / `--spec-max-b B` | Concurrent batch slots and speculation batch crossover |
| `--kv-quant q8\|bf16` | Per-(pos,head) INT8 KV cache (default `q8`) |
| `--lora PATH` | Merge MLX or PEFT LoRA adapters into resident weights at load time |
| `--api-key KEY` / `--max-queue N` | Optional Bearer/`x-api-key` auth and server queue backpressure |
| `UNDERTOW_RAM_GOVERNOR=1` | Eviction-probe live RAM scaling with `MADV_FREE_REUSABLE` reclaim |
| `UNDERTOW_PREFIX_STORE_MIB=N` | Exact prefix anchor budget in MiB for instant multi-turn/swarm TTFT |

</details>

## Experiments & Documentation

Every benchmark run, ablation, perplexity curve, parity check, and rejected dead end lives in `docs/`:

- [docs/decisions.md](docs/decisions.md) - Full engineering decision log from Stage 0 through multi-slot serving
- [docs/d32_v1_80b.md](docs/d32_v1_80b.md) - Universal MLX MoE packing and 80B-class NVMe streaming experiments
- [docs/d33_v2_cold_ssd.md](docs/d33_v2_cold_ssd.md) - Cold-SSD GPTQ/MSE quantizer, traffic-sized dual arena, and quality/speed ablations
- [docs/d34_v3_serve_api.md](docs/d34_v3_serve_api.md) - Industrial OpenAI Chat, Responses, and Anthropic Messages server architecture & SDK suite
- [docs/low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md) & [docs/dit-streaming-playbook.md](docs/dit-streaming-playbook.md) - Deep-dive compression, iPhone, and DiT streaming playbooks

## Layout & Credits

- `engine/` - Universal Metal 3 + `MTLIO` engine, batched shaders, Hadamard/GPTQ kernels, RAM governor, `2*SE` autotuner
- `app/` - Native SwiftUI + AppKit desktop app (`Undertow.app`), ObjC++ bridge, zero-Xcode builder
- `tools/` - Universal MoE packer, GPTQ/MSE cold quantizer, native HTTP server (`undertow_serve.mm` + `tools/serve/`), evaluator, CLI, and parity test suites

Inspired by [lxe/inference-optimization](https://github.com/lxe/inference-optimization) and built alongside the Apple MLX ecosystem. Released under the [MIT License](LICENSE).
