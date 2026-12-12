<div align="center">
  <img src="assets/icon-512.png" alt="Undertow logo" width="112" height="112" />
  <h1>Undertow</h1>
  <p><strong>Run 35B to 80B+ frontier MoE models and 10-agent swarms off Apple Silicon SSD in a fraction of their RAM.</strong></p>

  <p>
    <a href="#why"><img src="https://img.shields.io/badge/Apple%20Silicon-M--Series%20%2B%20A--Series-0f172a?style=flat-square&logo=apple&logoColor=white" height="20" alt="Apple Silicon" /></a>
    <a href="#how-it-works"><img src="https://img.shields.io/badge/Metal%203-MTLIO%20Streaming-1d4ed8?style=flat-square&logo=apple&logoColor=white" height="20" alt="Metal 3 + MTLIO" /></a>
    <a href="#production-swarm-server"><img src="https://img.shields.io/badge/API-OpenAI%20%2B%20Responses%20%2B%20Anthropic-0d9488?style=flat-square" height="20" alt="OpenAI + Responses + Anthropic" /></a>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Build-Zero%20Xcode%20%7C%20Zero%20Python-0284c7?style=flat-square" height="20" alt="Zero Xcode" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=flat-square" height="20" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#why">Why</a> &middot;
    <a href="#how-it-works">Architecture</a> &middot;
    <a href="#production-swarm-server">Swarm Server</a> &middot;
    <a href="#real-silicon">Real Silicon</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="docs/decisions.md">Engineering Log</a>
  </p>
</div>

---

**Undertow** is a bare-metal C++20 and Metal 3 streaming inference engine, multi-agent HTTP server, and native SwiftUI app for Apple Silicon. It streams 35B to 80B+ Mixture-of-Experts models straight off NVMe flash inside a few gigabytes of RAM - self-tuning to your chip and SSD, with zero swap thrashing, zero Python in the loop, and zero Xcode.

## Why

Frontier MoE models weigh **30 to 100+ GB** on disk, yet every token activates only a razor-thin slice of experts. Conventional runtimes still treat unified memory like a dumb static bucket: either drop \$6,000+ on a maxed-out workstation, crush the weights into mush, or watch macOS freeze in swap hell.

**Undertow breaks that wall from first principles.** It fuses Apple Silicon's unified memory, custom Metal 3 shaders, and multi-gigabyte-per-second NVMe flash into one continuous execution pipeline. RAM keeps only a compressed skeleton and the hottest experts; everything else streams off flash straight into GPU registers on demand.

- **Same engine, every scale:** stream a **35B MoE in ~3 GiB RAM** on a laptop or an **iPhone**, stream an **80B 512-expert giant in ~5 GiB RAM**, or let all weights live in RAM and serve **10+ parallel coding subagents** out of one native binary.
- **No magic constants:** no hardcoded model sizes, no machine-specific magic numbers. A universal packer ingests MLX/HF MoE checkpoints directly, while live `2*SE` autotuning and an eviction-probe RAM governor adapt to whatever silicon and workload sit underneath.

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img src="assets/architecture-dark.svg" alt="Undertow streaming inference architecture" width="100%" />
  </picture>
</p>

- **Direct Flash-to-GPU Streaming (`MTLIO`):** `MTLIOCommandQueue` streams LBA-sorted expert misses straight into Metal buffers overlapped with GPU compute - zero OS page-cache bloat and zero swap.
- **Universal MoE Core (Standard GQA-MoE + Hybrid GDN/Attention):** Manifest-driven engine supporting arbitrary layer counts, hidden dims, head dims (`64/128/256`), up to 512+ experts, gated shared experts, partial RoPE, and data-driven chat templates ([D26](docs/decisions.md), [D32](docs/d32_v1_80b.md)).
- **GPTQ/MSE Cold Tail + Hadamard-128 Tiering:** Hot experts stay Q4; the cold tail uses Walsh-Hadamard-128 rotated `Q2/Q3` calibrated with damped per-expert GPTQ/MSE (`tools/cold_quant.py`, `tools/cold_gptq.py`) decoded on the fly in Metal registers. Cuts SSD traffic by **26-38%** while improving perplexity over naive quantization ([D33](docs/d33_v2_cold_ssd.md)).
- **GPU-Side Routing & Single-Command-Buffer Fast Path:** Experts resolve directly on the GPU with zero CPU roundtrips per layer (`40 -> 61 tok/s` single-stream, up to `78+ tok/s` with MTP in RAM, [D27](docs/decisions.md)).
- **Wide Batched Prefill (`T <= 128`) & Load-Time LoRA:** `32x32` simdgroup-MMA GEMM + expert-grouped MoE lifts cold NVMe prefill **4.2x** (`21 -> 89 tok/s`), and MLX/PEFT LoRA adapters merge into resident weights at load time with zero runtime overhead ([D25](docs/decisions.md)).
- **Speculative Decoding Built In:** Native Multi-Token Prediction (`--mtp`), zero-RAM prompt/history N-gram drafting (`--spec`), and an optional generalized DFlash2 block-diffusion drafter (`--dflash`) on an exact `T <= 8` verifier ([D28](docs/decisions.md), [D29](docs/decisions.md)).
- **Polite OS Memory Citizenship:** Eviction-probe RAM governor + elastic anonymous-VM slots return unused physical pages to macOS immediately via `MADV_FREE_REUSABLE`.

## Production Swarm Server

`undertow_serve` turns one Mac into a drop-in local inference cluster for agent swarms (Claude Code, Codex, OpenAI/Anthropic SDKs, Cursor, custom harnesses) with **zero Python** and **1-to-1 wire compatibility** ([D30](docs/decisions.md), [D31](docs/decisions.md), [D34](docs/d34_v3_serve_api.md)):

- **Three Industrial APIs, One Binary:**
  - `POST /v1/chat/completions` - OpenAI Chat SSE, streaming `tool_calls`, separated `reasoning_content`, `response_format` (`json_object` and byte-level `json_schema` constrained decoding), `n` forked completions, `cached_tokens`.
  - `POST /v1/responses` - OpenAI Responses API with stateful `previous_response_id` backed directly by Undertow's exact Prefix Store.
  - `POST /v1/messages` + `/v1/messages/count_tokens` - Anthropic Messages SSE (`thinking_delta`, `text_delta`, `input_json_delta`), `tool_use`/`tool_result`, and `cache_control` accounting.
  - `POST /v1/parallel` - Prefill a shared context once, fork into `K` parallel lanes in **3.5-6.5 ms**, and decode all branches in lockstep.
- **Exact Multi-Slot Continuous Batching:** Custom 8-row Metal kernels stay bit-for-bit identical between solo runs and 10-client load. Every extra concurrent agent costs only **~34 MiB** of isolated state (instead of multiplying model RAM by 10x), while chunked prefill slips new requests between active decode steps so short tasks never stall.
- **Exact Prefix Anchors for Hybrid GDN+Attention:** Shared 3.5K-token system prompts and codebase context drop TTFT from **13.5 s to 0.7 s** with exact bit-for-bit logits.

## Real Silicon

Every number below is measured on real Apple Silicon with zero mocks, zero swapouts, and verified parity against reference runs:

| Workload | Model | Physical RAM | Throughput / Latency | Highlights |
|---|---|---:|---:|---|
| **80B Giant off Cold SSD** | `Qwen3-Next-80B-A3B` (48L, 512E) | **`~5.0 GiB`** | **`14 - 19 tok/s`** | `1.1 GiB` resident backbone, exact MLX parity ([D32](docs/d32_v1_80b.md)) |
| **35B GPTQ Cold SSD** | `Qwen4-35B-A3B` (7.4% hot + GPTQ tail) | **`3.29 GiB`** | **`17 - 23.5 tok/s`** | **-26..-38%** SSD MB/tok, **3x** lower ppl delta vs RTN ([D33](docs/d33_v2_cold_ssd.md)) |
| **10-Agent Swarm Server** | `Qwen4-35B-A3B` (10-16 live SSE slots) | `~16 GiB` | **`129 - 133 tok/s`** | `34 MiB/slot`, `0.7 s` cached TTFT, `6/6` exact vs solo ([D31](docs/decisions.md)) |
| **Single-Stream All-Hit** | `Qwen4-35B-A3B` (1-CB GPU route + MTP) | `~15 GiB` | **`59 - 78.7 tok/s`** | Zero per-layer CPU syncs ([D27](docs/decisions.md), [D28](docs/decisions.md)) |
| **Cold NVMe Wide Prefill** | `Qwen4-35B-A3B` (`PF_T=128`, 3.5K ctx) | `3.3 GiB` | **`89.2 tok/s`** | **4.2x** cold prefill speedup, exact needle recall ([D25](docs/decisions.md)) |

> The same Metal 3 + NVMe engine also runs **Qwen4-35B-A3B** natively on an **iPhone 17 Pro (`A19 Pro`)** at **`11.4 tok/s`** inside **`2.69 GiB` RAM**, and powers **Undertow-DiT** (`Ideogram-4.6-dev-fp8`, 16.7 GiB Flow-Matching DiT) at **`11.4 s` (`512px`, `2.67 GiB`)** and **`33.1 s` (`1024px`, `3.36 GiB`)**.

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

### Pack Any MoE Checkpoint & Launch

Drop bundles into `~/undertow-data/` for automatic discovery in `Undertow.app`:

```bash
# 1. Pack any MLX/HF MoE checkpoint (Qwen4, Qwen3-Next-80B, Qwen3-MoE, etc.)
python3 tools/pack_universal_moe.py /path/to/checkpoint ~/undertow-data/model.q4mob

# 2. Optional: calibrate GPTQ/MSE cold tail for maximum cold-SSD speed and quality (D33)
python3 tools/repack_experts.py ~/undertow-data/model.q4mob ~/undertow-data/model-gptq.q4mob \
  --hot-frac 0.05 --gptq-calib /path/to/calib_dumps

# 3. Single-stream CLI with live RAM governor
UNDERTOW_RAM_GOVERNOR=1 ./out/undertow_cli ~/undertow-data/model-gptq.q4mob \
  --prompt "Explain why TCP BBR beats CUBIC on lossy links." --max-new 256 --cache 768 --mtp

# 4. Production multi-slot HTTP server (OpenAI Chat + Responses + Anthropic Messages + /v1/parallel)
./out/undertow_serve ~/undertow-data/model-gptq.q4mob \
  --port 8080 --cache 1024 --max-slots 10 --api-key "$UNDERTOW_KEY"
```

Point any OpenAI or Anthropic client straight at `http://localhost:8080`:

```bash
# OpenAI Chat with structured JSON or tools
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $UNDERTOW_KEY" -H "Content-Type: application/json" \
  -d '{"model":"undertow","messages":[{"role":"user","content":"List 3 Apple Silicon GPU bottlenecks as JSON."}],"response_format":{"type":"json_object"}}'

# Anthropic Messages with prompt caching
curl -s http://localhost:8080/v1/messages \
  -H "x-api-key: $UNDERTOW_KEY" -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
  -d '{"model":"undertow","max_tokens":256,"messages":[{"role":"user","content":"Write a lock-free ring buffer in C++20."}]}'
```

<details>
<summary><strong>Key Flags & Environment Variables</strong></summary>

| Option | Effect |
|---|---|
| `--cache N` | Expert pool ceiling in slots (dynamically scaled when governor is active) |
| `--mtp` / `--spec` / `--dflash PATH` | Speculative decoding: MTP head, zero-RAM N-gram, or DFlash2 block drafter |
| `--max-slots N` / `--spec-max-b B` | Concurrent batch slots (`<=16`) and speculation batch crossover (default `1`) |
| `--kv-quant q8\|bf16` | Per-(pos,head) INT8 KV cache (default `q8`, 2x smaller KV) |
| `--lora PATH` | Merge MLX or PEFT LoRA adapters into resident weights at load time (0 runtime cost) |
| `--api-key KEY` / `--max-queue N` | Optional Bearer/`x-api-key` auth and server queue backpressure |
| `UNDERTOW_RAM_GOVERNOR=1` | Eviction-probe live RAM scaling with `MADV_FREE_REUSABLE` reclaim |
| `UNDERTOW_PREFIX_STORE_MIB=N` | Prefix anchor budget in MiB for instant multi-turn/swarm TTFT (default `1024`) |

</details>

## Layout & Engineering Docs

- `engine/` - Universal Metal 3 + `MTLIO` streaming engine, 8-row batched shaders, Hadamard-128 GPTQ/Q2/Q3/Q4 kernels, RAM governor, `2*SE` autotuner
- `app/` - Native SwiftUI + AppKit desktop app (`Undertow.app`), ObjC++ bridge, zero-Xcode builder
- `tools/` - Universal MoE packer (`pack_universal_moe.py`), GPTQ/MSE cold quantizer (`cold_gptq.py`, `cold_quant.py`), native HTTP server (`undertow_serve.mm` + `tools/serve/`), teacher-forced evaluator (`undertow_eval.mm`), CLI, and 79-test verification suites
- `docs/` - Full engineering decision log with every win and rejected dead end: [decisions.md](docs/decisions.md), [D32 80B Giant](docs/d32_v1_80b.md), [D33 Cold SSD GPTQ](docs/d33_v2_cold_ssd.md), [D34 Serve API](docs/d34_v3_serve_api.md), [low-ram-and-turbo-playbook.md](docs/low-ram-and-turbo-playbook.md), & [dit-streaming-playbook.md](docs/dit-streaming-playbook.md)

Inspired by [lxe/inference-optimization](https://github.com/lxe/inference-optimization) and built alongside the Apple MLX ecosystem. Released under the [MIT License](LICENSE).
