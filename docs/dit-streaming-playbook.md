# Undertow-DiT: Streaming Frontier Diffusion & Flow-Matching Transformers Playbook

**Date:** 2026-12-10
**Scope:** Running frontier dense Flow-Matching Diffusion Transformers (reference: `ideogram-ai/Ideogram-4.6-dev-fp8`, `9.3B` 34-layer single-stream DiT + `Qwen3-VL-8B` text encoder + `Flux2 KL VAE`, `16.7 GiB` packed on SSD) natively on Apple Silicon inside **`2.67-3.44 GiB` peak RAM** with **zero swapouts**, **zero Python/PyTorch/Xcode at runtime**, **exact T2I & Img2Img editing up to `1024x1024`**, and an **HTTP/SSE Remote Compute Node (`undertowd`)** integrated into `Undertow.app`.

**Related decision log:** `docs/decisions.md` (`D12`, `D13`, `D14`).
**Key commits:**
- `cf29969` - Stage 1 bare-metal Metal 3 + `MTLIOCommandQueue` streaming DiT engine, `.udit` packer, and `-ffast-math` `safe_tanh` fix.
- `97266de` - Stage 2 Post-Mid-Attn Spatial Tiled VAE (`< 3.5 GiB` @ `1024x1024`), generalized `Cond-KV Freeze`, calibrated `0.4 ms` 0-RAM live previews, and native SwiftUI Image Studio in `Undertow.app`.
- `23e23d8` & `959161f` - Generalized `undertowd` HTTP/SSE streaming compute node, adaptive 2-stage delivery, Remote Node switcher, and macOS ATS Tailscale fix.

---

## 1. First-Principles Roofline: Why Dense DiTs Stream Even Better Than MoE LLMs

In standard PyTorch/Diffusers, `Ideogram-4.6-dev-fp8` (`9.3B` DiT + `8B` text encoder + `Flux2` VAE) requires **`25-35 GiB` RAM**, making it impossible on a `16 GiB` Apple Silicon Mac without heavy swap thrashing.

At first glance, streaming a *dense* 34-layer DiT (`252 MiB/layer` in FP8) off SSD sounds slower than streaming sparse MoE experts. Physics says the exact opposite:

- **MoE LLM decode** runs `batch = 1` token per layer. GPU compute takes `< 1 ms`, so the engine is strictly NVMe-bandwidth bound.
- **Flow-Matching DiT denoising** processes **`S = 1,024` to `5,248` spatial + conditioning tokens in parallel** per step. Each DiT layer is heavily **GPU compute-bound** (`40-210 ms/layer`), while Apple Silicon NVMe (`MTLIOCommandQueue`, `6.3-7.5 GB/s`) streams the next `252 MiB` FP8 layer in **`34-40 ms`**.
- With a **2-layer ping-pong arena (`GPU computes layer L || MTLIO streams layer L+1`)**, SSD latency disappears completely behind GPU compute.

---

## 2. Stage 0 Silicon Truth Probe (Apple M5 `16 GiB`)

Before writing engine code, we measured real hardware limits on an Apple M5 (`16 GiB`, `nominal` thermal, `F_GLOBAL_NOCACHE` with `0.0 MiB` OS page cache verified via `mincore`):

| Operation | Measured on Apple M5 | Implication |
|---|---:|---|
| `MPSGraph` native `BFloat16` GEMM (`[1040 x 12288 x 4608]`) | **`11.82 TFLOPS`** (`9.97 ms`) | `MPSMatrixMultiplication` rejects BF16; cached `MPSGraphExecutable` hits full hardware throughput |
| `MTLIOCommandQueue` (`F_GLOBAL_NOCACHE`, cold NVMe) | **`6.30 - 6.92 GB/s`** | `252 MiB` FP8 layer loads in `~38-42 ms` with `0 MiB` OS page-cache pollution |
| 2-layer ping-pong (`GPU L \|\| MTLIO L+1`, 12 layers = `6 GiB`) | **`+0.9%` IO overhead** (`512 MiB` @ `S=5248`) | `0.0-0.9%` IO overhead across 1K T2I, 1K Edit, and sparse W4; peak footprint **`1.847 GiB`** |

---

## 3. Generalized Architecture (`engine/udit_*`, `tools/pack_udit.py`)

### 3.1 Streaming `.udit` Format (`tools/pack_udit.py`)
Every layer is packed into a 4KB-aligned contiguous block so `MTLIOCommandQueue` loads an entire transformer block in a single DMA operation:
- `text_embed.bin` (`1.2 GiB`) - only the needed prompt token rows are read via `pread` (never mmap'd or fully loaded).
- `text_layers.bin` (`6.5 GiB`, 36 layers) - drops all `467` unused `visual.*` tensors from `Qwen3-VL-8B` automatically.
- `dit_io.bin` (`283 MiB`) - input/output projections, indicator embeddings, `llm_cond_proj`, `final_layer`.
- `dit_layers.bin` (`8.4 GiB`, 34 x `252.4 MiB` FP8 `e4m3fn` + per-row FP32 scales).
- `vae.bin` (`321 MiB`) - FP32 Flux2 KL VAE weights (exact color fidelity, zero precision drift).
- `manifest.json` + `tokenizer.json` - model-agnostic geometry, tensor offsets, activation tap list, and native BPE tokenizer (runs via `NSRegularExpression` with zero external tokenizer library).

### 3.2 Three-Phase Phase-Aliased Arena
The three sub-models **never coexist in RAM**:
1. **Phase 1 (Text Encoder):** `pread` prompt rows -> 2-layer `MTLIO` ping-pong across 36 layers -> tap configured activation layers interleaved `(L, D, 13)` -> immediately release all GPU buffers (`0.84 GiB` peak).
2. **Phase 1.5 (Reference Image Encode, Img2Img Edit only):** Load PNG/JPG via `ImageIO` -> strip-tiled Flux2 VAE Encoder -> exact 128-ch `LATENT_SHIFT`/`LATENT_SCALE` normalization -> 4x4 patchify -> immediately release VAE (`~1.5-2.1 GiB` peak).
3. **Phase 2 (Single-Stream DiT):** Project static `h_text` and `h_ref` ONCE, then **immediately free `llm_cond_proj` (`245 MiB`)** before step 1. Stream 34 FP8 layers via 2-layer `MTLIO` ping-pong (`F_GLOBAL_NOCACHE`), Metal 3.1 native `bfloat` kernels, cached `MPSGraph` `BFloat16` GEMM & SDPA, exact 3D interleaved MRoPE (`mrope_section=(24,20,20)`, ref offset `65536`), and exact Acklam `ndtri` `LogitNormalSchedule` (`t: 0 -> 1`). Release all DiT buffers at step end.
4. **Phase 3 (Flux2 KL VAE Decoder):** Unpatch 2x2 -> Post-Mid-Attn Spatial Tiled VAE -> write PNG via `ImageIO`.

---

## 4. Major Optimizations & Measured Wins

### 4.1 Native `MPSGraph` `BFloat16` GEMM & SDPA (3x Faster Attention)
- `MPSMatrixMultiplication` asserts on `MPSDataTypeBFloat16`. Switching GEMMs to shape-cached `MPSGraphExecutable` unlocked native M-series `BFloat16` hardware at `11.82 TFLOPS`.
- Custom MSL `simdgroup_float8x8` FlashAttention at `S = 5248, D = 256` hit DRAM bandwidth at `545 ms` (`BQ = 8` re-read K/V 656x) and register-spilled at `BQ = 64` (`595 ms`). Switching to native `MPSGraph` `scaledDotProductAttention` in `BFloat16` dropped attention to **`194 ms` (`2.8-3.1x` faster)**.

### 4.2 Flux2 VAE Optimization Arc (`14.3s -> 1.54s`, `5.91 -> 3.36 GiB` @ `1024x1024`)
We eliminated four sequential bottlenecks in Phase 3 VAE:
1. **Strip-tiled `im2col + MPSMatrixMultiplication` Conv2d (`96 MiB` reusable scratch):** Replaced naive 3x3 conv shader (`14.3s` and `5.88 GiB` Edit spike) with strip-tiled GEMM + per-resblock `@autoreleasepool` commits -> `0.64s` at `512x512`, `max_err < 9e-6`.
2. **2-Stage High-Res ResNet Commits:** For tensors `>= 192 MiB` (`1024x1024`), split each ResNet block into 2 commits so `gn1(x)` and `x` release before `gn2`/`conv2`, dropping `1024x1024` peak RAM from `5.914 -> 4.907 GiB`.
3. **`MPSGraph` FP32 SDPA for `mid.attn_1`:** At `1024x1024`, `mid.attn_1` has `N = 128 x 128 = 16,384` spatial tokens (`~10s` in a 32-thread scalar loop). Moving `mid.attn_1` to `MPSGraph` SDPA cut total `1024x1024` VAE decode from **`12.36s -> 1.54s` (`8.0x` faster)**.
4. **Post-Mid-Attn Spatial Tiled VAE (`vae_crop_f32`):** Naive spatial VAE tiling splits `mid.attn_1`, causing color and exposure seams across tiles. Instead, Undertow-DiT runs `post_quant_conv -> conv_in -> mid.block_1 -> mid.attn_1 -> mid.block_2` **once globally** on the full latent (`512 x 128 x 128 = 32 MiB` @ `1024x1024`), then tiles ONLY the pure-convolutional upsample pyramid (`up.3..up.0 -> norm_out -> conv_out`) in `<= 72x72` latent tiles (`576x576` RGB) with `16`-latent-pixel (`128` RGB px) cosine-feathered overlap.
   - Result: `1024x1024` peak RAM dropped **`5.914 GiB -> 4.907 GiB -> 3.359 GiB`** (**`-2.55 GiB`** total, **under `3.5 GiB`**, `0` swapouts, `0` visible seams or tone shifts).

### 4.3 Generalized `Cond-KV Freeze` (`--freeze-cond N`)
In single-stream DiTs (`Ideogram 4.6`, `Flux`), static conditioning tokens (`[h_text, h_ref]`) make up `20-30%` of the sequence during Img2Img editing (`1,070` of `5,166` tokens at `1024x1024`).
- On refresh steps (`step % N == 0`, e.g. `N = 4`), all `L` tokens run normally and `dit_kv_cache_io` saves each layer's `(K_cond, V_cond)` (`[H, cond_len, Dh]`).
- On cached steps, all 6 giant GEMMs (`qkv`, `o`, `w1`, `w3`, `w2`) + 4 RMSNorms + SwiGLU + SDPA queries run **strictly on `num_img` tokens** (`dit_qkv_norm_mrope_offset`), attending against `[K_cond_cached || K_img]` and `[V_cond_cached || V_img]`.
- **Verified A/B on `1024x1024` Edit (`8` steps, `seed=77`):**
  - Cached step speed: **`140.8 -> 111.4 ms/layer` (`-20.9%` per step)**.
  - End-to-end wall time: **`42.68s -> 36.67s` (`-6.0s`)**.
  - Visual & pixel fidelity vs exact baseline: **`MAE = 2.95 / 255`, `PSNR = 36.38 dB`** (visually indistinguishable).
- **Roofline note:** On M3 Ultra at `512x512`, `39 ms/layer` is already at the NVMe bandwidth floor, so `Cond-KV Freeze` helps whenever GPU compute exceeds NVMe read (`1024x1024` on Studio, and both `512` and `1024` on M5).

### 4.4 Zero-RAM `0.4 ms` Calibrated Live Step Previews (`--live-preview`)
Running the full Flux2 VAE mid-DiT for progressive previews added `+1.3 GiB` to peak RAM (`2.90 -> 4.19 GiB`).
- We calibrated a **`32 -> 3` Ridge-regression linear RGB projection matrix + bias** directly from real `Flux2 KL VAE` latents of 4 diverse renders.
- After every DiT step, `write_live_latent_preview` projects the clean latent estimate `z_clean = z + (1 - s) * v` directly into a true-color RGB PNG in **`~0.4 ms`** with **`0 MiB` extra RAM**, written atomically via `tmp -> rename`.

---

## 5. Traps Caught & Rejected Experiments (Save Future Engineers Hours)

| Trap / Experiment | What Happened | Root Cause & Final Decision |
|---|---|---|
| **Metal `-ffast-math` `tanh()` NaN** | First real `Ideogram 4.6` render came out all-black (`5.6 KB` PNG). | Default Metal fast-math evaluates `tanh(x)` for `\|x\| > ~44` as `Inf/Inf = NaN`. Layer 3 `adaln_modulation` hit `\|x\| ~ 80`. Fixed in `udit_kernels.metal` with `safe_tanh(x) = tanh(clamp(x, -20.0f, 20.0f))` and `safe_silu(x)`. |
| **TaylorSeer 2nd-order velocity extrapolation (`--taylor`)** | Skipped steps `4, 6, 8, 10` (`10.69s` @ 512), but washed out & ghosted typography visually. | `Ideogram 4.6` is already distilled to a 12-step `LogitNormal` schedule with exponentially growing `dt`; quadratic extrapolation overshoots when letters form. **Replaced with native `--steps 8` schedule**: `11.41s`, `2.67 GiB`, razor-sharp typography. |
| **macOS ATS `NSAllowsLocalNetworking` + Tailscale** | `Undertow.app` failed `URLSession` calls to Tailscale `100.69.x.x` with `-1022` even though `NSAllowsArbitraryLoads = true` was set. | On macOS/iOS, adding `NSAllowsLocalNetworking = true` causes ATS to **ignore `NSAllowsArbitraryLoads`** and restrict HTTP strictly to RFC1918/link-local, blocking Tailscale's CGNAT `100.64.0.0/10`. Fixed by setting ONLY `NSAllowsArbitraryLoads = true` in `app/build_app.py`. |
| **macOS Tailscale userspace bind** | Binding `undertowd` directly to a Tailscale `100.x.y.z` IP fails with `EADDRNOTAVAIL` on sandboxed macOS Tailscale. | Bind `--host 0.0.0.0` (Tailscale forwards incoming tailnet traffic to `0.0.0.0:PORT`) and use `--token` if running on a shared LAN. |

---

## 6. Verified End-to-End Benchmarks (`Ideogram-4.6-dev-fp8`, `16.7 GiB` `.udit`)

All runs verified visually and numerically on real weights, `0` swapouts, `nominal` thermals:

| Scenario | Steps | Total Time | DiT ms/L | VAE Time | Peak RAM | Notes |
|---|---:|---:|---:|---:|---:|---|
| `512x512` T2I (Exact) | 12 | `15.54 s` | `33.5 ms` | `0.64 s` | **`2.90 GiB`** | Razor-sharp product + typography |
| `512x512` T2I (Fast Native) | 8 | **`11.41 s`** | `35.3 ms` | `0.70 s` | **`2.67 GiB`** | Identical visual crispness vs 12st |
| `512x512` Img2Img Edit | 12 | `17.12 s` | `36.3 ms` | `0.64 s` | **`2.87 GiB`** | Pixel-exact background & text lock |
| `1024x1024` T2I (Exact) | 12 | `47.83 s` | `110.3 ms` | `1.54 s` | `4.91 GiB` | Pre-tiling chunked VAE baseline |
| `1024x1024` T2I (Tiled VAE) | 8 | **`33.12 s`** | `108.2 ms` | `2.06 s` | **`3.36 GiB`** | **-2.55 GiB** vs start, `0` seams |
| `1024x1024` Edit (Tiled VAE) | 8 | `42.68 s` | `140.8 ms` | `1.95 s` | **`3.44 GiB`** | `5,166` tokens under `3.5 GiB`! |
| `1024x1024` Edit (`Cond-KV=4`) | 8 | **`36.67 s`** | **`111.4 ms`** | `1.95 s` | `4.34 GiB` | **`-20.9%`/step**, `36.38 dB` PSNR |

---

## 7. Remote Compute Node Protocol (`tools/undertowd.py`) & `Undertow.app` Image Studio

To separate UI (laptop) from compute/storage (Mac Studio, Mac Mini, or home server) over LAN or Tailscale with zero external dependencies:

- **Endpoints (`/v1/`):**
  - `GET /v1/health` - node name, Apple Silicon chip, RAM, active job count, latency probe.
  - `GET /v1/models` - auto-discovers all complete `.udit` bundles in `--models-dir`.
  - `POST /v1/image/generate` - streams HTTP/1.1 Chunked **Server-Sent Events (`text/event-stream`)**:
    - `event: job` (`job_id` for instant cancellation),
    - `event: phase` (`text`, `ref`, `vae`),
    - `event: step` (step telemetry + inline `~8-17 KB` calibrated true-color `preview_b64` at every step),
    - `event: done` (telemetry + inline `~100 KB` crisp `fast_jpeg_b64` for instant `<1s` pop-in + `png_url` for silent background lossless PNG upgrade!).
  - `GET /v1/jobs/{id}/image?format=png|jpeg` - downloads lossless PNG or fast JPEG.
  - `POST /v1/jobs/{id}/cancel` - immediately terminates the running `undertow_dit` process (`SIGTERM`).
- **Smart Reference Upload:** Before remote Img2Img editing, `Undertow.app` resizes and JPEG-compresses the reference image to target resolution (`~80 KB` vs `12 MB` original) for sub-second upload.
- **Native UI (`Undertow.app`):** Bundled `undertow_dit` + `udit_kernels.metal` inside `Contents/Resources/`, `Chat | Image` topbar mode switcher, `Local` / `Remote Node` switcher with latency badge, drag-and-drop canvas editing, draggable Before/After comparison slider, and progressive-disclosure `DiT Inspector` with `?` `InfoTip` tooltips.

---

## 8. Reproduction Commands

```bash
# 1. Pack any Ideogram-4.6-class FP8 checkpoint into streaming .udit format
python3 tools/pack_udit.py /path/to/Ideogram-4.6-dev-fp8 ~/undertow-data/ideogram-4.6-fp8.udit --part all

# 2. Build bare-metal engine & native Undertow.app (zero Xcode)
make all
python3 app/build_app.py --install

# 3. Local CLI: 512x512 T2I (8 native steps, ~2.67 GiB peak RAM)
./out/undertow_dit ~/undertow-data/ideogram-4.6-fp8.udit \
  --prompt "A minimalist ceramic mug reading UNDERTOW on dark wet basalt beside ocean waves" \
  --width 512 --height 512 --steps 8 --seed 42 --out out.png

# 4. Local CLI: 1024x1024 Img2Img Edit with Cond-KV Freeze + Post-Mid Tiled VAE
./out/undertow_dit ~/undertow-data/ideogram-4.6-fp8.udit \
  --ref input.png \
  --prompt "Change the sky to crimson sunrise clouds, keep everything else identical" \
  --width 1024 --height 1024 --steps 8 --freeze-cond 4 --out edited_1024.png

# 5. Start Remote Compute Node on any Apple Silicon Mac (LAN / Tailscale)
python3 tools/undertowd.py \
  --host 0.0.0.0 --port 7842 \
  --name "Mac Studio" \
  --models-dir ~/undertow-data \
  --bin ./out/undertow_dit \
  --shader ./engine/udit_kernels.metal
```
