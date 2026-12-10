# Undertow Low-RAM Compression & Turbo Inference Playbook

**Date:** 2026-12-10
**Scope:** Running 35B-class sparse MoE models (reference: `Qwen4-35B-A3B-oQ4e-mtp`) inside **`2.4-2.85 GiB` total RAM** on a 16 GiB Apple Silicon laptop (MacBook M5) with **zero swapouts**, **nominal thermals**, and **`18.6-29.4 tok/s`** decode speed - using 100% model-agnostic, hardware-agnostic mechanisms (zero hardcoded layer names or device constants).

**Related decision log:** `docs/decisions.md` (D10, D11).
**Commits:**
- `947d43d` - Model-agnostic resident compression (`Lite`), coalesced Q4 Metal kernels, and RAM ceiling presets.
- `f66fea4` - Hotness-split Hadamard-128 cold experts (`Turbo`), decode-only route tail-skip, persisted warm-start profile, and Speculation On/Off Governor.

---

## 1. Starting Problem & Constraints

On a 16 GiB MacBook M5 running `Qwen4-35B-A3B` from NVMe SSD:
- `resident.bin` alone occupied **`2.243 GiB`** (`1753 MiB` Q8 + `364 MiB` Q6 `lm_head` + `180 MiB` BF16 scales/biases/norms/router).
- Fixed runtime buffers (KV cache, ping-pong GDN states, 32 staging slots, scratch) add `~0.15 GiB`.
- Each Q4 expert cache slot takes `1.6875 MiB` (`1,769,472` bytes).
- To keep total footprint under **`3.0 GiB`**, the original `Full` bundle could only hold **`~256` cache slots** (`2.84 GiB` footprint, `25.5%` cache hit, `47.2 ms/tok` SSD IO, **`12.55 tok/s`**).
- Holding `1024` slots pushed footprint to `4.06 GiB` (`16.26 tok/s`), and `2048` slots pushed footprint to `5.8 GiB` (triggering macOS swap under desktop load).

**Engineering goal:** Cut total RAM footprint to **`2.0-3.0 GiB` max**, preserve crisp EN/RU/Code quality, maintain or beat the old `4.1 GiB` speed, and keep every algorithm generalized to any MoE model and Apple Silicon device (M-series Macs and iPhone).

---

## 2. External Sources & Prior Art Surveyed

We cloned and audited the full 799-technique corpus from:
- **`https://github.com/lxe/inference-optimization/`** (Markdown-first library of measured inference techniques and rejected experiments, CC0-1.0).

### Techniques examined and their verdict for Undertow

| Technique slug in `lxe/inference-optimization` | Core idea | Verdict in Undertow |
|---|---|---|
| `quant-weights/hyper-connection-q8-weight-only` | Protect hyper-connection matrices at Q8 because 80x sequential residual compounding breaks at low bitwidths | **Confirmed independently** during our Studio MLX per-role ablation (D10) |
| `quant-calibration/sensitivity-tiered-mixed-precision-plan` & `runtime-cost-aware-bit-allocation` | Allocate bitwidths per tensor role by measured KL per saved byte | **Implemented** (`tools/calibrate_resident.py` + `tools/repack_resident.py`, saves `848 MiB`) |
| `moe/online-learned-expert-tiering` | Persist live `(layer, expert)` routing frequencies and warm-start cache on boot | **Implemented** (`expert_profile.bin` 41 KiB, +6-10% prefill TTFT, feeds Hotness-Split) |
| `moe/readiness-ordered-phase-b-scheduling` & `moe/expert-deferral-one-layer-late` | Split Hit vs Miss experts inside a layer so GPU computes RAM hits while NVMe streams misses | **Built & measured, OFF by default** (`UNDERTOW_SPLIT_MOE=1`): lost `-4.7%` decode on M5 due to extra event sync + 40 extra `down_accum` launches/tok + unified fabric contention |
| `moe/route-tail-skip-missed-experts` | Skip SSD read & compute for missed low-rank tail experts without renormalizing weights (`renorm=0`) | **Implemented as opt-in Turbo Mode** (`--turbo 6` / `Turbo Tail Skip` toggle): **+15-23% decode**, decode-only so KV/GDN stay exact |
| `quant-weights/hotness-split-native-mxfp4-cold-requant`, `hadamard-128-expert-rotation`, `depth-and-down-proj-weighted-expert-bit-layout` | Keep hottest experts bit-exact Q4; rotate cold SSD-bound experts with 128-wide Walsh-Hadamard and quantize to Q2 gate/up + Q3 down | **Implemented** (`tools/repack_experts.py` + Metal `H128`/Q2/Q3 kernels): `-4.05 GiB` disk, `-37.3%` bytes/cold miss, **+17-31% decode** with exact routing |
| `speculative/speculation-on-off-governor` | Let live ratio-of-sums tuner turn speculation off (`drafts = 0`) when low acceptance makes drafting slower | **Implemented** (`knob_drafts` range `0..3` in `OnlineTuner` with MoE-free MTP KV sync) |
| `moe/router-bias-toward-resident-experts` | Bias router logits toward cached experts | **Rejected upfront** (source measured agent-task pass rate dropping `5.6 -> 4.5 / 10`) |
| `launch-fusion/deferred-rmsnorm-into-consumer-gemm` | Fold RMSNorm into consumer GEMM | **Rejected upfront** (source measured slower on small batch across every variant) |
| `quant-weights/entropy-coded-lossless-weights` | Huffman/ANS weight coding (DFloat11/ZipServ) | **Rejected upfront** (loses at small decode batch sizes vs fixed-bit register unpacking) |

---

## 3. Part I: Model-Agnostic Resident Compression (`Lite`, D10)

### 3.1 Per-component MLX sensitivity ablation (Mac Studio)

Measured on Mac Studio MLX (`Qwen4-35B-A3B-oQ4e-mtp`, multi-domain EN+RU+Code, baseline `ppl = 7.1084`):

| Single component downgraded | Saved RAM | `dPPL` | `KL` | `top-1` | Takeaway |
|---|---:|---:|---:|---:|---|
| Blanket Q4 on all resident >= 512 KiB | ~956 MiB | **+5.17** | 0.580 | 81% | Unusable - breaks due to HC + K/V |
| `hyper_connection` only -> Q4 | 171.2 MiB | **+3.84** | 0.403 | 84.3% | **Smoking gun**: 80x sequential residual chain |
| `hyper_connection` only -> Q6 | 85.6 MiB | +0.17 | 0.026 | 95.1% | Safe at Q6 |
| `self_attn.k_proj` / `v_proj` -> Q4 | 5.0 MiB ea | - | 0.041 ea | - | **96x higher `KL/MB` than `lm_head`** - keep Q8! |
| `linear_attn` (GDN) -> Q4 | 505.3 MiB | +0.24 | 0.059 | 93.0% | Huge savings, very low sensitivity |
| `self_attn` (Q/O) -> Q4 | 142.9 MiB | -0.002 | 0.046 | 92.8% | Huge savings, negligible loss |
| `lm_head` -> Q4 | 121.2 MiB | +0.05 | 0.017 | 94.4% | Lowest `KL/MB` (`0.000085 KL/MB`) |
| `shared_expert` -> Q4 | 59.0 MiB | +0.17 | 0.033 | 93.4% | `down_proj` cheaper than `gate`/`up` |

### 3.2 Generalized auto-calibration & repacking algorithm

- **`tools/calibrate_resident.py`** (runs on any MLX model in ~19 s):
  1. Walks the model generically and groups resident quantized linear projections by stripping numeric layer indices (`re.sub(r"\.\d+\.", ".*.", path)`). Zero hardcoded model or layer names.
  2. Phase 1: measures solo `(dKL, saved_MB)` across `{Q6, Q4}` for every discovered role on a compact EN+RU+Code prompt.
  3. Phase 2: sequential greedy allocation in ascending marginal `dKL / saved_MB`, **re-measuring live cumulative KL after every move**. If multi-layer compounding causes a move's live cost to spike >2.5x or exceed `--max-kl`, it rolls back and re-ranks automatically.
  4. Writes portable policy JSON (e.g., `docs/qwen4_resident_policy_lite.json`). On Qwen4: saves **`848.2 MiB`** (`2.243 -> 1.415 GiB`), calibration `dPPL = -0.06`, `KL = 0.092`.
- **`tools/repack_resident.py`** (runs locally on any Mac in ~12.6 s, pure NumPy, zero MLX dependency):
  - Applies any policy JSON directly to an existing `.q4mob` bundle.
  - Rewrites only `resident.bin` and `manifest.json` using exact MLX-compatible affine quantization (`uint32` LSB-first, IEEE round-to-nearest-even BF16 scales/biases, 64-byte alignment).
  - Clones untouched files (`experts.bin`, `embed.bin`, `ple.bin`, tokenizer) with APFS copy-on-write (`cp -c`, **0 extra disk bytes**).

### 3.3 Coalesced Metal Q4 kernels & manifest dispatch

In `engine/q4mob_kernels.metal` and `engine/q4mob_engine.mm`:
- Added zero-barrier L1-direct 8-byte `uint2` coalesced Q4 kernels (`qmv_q4`, `qmv_q4_t2_fast`, `qmv_q4_tn`, 2 rows/simdgroup = 8 rows/TG, supporting `gs=64` and `gs=128`), and added `gs=128` support to `qmv_q6*`.
- M5 Metal microbenchmark (`16 x [4096, 2048]`, `T=2`): `qmv_q4_t2_fast` = **`0.704 ms` (`107.2 GB/s`)** vs `qmv_q8_t2` = `1.530 ms` (`93.2 GB/s`) - **`2.17x` faster**.
- `encode_qmv_off` dispatches purely from `p.bits` (`4 / 6 / 8`) read out of `manifest.json`.

---

## 4. Part II: Five Optimization Techniques (D11)

### 4.1 Feature #1: Persisted Hot-Expert Warm-Start (`expert_profile.bin`)
- **Format:** `UTP1` binary (`16 B` header + `float[num_keys]`, `41 KiB` total), stored per bundle as `expert_profile.bin` (override with `UNDERTOW_PROFILE_PATH`).
- **Update rule:** Session counts merge atomically (`tmp + rename`) via `0.75 * old + session_freq` on engine exit and after each assistant reply in `Undertow.app` (disable save with `UNDERTOW_NO_PROFILE_SAVE=1`).
- **Preload:** On `Engine::load()`, ranks positive keys descending and loads top `active_slots` in 64-expert `MTLIOCommandQueue` batches (`135-210 ms` for 512-768 experts). Stamps LRU recency hottest-last and seeds LFU prior in `[1..8]`. Disable with `UNDERTOW_NO_WARMSTART=1`.
- **Measured M5 A/B (unseen EN/RU/Code prompts, 100% exact parity):**
  - Prefill / TTFT: **+6% to +10%** (`code 768`: `13.36 -> 14.64 tok/s`; `EN 512`: `14.02 -> 14.84 tok/s`).
  - Steady-state decode after 50-token prefill: `~0%` delta in 768-slot LRU mode because prefill touches ~1,500 expert calls and refreshes the cache before token #1.
  - Primary long-term value: fast TTFT + live hotness telemetry feeding Feature #4.

### 4.2 Feature #2: Split Hit/Miss GPU+SSD Overlap (`UNDERTOW_SPLIT_MOE=1`)
- **Design:** Partitioned `MoeExpertParamsTN` into `u in [0, n_ready)` (RAM hits + already-completed prefetches, `accum_mode = 0` on `hits_event`) and `u in [n_ready, kept)` (in-flight misses, `accum_mode = 1` on `ready_event`).
- **Measured M5 A/B (`Lite @ 768`, `2.85 GiB`):**
  - Baseline: `prefill 14.96`, `decode 16.38 tok/s`, `io 35.8 ms/tok`, `gpu 54.0 ms/tok`.
  - With Split: `prefill 15.53` (+3.8%), **`decode 15.61 tok/s` (-4.7%)**, `io 39.8 ms/tok`, `gpu 56.8 ms/tok`.
- **Why it lost on M5:** Adding a second `MTLSharedEvent` wait, second command encoder, and second `down_accum` kernel launch on every layer (+40 launches/token) plus unified memory fabric/power-budget contention between active Metal GPU and NVMe DMA outweighed the overlap savings.
- **Decision:** Kept clean behind opt-in `UNDERTOW_SPLIT_MOE=1`, **OFF by default**.

### 4.3 Feature #3: Decode-Only Route Tail Skip (`--turbo 6` / `Turbo Tail Skip`)
- **Studio MLX ablation (worst-case 100% miss rate; real 50% hit cache skips only ~half as many):**
  - `rank >= 7, renorm=0`: `dPPL = -0.065`, `KL = 0.048`, `top1 = 89.0%`
  - `rank >= 7, renorm=1`: `dPPL = +0.167`, `KL = 0.070`, `top1 = 88.5%`
  - **`rank >= 6, renorm=0`**: **`dPPL = -0.199`**, **`KL = 0.085`**, `top1 = 88.5%`
  - `rank >= 6, renorm=1`: `dPPL = +0.294`, `KL = 0.173`, `top1 = 83.0%` (**2x worse KL when renormalizing!**)
- **Design rules:**
  1. Never renormalize (`renorm = 0`): dropping a tiny additive tail vector avoids distorting top-6 magnitudes.
  2. Never skip cached/prefetched hits, never skip ranks `0..3`, never skip the MTP layer.
  3. **Decode-only (`compute_logits && T <= 2`)**: prefill always runs 100% exact so KV cache and recurrent GDN states are never corrupted.
  4. **CLI & UI:** `--turbo 6` (or `UNDERTOW_TAIL_SKIP_RANK=6`), live toggle `Turbo Tail Skip` in `Undertow.app` Tune tab.

### 4.4 Feature #4: Hotness-Split + Hadamard-128 Cold Experts (`Turbo` bundle)
- **Studio MLX calibration on completely disjoint unseen EN+RU+Code text:**
  - Hotness concentration: top 15% experts capture `53.4%` of unseen hits; top 25% capture `67.0%`; **top 35% capture `76.4%`**.
  - Quality comparison (`BASE unseen ppl = 6.1725`):
    - Plain Q3 all (`1.31 MB`): `dPPL +0.437`, `KL 0.142`, `top1 86.5%`
    - Hadamard-128 Q3 all (`1.31 MB`): `dPPL +0.397`, `KL 0.129`, `top1 86.5%`
    - Hadamard-128 Q3 gu + Q4 down (`1.44 MB`): `dPPL +0.392`, `KL 0.084`, `top1 87.0%`
    - 25% Hot Q4 + 75% Cold Had-Q3 all (`1.31 MB`): `dPPL +0.188`, `KL 0.054`, `top1 90.0%`
    - **35% Hot Q4 + 65% Cold Had-Q2 gu + Q3 down (`1.0625 MiB`)**: **`dPPL +0.111`, `KL 0.0694`, `top1 91.5%`**, `experts.bin` `17.30 -> 13.24 GiB` (`-4.05 GiB`), **-37.3% NVMe bytes per cold miss**!
- **Storage format (`expert_index.bin` + `manifest.json["experts"]["cold_format"]`):**
  - `expert_index.bin`: `16 B/entry` (`uint64 offset`, `uint32 nbytes`, `uint32 fmt`). Fully backwards-compatible: bundles without `index_file` run unchanged as `fmt = 0`.
  - `fmt = 0` (Hot, 35% per layer + 100% of MTP layer): untouched Q4 (`1,769,472 B`).
  - `fmt = 1` (Cold, 65% per layer): `H128`-rotated `gate_proj` Q2 (`262,144 B`) + `up_proj` Q2 (`262,144 B`) + `down_proj` Q3 (`393,216 B`) + 6 BF16 scale/bias tables (`32,768 B` ea) = **`1,114,112 B` (`1.0625 MiB`, exact 64 KiB multiple)**.
  - Q2 packing: 16 values LSB-first per `uint32`. Q3 packing: 16 values (48 bits) LSB-first per `3 x uint16` (no cross-word branches in Metal).
- **Metal runtime (`engine/q4mob_kernels.metal`):**
  - `hadamard128_rotate`: 5 `simd_shuffle_xor` stages in registers + 2 threadgroup-shared stages + `1/sqrt(128)` scale (`~1-2 us/layer` on `b_mixed -> b_mixed_had`).
  - `hadamard128_rotate_h_t1` / `hadamard128_rotate_h_tn`: in-place `H128` on `b_ex_h_all` for `fmt == 1` experts only (hot experts return in 1 instruction).
  - `unpack_q2_16` & `unpack_q3_16` integrated directly into `T=1`, `T=2`, and `T=3..4` MoE kernels.
  - `load_expert_io()` reads exact `(offset, nbytes)` from `expert_index` for every miss, prefetch, warm-start, and MTP load.

### 4.5 Feature #5: Speculation On/Off Governor (`drafts in {0, 1, 2, 3}`)
- Expanded `OnlineTuner`'s `knob_drafts` from `[1, 3]` to `[0, 3]` (override via `UNDERTOW_NO_SPEC_GOV=1`).
- Uses `OnlineTuner`'s ratio-of-sums cost (`blk_ms / blk_tok`) + `2*SE` significance gate.
- When `drafts = 0` (`T=1`) runs in `step_mtp_n`, keeps MTP KV cache synced via MoE-free `run_mtp(..., compute_draft=false)` and records `(1, ms)` in the tuner so transitions `1 <-> 0` are seamless.

---

## 5. Traps & Bugs Caught During Verification (Do Not Repeat!)

1. **MLX `omlx` cached-weight trap during Studio ablation:**
   - `omlx`'s patched `Qwen4` attention (`_gathered_text_decode`) caches fused QKV weight pointers/bitwidths. Mutating `QuantizedLinear.bits` in-place while `_gathered_text_decode` was active caused cached decode to read 4-bit weights as 8-bit garbage even though uncached prefill had `dPPL = +0.05`.
   - **Fix:** `tools/calibrate_resident.py` explicitly disables `_gathered_text_*` shortcuts before calibration.
2. **IEEE-754 `NaN * 0.0f == NaN` hazard at `T=1` with Cold Experts + Tail Skip:**
   - When `prompt_len % 4 == 1`, the final prefill chunk runs at `T=1`. Skipped tail slots pointed to `uniq_slots[0]` with `req_w[k] = 0.0f` and `fmt[k] = 0`. If `uniq_slots[0]` held a `1.06 MiB` cold expert, reading Q4 `ds`/`db` at `1.65 MiB` read uninitialized `NaN` -> `fma(NaN, 0.0f, acc) = NaN` -> `argmax(NaN)` emitted token `0` (`'!'`) forever.
   - **Fix:** Early-out `if (p.weights[k] == 0.0f) return;` in `moe_experts_gate_up_swiglu` and `if (wk == 0.0f) continue;` in `moe_experts_down_accum`, AND gate tail-skip strictly to decode (`compute_logits && T <= 2`).
3. **`zsh` word-splitting trap in benchmark scripts:**
   - In macOS `zsh`, unquoted `$extra` containing `"--turbo 6"` passes as ONE single argv string (`"--turbo 6"`), which `undertow_cli` silently ignores. Always pass explicit args or `${=extra}` in zsh.

---

## 6. Final Verified M5 Combination Matrix

All runs measured on MacBook M5 (16 GiB RAM), MTP ON, `swapouts = 0`, `thermal = nominal`, verified clean coherent output text on EN, RU, and Python Code:

| Configuration | Bundle | Cache Slots | Footprint | Prefill | Decode | SSD IO | Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline `Full` (`< 3G` cap) | `qwen4-35b-a3b` | 256 | `2.84 GiB` | `14.68` | **`12.55 tok/s`** | `47.2 ms` | `25.5%` |
| `Lite` (Exact routing) | `qwen4-35b-a3b-lite` | 768 | `2.85 GiB` | `15.86` | **`15.88 tok/s`** (+27%) | `38.0 ms` | `43.9%` |
| `Lite + Turbo6` (EN+Code) | `qwen4-35b-a3b-lite` | 768 | `2.85 GiB` | `15.18` | **`18.26 tok/s`** (+45%) | `25.5 ms` | `48.1%` |
| `Turbo` (Had-128, Exact, EN+Code) | `qwen4-35b-a3b-turbo` | 768 | `2.86 GiB` | `18.54` | **`18.59 tok/s`** (+48%) | `29.2 ms` | `42.6%` |
| `Turbo` (Had-128, Exact, Code) | `qwen4-35b-a3b-turbo` | 768 | `2.86 GiB` | `17.77` | **`20.10 tok/s`** | `29.0 ms` | `42.0%` |
| `Turbo` (Had-128, Exact, RU) | `qwen4-35b-a3b-turbo` | 768 | `2.81 GiB` | `23.69` | **`23.81 tok/s`** | `19.7 ms` | `59.0%` |
| **`Turbo + Turbo6` (EN+Code)** | `qwen4-35b-a3b-turbo` | 768 | **`2.85 GiB`** | `18.48` | **`22.82 tok/s`** (**+82%**) | **`19.4 ms`** | `48.3%` |
| **`Turbo + Turbo6` (Code)** | `qwen4-35b-a3b-turbo` | 768 | **`2.85 GiB`** | `16.72` | **`19.79 tok/s`** | **`22.9 ms`** | `43.9%` |
| **`Turbo + Turbo6` (RU)** | `qwen4-35b-a3b-turbo` | 768 | **`2.81 GiB`** | `20.66` | **`29.35 tok/s`** | **`11.7 ms`** | `60.8%` |
| **`Turbo + Turbo6` (Ultra-light)** | `qwen4-35b-a3b-turbo` | 512 | **`2.44 GiB`** | `18.99` | **`19.43 tok/s`** | **`22.6 ms`** | `36.7%` |

---

## 7. Local Bundles, Tools & Reproduction Commands

### Local bundles on MacBook M5 (`~/undertow-data/`)
- `qwen4-35b-a3b.q4mob` - Original `Full` bundle (`2.24 GiB` resident + `17.30 GiB` Q4 experts; untouched).
- `qwen4-35b-a3b-lite.q4mob` - `Lite` bundle (`1.42 GiB` Auto-Q4/Q6 resident + APFS-cloned Q4 experts).
- `qwen4-35b-a3b-turbo.q4mob` - `Turbo` bundle (`1.42 GiB` Lite resident + `13.24 GiB` Hotness-Split Hadamard-128 Q2/Q3 experts + `expert_index.bin` + `expert_profile.bin`).

### Reproducing on ANY new MoE model
```bash
# 1. Calibrate model-agnostic resident bitwidth policy (on MLX host, ~19s)
python3 tools/calibrate_resident.py \
  --model /path/to/mlx-model \
  --target-save-mb 840 --max-kl 0.11 --allowed-bits 6,4 --group-size 64 \
  --out docs/resident_policy.json

# 2. Repack resident.bin locally in ~13s (pure NumPy, APFS-clones experts/embed/ple)
uv run --with numpy python3 tools/repack_resident.py \
  --src ~/undertow-data/model.q4mob \
  --policy docs/resident_policy.json \
  --dst ~/undertow-data/model-lite.q4mob

# 3. Repack Hotness-Split Hadamard-128 Q2/Q3 cold experts locally in ~77s
uv run --with numpy python3 tools/repack_experts.py \
  --src ~/undertow-data/model-lite.q4mob \
  --profile ~/undertow-data/model-lite.q4mob/expert_profile.bin \
  --dst ~/undertow-data/model-turbo.q4mob \
  --hot-frac 0.35 --workers 8

# 4. Build CLI and native macOS app (no Xcode required)
make out/undertow_cli
python3 app/build_app.py
```

### Runtime flags & environment variables for A/B testing
- `--turbo 6` / `UNDERTOW_TAIL_SKIP_RANK=6` - Decode-only route tail skip (`8` = exact off).
- `UNDERTOW_NO_WARMSTART=1` - Skip `expert_profile.bin` preload on boot.
- `UNDERTOW_NO_PROFILE_SAVE=1` - Do not update `expert_profile.bin` on exit.
- `UNDERTOW_NO_SPEC_GOV=1` - Lock `OnlineTuner` drafts to `1..3` (disable `drafts = 0`).
- `UNDERTOW_SPLIT_MOE=1` - Opt-in experimental Split Hit/Miss overlap (default OFF).
- `UNDERTOW_RAM_GOVERNOR=1` - Enable eviction-probe dynamic RAM governor.

---

## 8. Next High-Leverage Opportunities (Backlog)

1. **Port `Lite` + `Turbo` stack to iPhone 17 Pro (`qwen4-ios-probe`):**
   - `1.42 GiB` resident frees `+848 MiB` inside iOS's strict `2.7 GiB` ceiling -> expert cache jumps from `132` slots (`14.5%` hit) to **`~600` slots (`~50%` hit)**!
   - Combined with `2.17x` faster `qmv_q4_t2_fast`, `-37.3%` cold NVMe reads (`experts.bin` shrinks by `-4.05 GiB`), and optional `Turbo 6`, iPhone 17 Pro should leap from `11.38 tok/s` to **`~18-24 tok/s`**!
2. **Variable-size cache pool for Cold Experts (future):**
   - Currently each RAM slot is `1.69 MiB` max so any hot or cold expert fits cleanly. Separating a compact `1.06 MiB` cold-slot arena could fit `+20-30%` more slots in the same RAM budget if needed.
