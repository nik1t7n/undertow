# undertow engineering decisions

Each entry: the problem and how it was measured, alternatives, the choice, the evidence. Numbers come from
`stage0/RESULTS.md` and `stage1/RESULTS.md`.

## D1. Expert cache policy chosen from the pool size (Stage 1)

Problem. A Qwen4 token walks 40 layers x 8 experts = 320 (layer, expert) pairs in strict cyclic order. Stage 0
replayed real routing (6 texts, EN/RU/code, chats and 8-10k token documents) through a simulator.

Evidence. Below 320 slots plain LRU hits 0% (Belady cyclic thrashing) and frequency admission (LFU) is the only
policy that works (iPhone regime: 96-144 slots, ~30%). From 512 slots up, LRU beats LFU by 2-6 points on every
text (2048 slots: LRU 79-82% vs LFU 75-78%), because consecutive tokens reuse experts and a whole token now fits.

Choice (revised after the first real-weight runs). The threshold is the measured working set of a decode step, not
`layers * top_k`: MTP verifying up to 4 tokens touches 550-710 distinct experts per step, so a 512-slot pool chosen
as LRU by the old rule thrashed to 0% hits (M5, chat_code, MTP: LRU 9.8 tok/s, LFU 13.2 tok/s, +34%). The engine now
keeps an EMA of distinct experts resolved per step and uses LRU when `active_slots >= 1.05 * ws` (0.95 to switch
back, hysteresis). Effect at 512 slots with MTP on three prompts: 8.7/9.9/9.9 -> 11.3/13.6/13.1 tok/s, identical
tokens. Near the boundary (1024 slots, ws ~700) the winner depends on the text (chat_code LFU +10%, chat_en LRU +4%);
an adaptive policy (ARC-like) is the next step if that gap matters. Recomputed every step and on pool resizes; LRU always
admits, LFU admits only when the candidate's decayed frequency beats the coldest slot. One admission function
(`admit_to_cache`) serves misses and prefetches. Override: `UNDERTOW_CACHE_POLICY=lru|lfu`.

Rejected. ARC/2Q: more state for at most the gap between LRU and the static oracle, which the traces show is small
at laptop sizes; revisit if a model with weaker locality shows a bigger gap.

## D2. Prefetch goes through cache admission, zero-copy into the slot (Stage 1)

Problem. Stage 0 found prefetched experts were DMA'd into transient staging slots and never entered the pool. With
a perfect predictor the hit rate collapsed to 4.9% and decode fell to 11.4 tok/s (1024 slots), below no-oracle.

Choice. The L->L+1 prefetch asks `admit_to_cache` for a slot and DMAs straight into it; staging is used only when
the policy refuses (LFU regime). A later hit on a slot whose prefetch DMA may still be in flight waits on the
prefetch event (counted as a prefetch hit). Slots that the GPU or an in-flight DMA may touch are excluded.

Evidence. Same machine, interleaved A/B at 2048 slots: hit 71.7% -> 75.2%, IO 11.0 -> 9.1-9.9 ms/token,
15.7-16.0 -> 16.1-16.4 tok/s. Perfect-predictor run at 1024 slots: 11.4 -> 16.4 tok/s. Output tokens unchanged
(Studio parity run reproduces the MLX reference `Paris<|im_end|>`).

## D3. macOS: experts file marked F_GLOBAL_NOCACHE (Stage 0)

Problem. MTLIOCommandQueue reads on macOS fill the unified buffer cache: +2.1 GiB after 60 GB of random reads
(mincore over the file), so "no page cache growth" was false on the Mac.

Choice. Before opening the MTLIO handle, `fcntl(fd, F_GLOBAL_NOCACHE, 1)` on the experts file. Measured: page
cache stays at 0.000 GiB, MTLIO throughput unchanged (6.4-7.0 GB/s at 16-32 loads per command buffer).
Alternative kept in reserve: pread F_NOCACHE from 4 threads into the shared pool (6.5 GB/s, also no cache).

## D4. Memory budget follows live pressure (Stage 1)

Problem. Stage 0 on the 16 GiB M5 under normal desktop load: 3.3 GiB footprint, no swap; 4.1 GiB, +267 MiB;
5.8 GiB, +680 MiB. A fixed budget is either too timid or makes the user's other apps swap.

Choice. `engine/memory_governor.h`: a 250 ms sampler of `kern.memorystatus_vm_pressure_level` and system swapouts.
Pressure or fresh swapouts (more than 1 MiB per period) shrink the pool by 25% with a 10 s growth cooldown; 2 s of
calm with 1.5 GiB of reclaimable memory to spare grows it by 128 slots, up to the user cap. The engine applies the
target between tokens. The pool lives on anonymous VM wrapped zero-copy as a Metal buffer, so dropped slots are
returned with `madvise(MADV_FREE_REUSABLE)` and the footprint really falls. Enable: `UNDERTOW_RAM_GOVERNOR=1`.

Evidence so far. Under a parallel compile storm (another session building with clang, 110 MB/s of system
swapouts) the governor shrank 2048 -> 128 slots within seconds and held the footprint at 2.6 GiB.

## D5. Where the GPU time goes (Stage 1)

Problem. Stage 0: 37.9 ms/token with zero disk IO versus a bandwidth floor of about 27 ms (22 ms skeleton at
111 GB/s + 5 ms of cached experts).

Measurement. Sum of GPUStartTime..GPUEndTime over every command buffer of a step, all-hit replay at T=1:
GPU execution 27.2-27.8 ms per token, wall 36.0-37.7 ms, 42 CPU<->GPU round trips per token, CPU routing and
cache resolution 0.07 ms.

Conclusion. The kernels already run at the memory-bandwidth floor. The missing ~9-10 ms are 42 round trips of
~0.23 ms: every layer waits for the GPU to finish, the CPU reads the router output, picks slots, encodes and
commits the MoE command buffer, and the GPU sits idle meanwhile. Stage 2 target: take the CPU off the critical
path (encode the token's layers ahead, gate each MoE on a shared event the CPU signals after resolving slots, keep
slot tables in a shared buffer), worth up to ~35% at T=1 (36 -> 27 ms/token) and proportionally less with MTP.

## D6. MTP output equals plain decoding except at near-ties (Stage 1)

Problem. Greedy decoding with MTP should be lossless, yet on the Studio reference runs (same engine, same bundle) the
MTP output left the plain T=1 output at token 28 (chat_en) and 35 (chat_ru); chat_code matched 128/128.

Experiments (Studio, bundle with the 2026-12-07 MTP head, `tools/undertow_cli.mm` diagnostics):
- Oracle drafts (`UNDERTOW_ORACLE`): drafts are the T=1 continuation, so every verify accepts and the partial-accept
  replay never runs. Divergence stays at exactly 28 and 35, so the rollback replay is not the cause.
- Draft depth 1, 2, 3: divergence at 35 in all three.
- Plain T=1 decoding after the same T=4 chunked prompt prefill (`UNDERTOW_BATCHED_PREFILL`): diverges from
  step-by-step prefill at 28 and 35, and then matches MTP 128/128 (chat_en) and up to token 52 (chat_ru).
- Top-2 logit gaps at every divergence: 0.10 (chat_en@28: 22.43 vs 22.33), 0.04 (chat_ru@35: 18.69 vs 18.65),
  0.13 (chat_ru@52: 15.18 vs 15.05).

Conclusion. The T=4 kernels reduce in a different order than T=1 (fp16 state, fp32 accumulation), the difference is
far below 0.1 logits, and it only changes a token where the top two are within ~0.1, after which the texts are both
valid continuations. Not a bug; parity is therefore checked per mode across machines (M5 vs Studio, identical ids
required), and plain-vs-MTP equality is reported as "identical up to near-ties". Making T=1 and T=4 bit-identical
(same reduction order in both kernels) is possible but costs T=4 speed; not needed now.

## D7. Pipelined forward: the GPU no longer waits for the CPU between layers (Stage 2)

Problem. D5: 42 synchronous CPU<->GPU round trips per token (~0.23 ms each) left the GPU idle 8-10 ms of a 36-38 ms
all-hit token. Each layer ended with `waitUntilCompleted`, then the CPU read the router, resolved cache slots,
encoded and committed the next command buffer while the GPU sat idle.

Design. Command buffers are encoded one layer ahead. Layer l's buffer is: partA(l) + `signal router(l)` when not
fused into l-1, shared expert(l), `wait ready(l)`, routed experts(l) with parameters read from a per-layer buffer
(`b_route_params`, gate/up grid by indirect dispatch since the number of unique experts is only known after routing),
hyper-connection write, then partA(l+1) + `signal router(l+1)` or the LM head. The CPU waits for router(l) on the
shared event, resolves slots, writes the parameters and either signals ready(l) itself (all hits) or lets the miss IO
command buffer signal it after the loads. The shared expert runs while the CPU resolves. `UNDERTOW_SYNC=1` keeps the
old path for A/B; checkpoints (debug) use it too.

Three things had to be right for IO-bound decoding not to lose speed (each measured, chat_code, 1024 slots):
1. Miss loads go before the wait on this layer's prefetch inside the IO command buffer (commands in one IO buffer
   run in order): 13.1 -> 13.65 tok/s.
2. The next prefetch chains on the miss loads only (own event), and a staging bank is waited for right before the
   next prefetch into that bank, not at the end of every layer, so the CPU is never late for router(l+1) because of
   an unneeded prefetch.
3. How the CPU waits: pure spinning was best with no IO (30.2-30.6 ms/token) but cost 3-7% when IO was in flight (a
   P-core at full power competes with GPU and SSD for the laptop's power budget); polling with 10 us sleeps fixed IO
   but gave back half the all-hit gain; ARM WFE behaved like spinning; an adaptive sleep-then-spin estimate fed back
   on its own oversleep and was dropped. Rule kept: sleep-poll when the previous layer waits on IO (the router is
   >0.5 ms away), spin when only GPU work is ahead.

Result (M5, interleaved A/B, identical tokens on 8 runs + the MLX reference prompt):
- all-hit replay: 37.3-37.8 -> 31.3-33.2 ms/token, 26.9 -> 30.3-31.3 tok/s (+14-17% at thermal "fair", +19% nominal);
- 2048-slot replay with real routing: 19.3-19.9 -> 20.4-20.9 tok/s (+3-9%);
- real prompts, 1024 slots: chat_code T=1 14.4-14.5 -> 14.6, chat_ru MTP 15.2-16.8 -> 17.1 tok/s.
The remaining ~4-6 ms over the ~27 ms bandwidth floor are CPU wake/resolve latency per layer (40 handoffs). In IO-bound
runs the critical path is now the miss IO latency per layer (~0.5 ms per load batch), which pipelining cannot hide.

## D8. Prefetch depth and MTP draft depth are tuned online by measured ms per token (Stage 3)

Requirement (2026-12-09): no constants tuned to one machine or one model; depths follow measurements.

MTP head. The dead-code rule (the speculative head's only state is its KV cache, so MoE and LM head run only for
the last token, and not at all during prefill) was already in the engine (q4mob Stage 4C), applies to any
single-layer speculative head, and needed no change.

Draft depth. Fixed depths on the M5, 1024 slots, K=9, two runs each (decode tok/s): chat_code 15.7 / 15.5 / 13.7 and
chat_ru 16.7 / 15.8 / 14.6 for max_drafts 1 / 2 / 3, chat_en 14.0 / 15.4 / 12.6. The old default 3 was the worst
everywhere (verifying 4 tokens touches 550-710 distinct experts per step vs 449-535 at depth 1, and disables the
L->L+1 prefetch, which runs only for T <= 2); the best depth depends on the text.

Prefetch depth, rejected rules (M5, 1024 slots, medians of 4 interleaved runs vs fixed K=9):
- loads per layer = measured GPU window per layer x measured disk loads per ms: budget 2-3, chat_ru -8%;
- load a candidate when precision(rank) x miss latency > (1 - precision) x load time, with precision learned per
  predictor rank: depth 5-6, -2 to -7%.
Both cost models undervalued deep prefetch: the SSD idles while the GPU computes, so a useless load rarely delays a
real miss, and the small-batch load rate underestimates the SSD's parallel throughput.

Choice. `engine/online_tuner.h`: coordinate descent over integer knobs by measured ms per token, paired blocks of 8
decode steps (current value, then one knob at a neighbour), adopt if 3% cheaper, exponential back-off for a knob
that loses both ways, one knob probed at a time. Knobs: prefetch K in [1, staging bank], starting at the model's
top-k; MTP draft depth in [1, 3], starting at 1. Fixed values remain available (--prefetch K, --max-drafts D).

Tuner iterations (M5, 1024 slots, MTP on, 384 tokens, medians of 2, decode tok/s, code / ru / en):
- old fixed default (3 drafts, K=9): 14.3 / 13.8 / 12.8;
- best fixed found by hand for this machine (1 draft, K=9): 15.2 / 15.8 / 13.6 (second run 14.8 / 15.9 / 14.1);
- tuner v1, probe after every block, 3% margin: 14.3 / 15.3 / 14.2 (exploration about half the blocks);
- v2, back-off after every failed probe: 14.9 / 14.8 / 13.9 (false wins from block noise: chat_ru went to K=4-6);
- v3, adopt only if the win exceeds 2 standard errors of the difference of per-step block means: 14.7 / 15.3 / 13.9,
  i.e. -1 / -4 / -2% against the hand-picked setting for this machine and +3 / +11 / +8% against the old default.
The remaining gap is exploration on short runs and chat_ru settling at 2 drafts; the hand-picked setting is a constant
for one machine and one cache size, which the requirement rules out.

## D9. Governor grows by probing and measures eviction, not the pressure flag (Stage 4)

Problem. Under the Stage 1 governor (shrink on pressure level above normal or on system swapouts), a run on the
16 GiB M5 with ordinary desktop apps sat at macOS level "warn" for the whole run with zero swapouts per tick, so the
cache fell 507 -> 128 slots and never grew: 12.6 tok/s at 22.6% hits (chat_ru, MTP), versus 16-17 tok/s at 1024.

Measurement. Gross compressions churn at 100-650 MB/s on a busy desktop with as much decompressed, independent of
the cache size (128 / 512 / 1024 / 1536 slots: 648 / 219 / 0 / 240 MB/s), so they are no signal. The net change of
memory held in the compressor (total_uncompressed_pages_in_compressor) plus swapouts sits at about 0 per 2 s at rest
and shows exactly what the system pushed out of RAM.

Choice. Eviction = net compressor growth + swapouts per 2 s window. Growth is a probe of one step (128 slots,
216 MiB): if eviction during the next window exceeds the baseline (learned only while holding still, starting at 0,
the model-load window skipped) by a quarter of the step, the step is returned and becomes a ceiling, retried after a
back-off that doubles per failed probe. Eviction above two steps per window while holding still, or the critical
level, shrinks by 25%. A window where others freed more than a step clears the ceiling. Level "warn" alone no longer
shrinks. The initial size is what fits in free + droppable file cache minus one step.

Spot tests (M5, chat_ru, MTP, cap 2048):
- calm machine: grew to 2048 slots, 21.7 tok/s, 80.8% hits, no swap added;
- 4 GiB incompressible allocation by another process 15 s in: 2048 -> 1536 -> 1152 -> 864 within 6 s, one failed
  probe while the hog held memory, then back up 864 -> 1632 in 128-slot steps after it exited; 16.9 tok/s overall.
The Stage 1 governor on the same calm machine also reached 2048 (19.9 tok/s); the difference shows only when the
warn flag is up without eviction, as in the first trace.

## D10. Model-agnostic sensitivity-aware resident compression and coalesced Q4 kernels

Problem. On a 16 GiB MacBook M5, `resident.bin` alone occupies 2.243 GiB (1753 MiB Q8 + 364 MiB Q6 `lm_head` + 180 MiB BF16).
To hold a 1024-slot expert cache (1.77 GiB), total footprint reaches 4.1 GiB; capping footprint under 3.0 GiB leaves only
~256 cache slots (11.7 tok/s, 26% hits).

Alternatives measured (Studio MLX, EN+RU+Code calibration, baseline ppl 7.11):
- Blanket Q4 on all resident tensors >= 512 KiB: rejected (dPPL +5.17, KL 0.58). Per-role ablation showed that
  `hyper_connection` (dPPL +3.84 alone from 80x sequential residual compounding), `k_proj`/`v_proj` (96x higher KL/MB
  than `lm_head`, only 5 MiB savings each), and `shared_expert` gate/up dominate sensitivity.
- Experts Q3 (gs=64): rejected for now (dPPL +0.74, KL 0.20 vs 0.09, requires repacking 18.6 GB `experts.bin` and new Q3 MoE
  kernels), while compressing only resident weights already reaches 2.4-2.85 GiB total RAM.

Choice. Two model-agnostic tools with zero hardcoded layer or model names:
1. `tools/calibrate_resident.py`: discovers resident quantized roles by replacing numeric layer indices with `*`, measures
   marginal `delta_KL / saved_MB` across `{Q6, Q4}` on a short EN+RU+Code prompt, and runs sequential greedy selection with
   live compounding verification (automatically rolling back/re-ranking any move whose live marginal cost spikes). On Qwen4
   it saves 848.2 MiB (`2.243 -> 1.415 GiB`) in 19 s with calibration dPPL -0.06 and KL 0.092, leaving `experts.bin` untouched.
2. `tools/repack_resident.py`: pure-NumPy MLX-compatible affine repacker (runs locally in 12.6 s on M5, clones untouched
   files via APFS `cp -c` with zero extra disk bytes).
3. `engine/q4mob_kernels.metal` + `engine/q4mob_engine.mm`: zero-barrier L1-direct 8-byte `uint2` coalesced Q4 kernels
   (`qmv_q4`, `qmv_q4_t2_fast`, `qmv_q4_tn`, 2 rows/sg = 8 rows/TG, supporting `gs=64` and `gs=128`), plus `gs=128` support
   in `qmv_q6*`, dispatched purely by `p.bits` from `manifest.json`. Microbenchmark on M5 (`16 x [4096, 2048]`, T=2):
   `qmv_q4_t2_fast` runs 0.704 ms (107.2 GB/s) vs `qmv_q8_t2` 1.530 ms (93.2 GB/s) - 2.17x faster.

Verification (M5, MTP on, 160-token mixed EN+Code prompt, alternating A/B, nominal thermal, 0 swapouts):
- Same ~2.85 GiB RAM ceiling: Full @ 256 slots = 11.72 tok/s (2.844 GiB, 26.1% hit) vs Lite @ 768 slots = 14.20 tok/s
  (2.855 GiB, 44.2% hit) -> +21.2% faster at identical RAM.
- Same 768 / 1024 slot counts: Lite saves 830-850 MiB (3.688 -> 2.855 GiB at 768; 4.058 -> 3.229 GiB at 1024) while
  matching decode speed (14.20 vs 14.54; 16.19 vs 16.26) and speeding up prefill (+10.5% at 1024) and MTP (-11%).
- Spot tests on Lite @ 768 (2.81-2.85 GiB): RU 18.12 tok/s (56.3% hit), Code 15.51 tok/s (94.1% accept); EN T=1 vs MTP
  matched token-for-token at 512 slots (2.33-2.44 GiB).

## D11. Five inference-optimization techniques evaluated individually and combined

Evaluated 5 techniques from `lxe/inference-optimization` on M5 (Lite `1.42 GiB` resident, `<= 2.85 GiB` RAM, 0 swapouts,
nominal thermal) and Studio MLX, keeping every winner generalized and turning off any regression:

1. **Persisted hot-expert warm-start (`expert_profile.bin`, 41 KiB, EWMA 0.75 decay):**
   - Preloads top-`active_slots` experts via `MTLIOCommandQueue` in 135-210 ms.
   - Result: +6-10% prefill/TTFT on cold start (`13.36 -> 14.64 tok/s` code, `14.02 -> 14.84` EN@512), 100% token-exact
     parity, ~0% steady-state decode delta after a 50-token prefill flushes 768 LRU slots. Kept on by default (and feeds
     #4's hotness ranking).

2. **Split Hit/Miss GPU+SSD overlap inside each layer (`UNDERTOW_SPLIT_MOE=1`):**
   - Partitioned `MoeExpertParamsTN` into Phase 0 (RAM hits on `hits_event`) and Phase 1 (misses/prefetches on
     `ready_event`, `accum_mode=1`).
   - Result on M5: prefill +3.8% (`14.96 -> 15.53`), decode **-4.7%** (`16.38 -> 15.61 tok/s`, io `35.8 -> 39.8 ms/tok`).
     Extra per-layer event sync + second encoder + second `down_accum` launch (+40/tok) and GPU/NVMe unified fabric
     contention cost more than the overlap saved. **Kept opt-in (`UNDERTOW_SPLIT_MOE=1`), OFF by default.**

3. **Decode-only Route Tail Skip (`--turbo 6`, opt-in Turbo Mode in `Undertow.app`):**
   - Studio MLX worst-case (100% miss) ablation proved `renorm=0` beats `renorm=1` by 2x KL (`rank >= 6, renorm=0`:
     `dPPL -0.20, KL 0.085` vs `renorm=1`: `dPPL +0.29, KL 0.173`). Real cache only skips missed tail ranks `>= 6`, and
     only during decode (`compute_logits && T <= 2`) so prefill KV/GDN states stay exact.
   - Fixed an IEEE-754 `NaN * 0.0f` hazard at `T=1` when a skipped expert fell back to a cold-format slot (`weights[k]==0`
     early-out in `moe_experts_gate_up_swiglu` and `moe_experts_down_accum`).
   - Result on M5 (`768` slots, `2.85 GiB`): Lite `15.88 -> 18.26 tok/s` (+15.0% decode-only; up to `24.03 tok/s` on RU).

4. **Hotness-Split + Hadamard-128 Cold Experts (`tools/repack_experts.py`, `expert_index.bin`):**
   - Studio MLX calibration on disjoint unseen EN+RU+Code text: top 35% hot experts per layer capture **76.4%** of unseen
     hits. Keeping 35% hot experts (and 100% of MTP experts) bit-exact Q4 (`1.69 MiB`) and rotating the 65% cold tail with
     normalized 128-wide Walsh-Hadamard (`H128`) + Q2 gate/up + Q3 down (`1.0625 MiB`, **-37.3% NVMe bytes/miss**) gave
     unseen `dPPL +0.111, KL 0.0694, top1 91.5%` and shrank `experts.bin` from `17.30 -> 13.24 GiB` (`-4.05 GiB`).
   - Metal kernels (`hadamard128_rotate`, `hadamard128_rotate_h_t1/tn`, `unpack_q2_16`, `unpack_q3_16`) add ~3 us/layer.
   - Result on M5 (`2.85 GiB`, 768 slots, exact routing): EN+Code `15.88 -> 18.59 tok/s` (+17.1%, io `38.0 -> 29.2 ms`),
     RU **`23.81 tok/s`**, Code **`20.10 tok/s`**.

5. **Speculation On/Off Governor (`drafts in {0, 1, 2, 3}` in `OnlineTuner`):**
   - Allows `OnlineTuner` to probe `drafts = 0` (`T=1`) when low draft acceptance makes MTP slower on SSD, keeping MTP KV
     cache synced via MoE-free `run_mtp(..., compute_draft=false)`.

**Combined winning stack on M5 (`<= 2.85 GiB` RAM, 0 swapouts, nominal thermal, verified clean EN/RU/Code text):**
- Start of day (`Full @ 256`, `2.84 GiB`): `12.55 tok/s` (io `47.2 ms/tok`).
- `Turbo bundle` (Lite res + Hotness-Split Hadamard-128, exact routing, `2.85 GiB`): **`18.59 tok/s` EN+Code / `23.81 tok/s` RU / `20.10 tok/s` Code** (+48% at same RAM).
- `Turbo bundle + Decode-Only Turbo6` (`2.85 GiB`): **`22.82 tok/s` EN+Code (+82%!) / `29.35 tok/s` RU / `19.79 tok/s` Code** (io `11.7-19.4 ms/tok`).
- Ultra-light `512` slots (`2.44 GiB` RAM, `Turbo bundle + Turbo6`): **`19.43 tok/s`** EN+Code.

Full research notes, external sources (`lxe/inference-optimization`), calibration tables, traps caught, and
reproduction commands live in `docs/low-ram-and-turbo-playbook.md`.

## D12. Undertow-DiT: Phase-aliased streaming Metal 3 + MTLIO engine for dense Flow-Matching DiTs (Stage 0 + Stage 1)

**Problem:** Frontier dense image generation and editing DiTs (`Ideogram-4.6-dev-fp8`: `9.3B` 34-layer single-stream DiT + `Qwen3-VL-8B` text encoder + `Flux2 KL VAE`, `16.7 GiB` packed) need `25-35 GiB` RAM in PyTorch/Diffusers, which cannot fit inside a `16 GiB` Apple Silicon laptop without swapping. Unlike MoE LLMs (decode is memory/NVMe-bound at batch 1), DiT denoising runs `1,024` to `5,248` tokens in parallel per step, making each layer compute-bound on GPU (`40-210 ms/layer`) - wide enough to completely hide `MTLIOCommandQueue` SSD streaming of the next layer (`252 MiB` FP8 in `~38-43 ms` at `6.3-6.9 GB/s`).

**Stage 0 Silicon Truth Probe (live Apple M5 `16 GiB`, `F_GLOBAL_NOCACHE`, `0.0 MiB` OS page cache verified via `mincore`):**
- `MPSGraph` native `BFloat16` GEMM: **`11.82 TFLOPS`** (`9.97 ms` for `[1040 x 12288 x 4608]`). (`MPSMatrixMultiplication` rejects `BFloat16`, so `MPSGraphExecutable` with cached shapes is required.)
- True 2-layer ping-pong overlap (`GPU layer L || MTLIO layer L+1`, 12 layers = `6 GiB`): **`+0.9%` IO overhead** for `512 MiB` @ `1K Edit (S=5248)`, **`+0.2%`** for `384 MiB` @ `1K T2I (S=4096)`, **`0.0%`** for `W4` @ `S=1024`, peak footprint **`1.847 GiB`**.

**Architecture implemented in Stage 1 (`engine/udit_engine.h`, `engine/udit_engine.mm`, `engine/udit_kernels.metal`, `tools/undertow_dit.mm`, `tools/pack_udit.py`):**
1. **Generalized `.udit` streaming format (`tools/pack_udit.py`):** Packs text encoder, DiT, and VAE into 4KB-aligned per-layer binaries (`dit_layers.bin`, `text_layers.bin`, `text_embed.bin`, `dit_io.bin`, `vae.bin`, `manifest.json`, `tokenizer.json`), dropping unused vision-tower tensors (`467` `visual.*` tensors in `Qwen3-VL-8B`) and streaming directly into `MTLIOCommandQueue` with `F_GLOBAL_NOCACHE`.
2. **3-Phase Phase-Aliased Arena:**
   - **Phase 1 (Text Encoder):** `pread` only prompt rows from `text_embed.bin`, streams 36 layers via 2-layer `MTLIO` ping-pong, taps the 13 configured activation layers interleaved `(L, D, 13)`, and frees all buffers (`0.84 GiB` peak).
   - **Phase 1.5 (Reference Image Encode, img2img):** Encodes PNG/JPG via `ImageIO` + strip-tiled Flux2 VAE Encoder, normalizes with exact 128-ch shift/scale, 4x4 patchifies, and frees VAE immediately.
   - **Phase 2 (Single-Stream DiT):** Projects static `h_text`/`h_ref` once and frees the `245 MiB` `llm_cond_proj` buffer before step 1; uses native Metal 3.1 `bfloat` kernels + cached `MPSGraph` `BFloat16` GEMM and `BFloat16` SDPA (`3x` faster than custom MSL `simdgroup_float8x8`, `194 ms` vs `545 ms` @ `S=5248`), 3D interleaved MRoPE (`mrope_section=(24,20,20)`, ref offset `65536`), and exact Acklam `ndtri` `LogitNormalSchedule` (`t: 0 -> 1`).
   - **Phase 3 (Flux2 KL VAE Decoder):** Strip-tiled `im2col + MPSMatrixMultiplication` Conv2d (`96 MiB` reusable scratch, `max_err < 9e-6`), 2-stage ResNet commits for high-res tensors (`>= 192 MiB`), and `MPSGraph` FP32 SDPA for `mid.attn_1` (cut `1024x1024` VAE decode from `12.36s -> 1.54s`, `8.0x` faster, and lowered `1024x1024` peak footprint by `1.0 GiB`).

**Root-cause bugs caught and fixed on real weights:**
- **Metal `-ffast-math` `tanh()` NaN hazard:** Default Metal fast-math evaluates `tanh(x)` for `|x| > ~44` as `Inf/Inf = NaN`. Layer 3 `adaln_modulation` produced `|x| ~ 80`, turning the entire first real render into a black image. Fixed in `engine/udit_kernels.metal` with `safe_tanh(x) = tanh(clamp(x, -20.0f, 20.0f))` and `safe_silu(x)`.
- **TaylorSeer vs native schedule reduction on distilled few-step DiTs:** Visual A/B on `512x512` (`seed=42`) showed naive 2nd-order velocity extrapolation (`--taylor`, 8/12 passes, `10.69s`) overshot across exponentially growing `LogitNormal` turbo `dt` intervals and ghosted typography. Rescaling the exact native `LogitNormalSchedule` directly to `--steps 8` (`11.41s`, `2.67 GiB`) delivered the same 8 DiT passes with razor-sharp typography and photorealism.

**Verified real-weight results (`Ideogram-4.6-dev-fp8`, `16.7 GiB` `.udit`, Mac Studio, `0` swapouts, `thermal=nominal`, visually inspected):**
- `512x512` T2I (exact 12 steps): **`15.54s`** (`33.5 ms/L`, `text=0.64s, dit=14.26s, vae=0.64s`), **`peak_fp = 2.904 GiB`**.
- `512x512` T2I (native 8 steps): **`11.41s`** (`35.3 ms/L`, `text=0.65s, dit=10.05s, vae=0.70s`), **`peak_fp = 2.666 GiB`**.
- `512x512` Img2Img Edit (exact 12 steps): **`17.12s`** (`text=0.57s, ref=0.45s, dit=15.45s, vae=0.64s`), **`peak_fp = 2.874 GiB`** (exact background, rock contour, and `UNDERTOW` typography preservation).
- `1024x1024` T2I (exact 12 steps): **`47.83s`** (`110.3 ms/L`, `text=0.65s, dit=45.64s, vae=1.54s`), DiT steady RAM `3.02-3.24 GiB`, peak during final upsample `4.907 GiB`.

## D13. Undertow-DiT Stage 2: Post-Mid-Attn Tiled VAE (< 3.5 GiB @ 1K), Cond-KV Freeze, 0-RAM Live Previews, and Native Image Studio

1. **Post-Mid-Attn Spatial Tiled VAE (`engine/udit_engine.mm`, `vae_crop_f32`):**
   - Naive VAE tiling splits `mid.attn_1`, causing color/exposure drift across tiles. Instead, Undertow-DiT runs `post_quant_conv -> conv_in -> mid.block_1 -> mid.attn_1 -> mid.block_2` **once globally** on the full latent (`512 x 128 x 128 = 32 MiB` @ `1024x1024`), then tiles ONLY the pure-convolutional upsample pyramid (`up.3..up.0 -> conv_out`) in `<= 72x72` latent tiles (`576x576` RGB) with `16`-latent-pixel (`128` RGB px) cosine-feathered overlap.
   - Result on `1024x1024`: peak RAM dropped **`5.914 GiB -> 4.907 GiB -> 3.359 GiB`** (`-2.55 GiB` total, **under `3.5 GiB`** even for `1024x1024` T2I and **`3.441 GiB`** for `1024x1024` Img2Img Edit!), `0` swapouts, `0` visible seams or tone shifts, `vae = 1.95-2.06s`.

2. **Generalized `Cond-KV Freeze` (`--freeze-cond N`, `dit_qkv_norm_mrope_offset`, `dit_kv_cache_io`):**
   - In single-stream DiTs (`Ideogram 4.6`, `Flux`), static conditioning tokens (`[h_text, h_ref]`) represent `20-30%` of the sequence during Img2Img editing (`1,070` of `5,166` tokens at `1024x1024`). Refreshing conditioning KV every `N` steps (`step % N == 0`) and caching `[H, cond_len, Dh]` per layer lets intermediate steps run all 6 giant GEMMs (`qkv`, `o`, `w1`, `w3`, `w2`) + 4 RMSNorms + SwiGLU + SDPA queries strictly on `num_img` tokens.
   - Verified A/B on real `1024x1024` Edit (8 steps, `seed=77`): step time dropped **`140.8 -> 111.4 ms/layer` (`-20.9%` per cached step)**, total wall time **`42.68s -> 36.67s`**, pixel fidelity **`PSNR = 36.38 dB`, `MAE = 2.95/255`** (visually indistinguishable). On Studio `512x512` Edit, NVMe bandwidth (`39 ms/layer`) is the floor so `Cond-KV Freeze` shines whenever GPU compute exceeds NVMe read (`1024x1024` on Studio, and both `512`/`1024` on M5).

3. **Zero-RAM `0.4 ms` True-Color Live Step Previews (`--live-preview`, `--json-events`) & Native `Undertow.app` Image Studio:**
   - Calibrated a `32 -> 3` Ridge-regression linear RGB projection matrix directly from real `Flux2 KL VAE` latents, projecting clean latent estimates `z + (1 - s) * v` after every DiT step in `~0.4 ms` with `0 MiB` extra RAM (eliminating the `+1.3 GiB` mid-loop VAE spike).
   - Built native SwiftUI **Image Studio** mode (`app/Sources/ImageStudioModel.swift`, `ImageStudioView.swift`, `ContentView.swift`, `build_app.py`) inside `/Applications/Undertow.app`: `Chat | Image` topbar switcher, drag-and-drop reference image editing, interactive Before/After split slider, live step preview + progress bar, and progressive-disclosure `DiT Inspector` with `?` `InfoTip` tooltips. Bundles `undertow_dit` + `udit_kernels.metal` directly inside `Undertow.app/Contents/Resources/`.

## D14. Generalized Remote Compute Node Protocol (`tools/undertowd.py`) & Adaptive SSE Streaming

**Problem:** Users often keep large `.udit` checkpoints on a desktop Mac (e.g. Mac Studio) while working from a laptop over LAN or Tailscale. Spawning ad-hoc `ssh`/`scp` commands from a GUI app is slow, fragile, cannot stream live step previews, and cannot cancel cleanly.

**Decision:** Built a zero-dependency HTTP/1.1 + Server-Sent Events (SSE) compute daemon (`tools/undertowd.py`) and native client inside `Undertow.app` (`ComputeNode` picker + `AddRemoteNodeSheet` with live latency/chip probe):
- **Live SSE step previews:** Streams `event: step` with inline `~8-17 KB` calibrated true-color preview PNGs after every DiT step.
- **Two-stage adaptive delivery:** `event: done` embeds a crisp `~100 KB` JPEG (`sips`, `~15 ms` encode) so finished images appear in `~1 s` even over slow Wi-Fi/Tailscale, while `Undertow.app` silently downloads and swaps in the full lossless PNG from `GET /v1/jobs/{id}/image?format=png` in the background.
- **Compressed ref uploads & instant cancel:** Reference images are resized to target resolution and JPEG-compressed (`~80 KB`) before upload; `POST /v1/jobs/{id}/cancel` terminates `undertow_dit` immediately.
- **macOS ATS trap fixed (`app/build_app.py`):** Including `NSAllowsLocalNetworking = true` alongside `NSAllowsArbitraryLoads = true` makes Apple ATS ignore `NSAllowsArbitraryLoads` and reject Tailscale `100.64.0.0/10` HTTP traffic (`-1022`). Keeping only `NSAllowsArbitraryLoads = true` enables seamless LAN + Tailscale + WireGuard operation.

Full `Undertow-DiT` silicon probes, ablations, traps, and reproduction commands live in `docs/dit-streaming-playbook.md`.

## D15. Undertow-DiT Hardening: Sliding 2-Layer Window (10.1 -> 2.04 GiB @ 1K on M5), Chunked Neural-Accelerator SDPA (2.93x SDPA), and Fused Metal 3.1 Kernels

**Problem:** Running `1024x1024`, 12 steps locally on a `16 GiB` Apple M5 laptop spiked `peak_fp` to `10.096 GiB`, triggered `619,506` macOS swapouts, and dragged layer time to `335-349 ms/layer` (`147.7s` total). On M5, a microbenchmark also revealed that Apple's built-in `MPSGraph scaledDotProductAttention` for `Dh=256, L=4123` fell back off the M5 Neural Accelerators (`133.2 ms` = `2.36 TFLOPS` vs `12.65 TFLOPS` for `MPSGraph` BF16 `matmul` - consuming `~41%` of every layer).

**Root causes and generalized fixes (`engine/udit_engine.mm`, `engine/udit_kernels.metal`, `app/Sources/ImageStudioView.swift`):**
1. **Sliding 2-layer in-flight window + per-layer/per-step `@autoreleasepool`:** Previously all 34 (DiT) or 36 (Text Encoder) `MPSCommandBuffer`s were committed in one burst per step without an inner `@autoreleasepool`. On a 10-core GPU, CPU encoding outran GPU execution, leaving up to 34-408 autoreleased `MPSCommandBuffer`s and their `MPSHeap`s alive simultaneously. Retiring `lay - 2` via `gpuRing[2]` + `ioRing[3]` matches the physical 2-slot ping-pong buffer count with zero GPU stall and immediate `MPSHeap` reclamation.
2. **Chunked Neural-Accelerator MatMul + FP16 Softmax SDPA (`BQ=512`):** Replacing built-in `MPSGraph SDPA` with `BQ=512` query-chunked BF16 `matrixMultiplication` (full Neural Accelerator throughput) + FP16 `softMax` (safe after QK-RMSNorm where `|q*k/sqrt(Dh)| << 65504`, half the DRAM bandwidth of FP32 and avoiding slow BF16 softmax) cut `Dh=256, L=4123` SDPA from **`133.19 ms -> 45.48 ms` (`2.93x` faster!) on Apple M5** and **`21.01 ms -> 16.89 ms` (`1.24x` faster!) on Apple M3 Ultra** (`mean_err = 0.000044`, `UDIT_BUILTIN_SDPA=1` opt-out).
3. **Zero-branch FP8 LUT transposed dequant + Fused Norm-Add-Norm + Vectorized kernels:**
   - 256-entry `constant float kFp8E4M3Lut[256]` + coalesced `32x32` tiled `dequant_fp8_to_bf16_transposed` writes `[K, N]` directly so `MPSGraph` GEMM skips `transposeTensor`.
   - Fused `rmsnorm_gated_add_and_norm_bf16` combines `attention_norm2` gated residual add and `ffn_norm1` modulated RMSNorm in one DRAM pass over `hBuf`; vectorized `bfloat4`/`float4` norms and `silu_mul_bf16`.
   - Vectorized `vae_groupnorm_f32` (channel-outer `float4`, zero `i / HW` divisions, `safe_silu` NaN guard, 512 threads/group) + cached `vae_mid_attn` executable + zero-copy `F_GLOBAL_NOCACHE` loader for `vae.bin` and `dit_io.bin` (eliminating `321 MiB` and `283 MiB` `NSData` double-copies).
4. **Rejected optimization (measured):** Hybrid FP16 `3x3` VAE convolutions (`UDIT_VAE_FP16=1`) were both slower on M3 Ultra (`2.21s` vs `1.84s` FP32 with vectorized GroupNorm) and introduced FP16 precision drift (`PSNR 38.14 dB, MaxDiff 190/255`). Pure FP32 VAE kept as default.
5. **Quality & GUI polish:** Accurate `kCGColorSpaceSRGB` PNG color profile, clean white alpha compositing on reference load (prevents dark halos on transparent cutouts), `std::isfinite` guard before RGB quantize, automatic multiple-of-32 dimension snap during editing so `--mask` never silently disables, and downsampled `ImageThumbnailCache` (`NSCache` + `CGImageSourceCreateThumbnailAtIndex`) in `Undertow.app`.

**Verified A/B results (`Ideogram-4.6-dev-fp8`, `1024x1024`, `0` swapouts, `thermal=nominal`, visually verified):**
- **Apple M5 (`16 GiB`, `1024x1024`):**
  - Peak RAM: **`10.096 GiB -> 2.038 GiB` (`5.0x` reduction!)**, flat `2.034 -> 2.036 -> 2.038 GiB` across steps, post-VAE `0.586 GiB`.
  - Swapouts: **`619,506 -> 0`**.
  - Layer speed: **`335-349 ms/layer -> 242.5-247.3 ms/layer`** (`11.97s -> 8.30s/step`, **`1.44x` faster**, zero approximation).
- **Apple M3 Ultra (`1024x1024`, 8 steps, `seed=77`):**
  - Wall time: **`32.67s -> 30.45s`** (`108.0 -> 99.1 ms/layer`, sub-100ms @ 1K!).
  - Peak RAM: **`3.288 GiB -> 2.690 GiB`** (DiT steady `2.344 GiB`).
  - Quality: `MAE = 1.54/255` vs baseline, razor-sharp typography and brushed-metal texture.





## D16. Undertow-Loop Stage 2: exact self-speculative loop, measured draft choice, lazy KV

Context. Looped transformers re-run the same layer stack R times per token (Ouro-1.4B: 24 layers x 4, Nanbeige4.3-3B:
22 x 2). Neon's Stage 2 (Antigravity, 2026-12-10) drafted tokens with loop r=0 and verified them with loops 1..R-1
in one batch, plus n-gram drafts copied from the context ("BurstEdit"). His last edit (an auto draft width from a
weight-bytes cost model) did not compile; it was finished here.

Measured on the M5 (16 GB, desktop load, single spot runs, so +-10% noise between runs), `tools/loop_eval.py`:
five operational tasks with structural checks (JSON values, the number 40, code that passes tests, a tool call,
a Russian reply), non-thinking mode for Nanbeige, and a token-parity check of every mode against plain decode.

1. Parity is now exact and checked. The batched verify kernel is new (`q4_g32_gemm_rows4`): every (row, token) runs
   the T=1 kernel's arithmetic in the same order, so verify logits equal decode logits bit for bit. All modes on
   both models produced text identical to plain decode on every task. Neon's batched kernel was ~10-15% faster at
   T=4..8 (0.30 vs 0.36 ms on a 16384x2048 Q4 matrix) but not bit-exact; it was removed. Both are ALU/L1-bound:
   each token re-reads its input vector per weight group, so T=4 costs 1.7x and T=8 3.4x a T=1 GEMV instead of ~1x.
   Hoisting the 4-bit unpack out of the token loop did not help (measured). The real fix is simdgroup-matrix tiles.
2. Draft width is chosen from measurements (`KSel` in `uloop_engine.mm`): wall time of a plain step, of one r=0 draft
   pass, of a verify at each width and of an all-loop batch for context drafts (passes are synchronous, so wall time
   is the cost), and acceptance per draft position for each draft source (decayed counts). It picks the width with
   the lowest ms per expected token, including "no draft". Probes are width 2 with doubling back-off when they
   lose. Rejected: Neon's model (lm_head bytes / loop bytes, 5% batch penalty, one acceptance rate) because it priced
   a batched verify as nearly free while the kernel makes it 1.7-3.4x; and fixed 32-step full-width probes, which
   cost Nanbeige ~15% on text where drafting never wins.
   Results, decode tok/s, plain -> auto: Ouro math 22.8 -> 30.1, code 26.6 -> 33.9, ru_json 21.4 -> 29.1 (+27-37%);
   Nanbeige code 19.6 -> 36.0 (+84%, context drafts accepted 90%), math 19.0 -> 19.0-19.3 (drafting declined),
   json/tool/reply within run noise of plain. Nanbeige 5/5 tasks pass in every mode.
   Physics for Nanbeige: a r=0 draft pass costs 28-30 ms against 53.5 ms for a plain step (two loops plus a 166K
   vocabulary head), so a model draft pays only above ~53% acceptance; it measured 33-78%.
3. KV cache on lazily committed memory. KV was a Private Metal buffer sized for max_seq (4096), committed in full:
   Ouro (96 effective layers, MHA, 786 KB per token) held 3.85 GiB for a 300-token chat with 0.81 GiB of weights.
   Now anonymous mmap wrapped zero-copy: pages cost RAM only once written. Ouro 3.85 -> 0.85 GiB, Nanbeige 2.26 GiB.
   Same kernels, same outputs.

Later list: simdgroup-matrix batched GEMM (verify near-flat in T would raise Ouro to an estimated ~1.6x of plain);
truncated draft vocabulary head (Nanbeige's head is ~15% of a draft pass); 8-bit / Hadamard KV for long contexts
(Ouro 4K tokens = 3.1 GB); Ouro's native exit gate and LoopCD only with the task eval as the judge.

## D17. Undertow-Omni Stage 1: one bare-metal engine for Qwen3-Omni-30B-A3B speech-to-speech, checked node by node

Problem. Stage 0 (Neon, Antigravity, 2026-12-10) left four standalone Metal prototypes (AuT encoder, Talker, CodePredictor,
Code2Wav), a stdlib packer and a 19.2 GiB `.uomni` bundle on the Studio, but no Thinker and no path from a question WAV
to an answer WAV. Stage 1 builds that path inside undertow and checks every node against the MLX implementation the
bundle was packed from (`mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit`, mlx_vlm 0.8.1).

What was built. `engine/uomni_engine.{h,mm}` (plain C++ API, pimpl), `engine/uomni_kernels.metal` (the four prototype
kernel files merged, shared helpers deduplicated), `tools/undertow_omni.mm` (`make out/undertow_omni`),
`tools/pack_uomni.py` (the packer that produced the bundle, unchanged), `tools/uomni_ref_dump.py` (MLX reference for every
node). The Stage 0 Talker becomes a generic MoE decoder parameterized from `config.json` and serves both the Thinker
(48L, d 2048, 32Q/4KV, top-8, no shared expert, Q4 lm_head 152064) and the Talker (20L, 16Q/2KV, top-6, shared expert).
Thinker embeddings are one 1152 B `pread` per token from the row-interleaved table. The Thinker -> Talker glue follows
`Model.generate_stream` exactly (user audio rows through `hidden_projection` of the layer-24 hidden, text rows through
`text_projection`, the 9-row assistant prefix of text track + codec track, trailing text one row per frame, then
`tts_pad`). The shared tokenizer (`q4mob_tokenizer`) gained `load_hf_json`: vocab ranks, added tokens and the Split regex
are read from `tokenizer.json`, so it serves Qwen2/3 byte-level BPE as well as Qwen4 tiktoken.

Bugs fixed on the way. Two kernels (`tk_qknorm_rope_kv`, `cp_qknorm_rope_kv`) let thread 0 overwrite `sh[0]` before the
other simdgroups had read the RMS sum: a barrier was added. The prototypes compiled with different math modes; the merged
library uses IEEE (`MTLMathModeSafe`) and every node was re-measured with it.

Parity (Studio M3 Ultra, all experts cacheable, EN question 3.0 s / RU question 3.8 s; MLX computes in BF16, we in FP32):

| node | EN | RU |
|---|---|---|
| mel 128 vs HF processor | cos 1.000000 | 1.000000 |
| AuT 32L output | cos 0.999999 | 0.999999 |
| prompt token ids | identical (71) | identical (82) |
| Thinker next token, teacher-forced | 36/36 | 75/77 (both misses: MLX top1-top2 margin 0.375, a BF16 near-tie) |
| Talker prefill / trailing text | cos 0.999997 / 0.999996 | 0.999997 / 0.999996 |
| Talker c0, teacher-forced | 599/601 | 600/601 |
| CodePredictor c1..c15, teacher-forced | 98.1% | 99.0% |
| Code2Wav, MLX codes | cos 0.99975 | 0.99994 |
| free greedy run, text | identical (107/107 tokens) | identical for 147 of 159 tokens, then a different correct sentence |

Finding: greedy Talker decoding is broken, in MLX and here. With temperature 0 the Talker never emits codec EOS: the EN
answer speaks ~9 s and then repeats the silence code 1316 to the 600-frame cap; the RU answer speaks ~1 s and falls into
a repeated code (175) and then silence. The Stage 0 reference WAVs were produced this way (capped at 220 frames): an ASR
pass over the Stage 0 RU answer returns only "Привет". The official `generate()` samples the Talker (temperature 0.9,
top-k 50, top-p 1.0, repetition penalty 1.05, the last 1024 codec ids suppressed except EOS; values read from the
bundle's `generation_config.json`) and the CodePredictor (top-k 50, top-p 0.8). With that decoding (seed 1) the engine
stops by itself: EN 136 frames = 10.9 s, RU 328 frames = 26.2 s. Automated check: Qwen3-Omni in MLX transcribes our
answers; EN transcript equals the Thinker text word for word, RU equals it plus a trailing "Вот так.". Greedy stays
available (`--greedy`) because it is the only deterministic mode to compare against MLX.

Speed and memory, measured, not yet optimized (one sync per layer for the router, token-by-token prefill, no prefetch):
Studio with every expert cacheable: Thinker 20-28 tok/s decode, Talker 18-24 ms + CodePredictor 10-14 ms per 80 ms
frame (2.2-2.4x realtime), AuT 70-170 ms, Code2Wav 0.2-0.7 s for the whole answer. Laptop-sized caches on the Studio
(768 Thinker slots, 256 Talker slots, cold): peak footprint 6.07 GiB, Thinker 5.4 tok/s at 46.6% hits, prefill
207 ms/token, Talker 33 ms + CP 14 ms per frame (1.6x realtime). The 6.07 GiB is resident AuT 1.2 GiB (never released in
Stage 1), Thinker pool 1.9 GiB, FP32 KV for 2048 positions 0.46 GiB, resident Thinker/Talker/Code2Wav 1.2 GiB, Talker
pool and scratch. Not measured on the M5 yet (the bundle is only on the Studio).

Rejected. Compiling four Metal libraries side by side (kept the prototypes untouched but duplicates helpers and PSO setup;
one library costs one compile). Reusing the Qwen4 tiktoken loader as is (different vocabulary). Greedy Talker as the
default (loops, measured above). Making the Q8 CodePredictor the default now: the claimed 95% c1 agreement has no result
file behind it, and the Stage 0 Talker run measured Q4 at 3.3% c0 / log-STFT cos 0.87; it waits for a measured A/B.

Later list (Stage 2): release AuT after encoding and phase the Talker (target < 3.5 GiB duplex, < 2.6 GiB phased);
FP16 or lazily committed KV; batched Thinker prefill; L -> L+1 expert prefetch with per-slot GPU fences once the
per-layer sync is gone; memory governor; CodePredictor sampling on the GPU (now one sync per codebook); M5 measurements.

## D17. Undertow-Loop Stage 3: split-K verify, split attention, GPU-resident drafts, load-time kernel tuning

Context. After D16 the self-speculative loop was exact but its batched verify cost 1.7-3.4x a T=1 step on the M5,
so drafting paid only modestly. Stage 3 was developed on the Mac Studio (M3 Ultra, 800 GB/s, models packed there
from the same HuggingFace sources with the same packer; weights.bin md5-identical to the M5 bundles) and then
confirmed on the M5. Every number is a single spot run; the M5 runs had other sessions and 4-7 GB of swap in use.

1. Split-K simdgroup-matrix GEMM for batched passes (`uloop_q4_g32_gemm_mma_sk`). A first MMA kernel (one
   simdgroup walks the whole input for 32 rows) was 7-11x a T=1 GEMV on the Ultra for in_dim 5632-10752: on fast
   hardware the serial k chain dominates. Split-K gives each of 8 simdgroups an eighth of the input and sums the 8
   partial tiles: T=8 costs 1.05-2.25x a T=1 GEMV on the Ultra (bit-exact kernel 2.5-7.4x) and 0.9-1.7x on the M5.
   Rejected (measured): a 4 KB staging tile (lower occupancy), half-precision staging (slower, rel. error 0.5),
   16/32-token tiles (register spill, 25x slower), 8-row narrow MMA (dominated by split-K everywhere).
2. The batched kernel is chosen per matrix shape and width (2, 3-4, 5-8) by timing the candidates at load with GPU
   timestamps (`tune_batched`, 120-210 ms). The winners differ by machine: the M5 picks the unsplit 32-row MMA for
   some vocabulary heads, the Ultra split-K; width 2 goes to the bit-exact kernel on both. Fast mode matches plain
   decode to float rounding (max rel. 1.5e-3 per matmul); on every task run both models produced the same text as
   plain decode anyway. `--exact` keeps the bit-exact kernel everywhere.
3. Attention splits positions across 8/16/32 simdgroups per head with an online-softmax merge
   (`gqa_attn_d128_split`), replacing a kernel that walked every position in one dependent chain. Ouro on the Ultra
   at a 3.6K context: decode 5.2 -> 53 tok/s, prefill 77 -> 385 tok/s. The simdgroup count is tuned at load for
   short and long contexts (`tune_attn`); the KV range it reads is filled first, because untouched lazy pages map
   one shared zero page and made long contexts look free. The split depends only on position, never on T, so
   T=1 and batched passes agree.
4. GPU-resident draft chain: the embedding file is mapped read-only and wrapped as a Metal buffer (file-backed, not
   app memory); argmax writes drafted ids to a buffer that the next pass gathers from, and the verify is committed
   right behind the drafts. One CPU wait per step instead of K+1; Ouro on the Ultra +20-27% on JSON and code.
5. Selector (KSel) fixes: acceptance uses an optimistic prior worth 2 observations (a single early miss used to
   zero p(j), lock plain decode and back probes off to 512 steps; probe gap now capped at 128); auto width up to 8
   (on the Ultra a verify costs the same at width 2..8); measurements persist between requests in
   ~/.cache/undertow/ksel-<model>-<L>x<R>-<mode>.txt so short answers start from known costs.
6. Smaller items: one concurrent compute encoder per command buffer with explicit barriers (q/k/v and gate/up
   overlap); fused T=1 kernels for gate+up+SiLU and Q+K+V (bit-identical, no measurable gain on either machine,
   kept because they cut 4 dispatches per layer); a prompt longer than the context window is now refused (a
   5341-token prompt at max_seq 4096 silently wrote past the KV buffer).
   Rejected: weight pinning (residency set + mlock) gave nothing, the 16-58 ms variance came from GPU contention;
   drafting with only the first d layers of loop 0 (verify finishing the loop exactly) collapsed acceptance to
   ~0% already at 18 of 24 layers on Ouro, the head reads only a finished loop.

Results, tok/s, plain -> auto (fast mode), same build:
  Mac Studio: Ouro math 73 -> 126-131, ru_json 77 -> 121-150, code 66 -> 100-105; Nanbeige code 103 -> 269-318,
  ru_json 104 -> 119-123, math/reply/tool within -10..+5%; prefill Ouro ~480-510 tok/s.
  M5: Nanbeige code 18.4 -> 68.0, Ouro math 27.2 -> 45.8, ru_json 26.1 -> 54.7. Stage 2 build vs this build on the
  M5: short prompt prefill 51 -> 205 tok/s and plain decode 28 -> 35; 1.8K context decode 9.1 -> 21.2, prefill 57 -> 94.
  Nanbeige passes 5/5 tasks in every mode on both machines.

Where the time goes now (Ultra, Ouro, plain step 11.4 ms vs 3.8 ms memory floor): ~10 dependent stages per layer at
~10 us each. Later list: fold RMSNorm and residual adds into the neighbouring matmuls (10 -> 6-8 stages); draft and
verify overlap on the GPU; 8-bit KV for long contexts on the M5; a drafting policy for prose on Nanbeige (its r=0
draft costs half a step, context drafts pay only on code/JSON).

## D18. Undertow-Loop Stage 4: fewer stages per layer, conversation KV reuse, the engine in Undertow.app

Context. After D17 a plain Ouro step on the M3 Ultra took 11.4 ms of GPU time against a 3.8 ms memory floor and
was bound by the chain of dependent dispatches (10 per layer, 96 layer passes per token). Measured by skipping one
kind of stage at a time (timing only, wrong text): matmuls 7.6 ms, residual adds and norms 1.4 ms, attention 0.9 ms
of 9.9. The Nanbeige/Ouro engine was CLI-only; the app ran only the MoE engine.

1. Residual add fused with the norms around it (`uloop_add_norm_f32`): h += x or h += rmsnorm(x) (sandwich), then
   the loop-final norm and the next block's input norm, in one stage. All norms share one reduction helper
   (`tg_inv_rms`) with the old thread layout and order, so the fused kernel gives the same bits.
2. RoPE and the KV write folded into attention for T <= 16 (`gqa_attn_rope_d128`): Q and the new keys are rotated in
   registers (dims d and d+64 live in lanes l and l^16), new positions are read from the projection buffers, and
   one query head per KV group writes the token's K/V for later steps. Same rope helpers as the separate kernel.
   Prefill chunks above 16 keep the two-kernel path.
   Result: 10 -> 7 stages per layer. Generated text identical to the Stage 3 build on both models (80-200 tokens,
   M5 and Ultra); the 5-task eval keeps parity in auto and exact modes. GPU ms per plain token: Ultra Ouro
   11.4 -> 9.5, Nanbeige -> 8.6; M5 Ouro 35.9 -> 32.5, Nanbeige 34.7 -> 34.4 (M5 Nanbeige is at ~124 GB/s, near its
   bandwidth). Ultra plain decode Ouro 84 -> 92-96 tok/s.
   Rejected (measured): T=1 GEMV layouts with 1/2/4/8 rows per simdgroup and 2-16 simdgroups (bit-identical
   variants; the current 2x4 is best or within noise on both machines); prefetching the next layer's weights
   into the system cache (small matrices cost ~7-10 us hot or cold, the floor is the dispatch chain, not DRAM).
   Next lever on fast GPUs is a persistent multi-layer kernel with grid barriers; on the M5 the step is near
   bandwidth, so speed there comes from tokens per pass.
3. Selector memory between requests keeps only costs (plain step, draft pass, verify widths). Carrying acceptance
   and the probe schedule made an exact-mode code task after prose never draft (127 -> 106 tok/s); with costs only,
   Nanbeige exact code 139 tok/s on the Ultra.
4. Conversation KV reuse: the engine keeps the token ids whose KV is valid in every loop slot (the first pos fed
   tokens) and the next call prefills only after the common prefix. History turns are rendered the way a
   no-thinking answer was generated, so the previous answer is reused too. A caller stop keeps only the prompt
   (the stop can land inside a verify step). Checked: turn 2 with reuse equals turn 2 on a fresh engine (Ouro and
   Nanbeige, 83/109 and 111/133 tokens reused), and a turn after a stop equals the fresh engine too.
   No reuse after early exit (later loop slots are not written).
5. App: loop bundles (manifest format uloop-v1) are discovered next to the MoE bundles, loaded through new bridge
   calls (`utow_loop_*`), generate with streaming and Stop, and show tokens per pass, draft acceptance, prefill
   speed and reused context in the inspector. Generation is serialized per engine: after Stop the old call returns
   at its next token and a new send waits for it (an immediate send after Stop used to run two generations on one
   engine). Verified by driving the real view model headless: load, two turns (turn 2 reused 52-53 tokens), Stop
   and an immediate next message, on both models.

Later list: prefill chunks above 8 (prompt reading is 200 tok/s on the M5, a 3K-token attachment takes ~15 s);
drop the oldest turns when a chat outgrows the context window (now a clear error); an OpenAI-style endpoint in
undertowd; a persistent multi-layer kernel for the Ultra.

## D19. Undertow-Omni Stages 2-5: faster than MLX on the Studio, a laptop memory budget, voice mode in Undertow.app

Goal (Nikita, 2026-12-10, plan https://claude.ai/artifact/PYnkb5afhKJfAXK3L1BMGq): Stage 2 remove the stops (decode
80+ tok/s, audio frame <= 10 ms, prefill <= 2 ms/token, faster than MLX); Stage 3 live stream, first audio <= 0.5 s;
Stage 4 laptop budget on the Studio (<= 3.5 GiB, Thinker 15+ tok/s, voice faster than realtime); Stage 5 voice mode in
the app, computed on the Studio through the same node as the images. Everything measured on the Studio M3 Ultra, whose
GPU is shared with other services (~95% utilisation from them), so every speed figure is the best of `--repeat` runs.
MLX baseline (`tools/uomni_mlx_bench.py`, mlx-community 4-bit, same questions): EN prefill 1.67 ms/token, decode
80 tok/s, frame 32.2 ms; long question (14 s) prefill 0.95 ms/token, decode 66 tok/s, frame 39.6 ms.

What changed and why (each measured on EN/RU/long before it stayed):
- Residency set. Repeated runs slowed prefill from 2.3 to 5.3 ms/token: Metal evicts residency of buffers no recent
  command buffer named, and the first command buffer that names them pays to restore it. One `MTLResidencySet` holding
  every weight and pool buffer, attached to every queue, makes it stable at ~1.95 ms/token.
- Per-stage command queues (Thinker, Talker+CodePredictor, Code2Wav). A wait on one stage no longer includes another
  stage's work, so the Talker frame runs concurrently with Thinker decode and the timings are attributable.
- Pipelined frame loop: frame f+1 is encoded on the CPU while frame f runs on the GPU. Before it the frame wall time was
  GPU time plus ~3 ms of encoding.
- Decode attention: q/k norm, RoPE, KV write and attention fused into one kernel (`tk_rope_attn`).
- CodePredictor: fused rmsnorm+qkv / gate+up+silu kernels reading straight from device memory (the first version staged
  x in threadgroup memory and capped occupancy: 7.9 -> 5.3 ms per frame), then Q8 weights packed at load from BF16
  (`cp_q8`, default on): teacher-forced c1..c15 agreement 96.11% vs 98.14% for BF16, ASR transcripts unchanged; the
  sampled pick and the next embedding are fused into `tk_pick_token`.
- File-backed slabs (`map_cold`, default on): the audio encoder, Talker and Code2Wav weights are mmap'ed and wrapped
  with `newBufferWithBytesNoCopy`, so they count as reclaimable file cache, not as process footprint. They stay out of
  the residency set; `mincore` reports how much of them is in RAM.
- Decode tail skip (`--tail-skip N`, default off): a missed expert of router rank >= N is not read, its weight is set to
  0 without renormalising (the router weights of the kept experts are unchanged). Only for the laptop budget.
- Serve mode (`undertow_omni --serve`): the model stays loaded, one JSON request per stdin line, events (`text`, 24 kHz
  int16 `audio` chunks, `done` with timings) as `@@UOMNI` stdout lines. `speech_to_speech` gained a text sink that gets
  the answer text as soon as the Thinker finishes.
- undertowd `POST /v1/voice/chat` (`--omni-bin/--omni-bundle/--omni-args/--omni-idle-sec`): one warm serve process,
  started on the first voice request and stopped after 10 idle minutes, one answer at a time; SSE events job, status,
  text, audio, done, error. `/v1/health` reports `capabilities.voice`. The upload's container is detected from its
  magic bytes (WAV, m4a, CAF, AIFF, FLAC, MP3).
- Undertow.app Voice mode (`app/Sources/VoiceChat.swift`): a third workspace next to Chat and Image. The mic records
  16 kHz mono AAC, the answer chunks are scheduled on an `AVAudioPlayerNode` as they arrive, the voice node is the first
  connected remote Mac whose health reports voice, one kept-alive URLSession. AAC instead of WAV because the laptop
  reaches the Studio over Tailscale at 141-220 ms RTT: the 130 KB base64 WAV upload alone took several round trips
  (first sound in the app 1.65 s warm with WAV, 1.31 s with AAC, server-side first audio 0.35-0.65 s of that).

Results, full config (6144 Thinker / 2560 Talker slots):

| metric | ours | MLX | target |
|---|---|---|---|
| prefill, EN question | 1.87-1.92 ms/token | 1.67 | <= 2 |
| prefill, long question | 0.87 ms/token | 0.95 | |
| Thinker decode | 113-119 tok/s alone, ~97 with frames running, 80.5 on the long answer | 80 / 66 | 80+ |
| audio frame (critical path) | 5.8-6.4 ms | 32.2 / 39.6 | <= 10 |
| first audio | 0.32-0.36 s EN/RU, 0.44-0.55 s long | | <= 0.5 |
| whole answer | 6.8-7.1x realtime (113 s of audio in 18 s) | | |

Quality: free greedy text identical to MLX (107/107 tokens), Code2Wav cos 0.99975, ASR (Qwen3-Omni in MLX) transcribes
the EN and RU answers word for word as the Thinker text.

Laptop budget on the Studio (512/256 slots, tail skip 6, max-seq 1024): peak footprint 3468 MiB (target 3.5 GiB met)
plus 1.79 GiB of file-backed weights the OS can drop; frames 32 ms, faster than realtime in steady state. Not met:
Thinker 7.0 tok/s (target 15) and first audio ~3.9 s, because exact prefill reads nearly every expert (30 ms/token).
Measured on the way: 768 slots 8.3 tok/s at 4.07 GiB, 640 slots 7.7 tok/s at 3.75 GiB. Physics for the M5 (estimate):
111 GB/s memory, 6.4-7.0 GB/s SSD, an all-hit ceiling of ~67 tok/s at 1.65 GB read per token; the gap is SSD misses.

Rejected, measured:
- Fused Q4 multi-matvec for decode (q/k/v in one kernel, router+shared expert in one): slower than separate kernels in
  every variant of the UOMNI_FUSE ablation; separate kernels keep more threadgroups in flight. Reverted.
- Replacing MPS GEMM in the audio encoder and Code2Wav with our own kernel to save memory: the +479 MiB after the audio
  encoder turned out to be the fixed cost of the first GPU dispatch in any process (~320 MiB on the M3 Ultra, isolated
  test) plus temporaries, not MPS (MPS adds ~350 MiB only when used, and our kernel was slower). Reverted.
- Splitting each expert read into several smaller IO requests to overlap them: worse than one read per expert. Reverted.

Fix after the first live use (2026-12-10). In the app a 2.7 s Russian mic question got a Ukrainian answer that looped
("відтворити аудіо, відтворити відео, ...") until the 400-token cap. Two root causes, both departures from the model
card: the Thinker decoded greedily (the card samples, temperature 0.6, top-p 0.95, top-k 20; MLX also defaults to
greedy, which is why parity never showed it), and voice chat ran with our short invented system prompt instead of the
card's prompt for spoken interaction (short replies, no symbols, "communicate in the same language strictly as the
user"). Now the Thinker samples with the card's values (`--greedy` keeps argmax for parity), serve mode uses the card's
voice prompt (`kVoiceSystemPrompt`; the CLI keeps the short prompt the parity references were dumped with), and the
system turn's KV is reused across questions, because the longer prompt (313 tokens) had pushed first audio from 0.35 to
0.57-0.78 s. Reuse is exact (identical answers with and without it at the same seed). Spot test, `say` questions as
AAC: "Кто ты?" -> "Я Qwen-Omni, голосовой помощник, созданный Alibaba. Чем могу помочь?", "Привет, бро! Как дела?" ->
a short Russian reply asking back, "Расскажи коротко, чем ты можешь мне помочь" -> two Russian sentences, EN sky ->
two English sentences; first audio 0.33-0.36 s back to back. Open: between different questions in serve mode the audio
encoder sometimes takes ~350 ms instead of 60 (first audio 0.6 s); identical repeats stay at 0.285 s. Narrowed down
(2026-12-10): it is the first GPU job after ~10 s without our work, not the audio length (8 mixed questions back to
back: encoder 44-70 ms each). A warm-up job (the encoder on 0.5 s of silence) right before the question takes 350-500 ms
and the question after it is fast again (encoder 53-63 ms, first audio 0.32-0.35 s). Not residency: an explicit
`requestResidency` at question start changes nothing (343-393 ms). Not GPU power state either: other services keep the
Studio GPU at ~95%. Next suspects: the encoder allocates its ~10 intermediate buffers fresh on every call (outside the
residency set), and MPS scratch. Cheap product fix if the cause stays unknown: the app asks the node to warm up when
the mic starts, the warm-up runs while the user is still talking.

Later list: Thinker 15 tok/s at the laptop budget (prefetch next-layer experts across layers, Hadamard Q2/Q3 cold experts
for -37% bytes, warm-start hot-expert profile, hotness-aware eviction); first audio on the laptop budget (approximate
prefill); voice in undertowd on the main port 7842 (the test node runs on 7843); voice on the laptop's own engine in the
app; conversation memory across voice turns; a push-to-talk hotkey outside the app.

## D20. Undertow-Loop: wide prefill chunks, chats that outgrow the window

Problem. After D18 the app read a prompt at ~200 tok/s on the M5 for short prompts and 73 tok/s for a 2.8K-token
one (Ouro), so a pasted document took 40 s before the first word. Two causes, measured separately: prefill went
in chunks of 8 tokens, so every weight was read and unpacked once per 8 prompt tokens, and attention ran one
threadgroup per prompt token, so each prompt token re-read the whole context (quadratic K/V traffic).

1. `uloop_q4_g32_gemm_pf` for chunks above 8 tokens: a threadgroup owns 32 rows x 32 tokens, its 128 threads
   unpack one Q4 group of the 32 rows into threadgroup memory once and 4 simdgroups run 8 tokens each through it.
   Token blocks are the fastest grid axis so blocks sharing a row range run together and share it in cache.
2. `uloop_gqa_attn_prefill_q8`: 8 query tokens per threadgroup, so each K/V row read from the cache serves 8 queries;
   4 simdgroups split positions with an online softmax and merge at the end, causal mask per query.
3. Prefill chunk 128 by default (`ULOOP_PREFILL_CHUNK`, 8-256); activation buffers sized to it, logits and drafts
   stay at the 8-token verify width.

Measured, M5 (Ouro 2811-token prompt): chunk 8 73 tok/s; chunk 64 with only the GEMM 103; with the attention kernel
191; chunk 128 217 (x3.0). Ouro 1821 tokens 98 -> 239 tok/s; Nanbeige 1346 tokens 121 -> 179 tok/s. Short prompt
(52 tokens) 170 -> 229 tok/s. On the M3 Ultra prefill was already compute-bound (Ouro 391 -> 410, Nanbeige 513 ->
513). Chunk 32 gave 180, 64 gave 209, 128 gave 217 on M5. Generated text identical to the chunk-8 path on both models
(120-token answers, M5); Ultra eval keeps parity in auto and exact modes (Nanbeige code exact 127 tok/s).

4. Long chats: when a chat plus the reply budget no longer fits the context window, the bridge drops the oldest
   whole turns (a user turn and what follows it) down to half the window at once, so the cached conversation is
   re-read only at that moment and the next turns reuse it again. Checked: a 2781-token history in a 1024 window
   answers with a 32-token prompt instead of an error. A single message larger than the window still returns a
   clear error.

## D21. Undertow-Loop: quantized KV cache (--kv-quant), and what the KV really costs

Problem. Ouro-1.4B keeps 96 KV slots (24 layers x 4 loops, MHA, 16 heads x 128): fp16 KV is 786 KB per token,
3.0 GiB at a 4K context, more than three times its 0.81 GiB of weights. Goal: a 4K Ouro context that fits a phone.

1. The real cost was hidden. `peak_fp` (task phys_footprint) does not include the KV: the KV is anonymous memory
   wrapped zero-copy as a Metal buffer, and that wrapping wires every page at load. Measured on the M3 Ultra: the
   KV region shows as 3.0G of "shared memory" with 144K resident in vmmap, mincore reports all of it resident at
   a 23-token prompt (3.000 GiB at max_seq 4096, 12.000 GiB at 16384, with and without the residency set), and the
   system's wired memory grows by 4.2 GiB (max_seq 4096) and 13.2 GiB (16384) while the process runs. So D16's
   "lazy KV, 3.85 -> 0.85 GiB" was an accounting effect: the KV always costs max_seq in full. The DONE line now
   prints `kv_res` (mincore over the KV buffers); real RAM is peak_fp + kv_res.
2. KV rows in five formats, one kernel set per mode, chosen at load (`--kv-quant`, `load_bundle(..., kv_quant)`):
   fp16; q8 and q4 (symmetric, one half scale per 32 dims, round to nearest); q8h and q4h, the same after an
   orthonormal 128-point Walsh-Hadamard rotation of Q, K and V (Q and K rotated alike keep every score; V is stored
   rotated and the attention output rotated back). The rotation runs in registers (2 in-lane stages + 5 shuffles).
   Scales sit in a plane after each slot's data rows: inline scales made a q8 row 136 bytes, straddling cache lines,
   and q8 decode at 3.9K ran 29.5 tok/s against fp16's 38.9; split planes 41.9 vs 45.8 (single runs).
   A new token's own K/V is rounded in registers exactly as the cache will hold it, so a T=1 step, a batched verify
   and later steps read the same values: in --exact mode q8 text equals plain decode at widths 2/4/8.
   One kernel template covers all modes, including fp16 (same arithmetic as before); the unused non-RoPE split
   attention kernels were removed, and the wide-prefill RoPE/KV writer is one simdgroup per (token, head).
3. Run-to-run text changes came from the attention tune, not from the KV: the simdgroup count (16 vs 32) timed
   within noise on the Ultra and flipped between identical runs (1 of 6 runs), which changes the summation order;
   quantized KV turns such near-ties into different tokens more often. The pick is now measured once per machine,
   model, KV mode and max_seq and kept in ~/.cache/undertow/attn-*.txt (ULOOP_NO_PERSIST skips it).
4. `tools/loop_eval.py`: `--extra` passes CLI flags to every run; `long_fact` and `long_record` put a ~3.2K-token
   shipping log (85 records) in front of a question about one line in its middle. 150 records made a 5.7K prompt
   that the 4K window refused.

Measured, M3 Ultra (Mac Studio), single runs, another session's voice engine sharing the GPU:
  KV at max_seq 4096: Ouro fp16 3.00 GiB, q8/q8h 1.59, q4/q4h 0.84; Nanbeige fp16 0.69, q8h 0.37, q4h 0.19.
  Ouro real RAM at 4K: fp16 1.14 + 3.00 = 4.14 GiB, q8h 2.74, q4h 1.99. On the Ultra phys_footprint alone is 1.14 GiB
  (0.85 on the M5 in D16; the M5 was not used for this stage), so q4h lands near 1.7 GiB there, not measured.
  Quality, 7 tasks (5 short + 2 long), text compared with fp16:
    Nanbeige: 7/7 pass in every mode; text identical to fp16 on 7/7 (q8h), 6/7 (q8), 5/7 (q4, q4h).
    Ouro: fp16 4/7 (math, code, long_record fail in fp16 too: it reasons past the 160-token budget); q8h 4/7, q4 4/7,
    q4h 4/7, q8 3/7 (reply); text identical to fp16 on 4/7 (q8h), 5/7 (q8), 0/7 (q4, q4h; first divergence at
    0-300 characters). Ouro passes long_fact (a code in the middle of 3.3K tokens) in every mode.
  Speed: on the Ultra attention is not bandwidth-bound and decode is the same in every mode within noise (Ouro short
  83-84 tok/s, 3.2K context ~60; Nanbeige 96-98 short, 3.1K context 57-72). The 2-3.5x smaller KV reads matter on
  bandwidth-bound GPUs (M5, iPhone), not measured here.

Decision: q8h is the default (Nanbeige text unchanged on every task, Ouro pass rate unchanged, KV -47%); q4h is the
mode for tight memory (KV -72%, same pass rates, Ouro text drifts from fp16 early). fp16 stays available.

P1, Ouro's native early-exit gate (A/B, q8h KV, 7 tasks, single runs, GPU shared with another session):
  The gate already existed (`--exit-threshold`), but a token that exits after loop r left the KV slots of loops
  r+1..R-1 unwritten at its position, and later tokens attended to stale rows there. `--exit-kv copy` (default) fills
  them with the K/V of the last loop that ran, layer by layer (blit copies, ~0.2 MB per token); `none` keeps the old
  behaviour.
    R=4: pass 4/7, decode 89-95 tok/s short, ~60 at 3.2K.
    threshold 0.9: avg loops 4.00 (the gate never fires), copy 4/7, none 4/7.
    threshold 0.7: avg loops 3.64-4.05, copy 4/7, none 4/7.
    threshold 0.5: avg loops 3.09-3.88, copy 4/7, none 3/7 (ru_json lost).
  Speed: no setting beat R=4. Exit mode ends a command buffer and evaluates the gate on the CPU after every loop
  (4 waits per token instead of 1) and turns off speculative decoding and conversation KV reuse, so even with
  the gate never firing (0.9) short tasks ran 80-86 against 89-95 tok/s; most exit runs were 35-60 tok/s (prefill
  also fell from ~1100 to ~600 tok/s in those runs, so GPU contention inflated the gap). At best the gate saves
  4/3.1 = 1.29x of loop work at 0.5, where KV-less exit already loses a task.
  Verdict: early exit stays off by default (manifest threshold 1.0); when used, skipped loops get the copied K/V.
  A real gain needs the gate on the GPU (no per-loop CPU wait, e.g. predicated passes) and a way to combine it
  with the self-speculative verify, which already gives Ouro +50-90% on the same tasks.

Later list: KV that really grows with the context (separate buffers per position block, or a sparse heap), since
wrapping wires the whole buffer; why Ultra phys_footprint is 0.3 GiB above the M5's for the same bundle; q4h decode
speed and real RAM on the M5 and an iPhone; avg_loops prints 4.03-4.10 at R=4 (off-by-one in the
token count); a GPU-side exit gate.

## D22. Undertow-Omni voice in Russian: the Talker read the wrong Thinker layer, a 4-bit EOS head, digits it cannot voice

Problem (Nikita, 2026-12-10, after D19's fix): live Russian voice answers still "loop and drift", English is fine.
Earlier checks used clean `say` questions only. Measured first, on what the app really sends.

How it was measured. `tools/uomni_voice_eval.py` builds 8 hard Russian questions: 5 real crowd phone recordings of
people talking to a voice assistant (SberDevices Golos test set: a short question, a cooking question, two technical
ones, an emotional long one) and 3 `say` questions (quiet -28 dBFS, fast and loud with soft clipping, a two-word
question), each wrapped in 1.5-2 s of room noise with a breath before the speech and encoded as 16 kHz mono AAC
32 kbps exactly like the app's recorder. Each clip is answered 3 times by the serve engine, every answer is
transcribed by an independent ASR (whisper-large-v3, mlx-whisper) and scored: loops, Cyrillic share and Ukrainian
letters, Thinker and Talker EOS (new `thinker_eos` / `talker_eos` in the serve `done` event), word error rate of the
heard speech against the Thinker text, and "extra words" (speech after the text ended). Whisper word timestamps then
give the length and loudness of what follows the last text word, to tell real speech from ASR hallucination on silence.

What the baseline showed. The Thinker text was fine: clean Russian, it always ended with EOS, the questions were
understood (even the quiet one, once misheard as "недовик"). The voice was not: in 13 of 24 answers the Talker kept
vocalising after the text, pseudo-Russian syllables from a few words up to 35 s ("Шмасда. Харас ряда дань
криматэш..."), and digits, times, lists and Latin names came out as noise ("15:34" -> "15 и 73. Шиман."). MLX on the
same clips (its sampling, same prompt) had the same tails, so the cause was shared, not a kernel bug of ours.

Root cause 1, the Thinker layer fed to the Talker. HF builds the Talker input from `hidden_states[accept_hidden_layer]`
(24), and HF's `hidden_states[0]` is the embedding output (transformers `output_capturing.py`: "the first
hidden_states output is actually the input of layer 0"), so it is the output of layer 23. mlx_vlm passes
`target_layer_idx + 1` and captures after layer 24; we copied that and our parity checks were against MLX, so they
agreed with each other and both were one layer too deep. The user's audio rows reach the Talker through
`hidden_projection` of this hidden state. Fix: capture after layer `accept_hidden_layer - 1` (`UOMNI_ACCEPT_LAYER`
overrides for A/B). Same 12 answers (4 clips x 3): extra words 81 -> 32, median WER 0.19 -> 0.07.

Root cause 2, Talker precision. The bundle came from the mlx-community 4-bit checkpoint, which quantizes every Talker
matrix to 4 bits, including `codec_head` (the codec EOS decision), the router and the codec embedding of a small
(d 1024) model. A/B in MLX with the original BF16 Talker tensors (fetched by HTTP range from the mlx-community bf16
repo, 6.6 GB, only the Talker), layer fix and spoken-form prompt in every arm, 12 answers each:

| Talker | answers with a tail | extra words | median WER |
|---|---|---|---|
| MLX, 4-bit (control) | 9 | 62 | 0.13 |
| MLX, all BF16 | 3 | 22 | 0.07 |
| MLX, BF16 codec_head + router only, rest 4-bit | 5 | 13 | 0.10 |
| MLX, BF16 dense parts, experts 4-bit | 6 | 18 | 0.08 |
| MLX, everything 8-bit | 3 | 21 | 0.08 |
| ours, 4-bit | 5 | 13 | 0.06 |
| ours, dense Talker tensors 8-bit, experts 4-bit | 3 | 12 | 0.04 |

Our 4-bit engine was already well ahead of MLX's 4-bit because it samples the Talker like HF (top-k 50, repetition
penalty 1.05, suppressed control ids) and mlx_vlm passes only temperature and top-p. Fix: the kernels became Q4/Q8
templates (matvec, GEMM, codec embedding; the bit width follows from each tensor's own shapes, so a bundle can mix
them and old bundles are unchanged, Q4 output checked bit-identical), and `tools/uomni_requant_talker.py` rebuilds
`talker_resident` with the dense Talker tensors re-quantized to 8 bits from BF16 (`mx.quantize`, MLX affine g64).
Cost: +78 MiB (357.6 -> 435.4 MiB), frame time unchanged (5.4 ms). The experts stay 4-bit: in MLX the dense-only arm
already recovered most of the gap, and 8-bit experts would add ~1.6 GiB.

Root cause 3, digits and symbols. The Talker cannot voice "15:34", "300 г", "B1" or list markers in Russian. The
model card's voice prompt has a `user_system_prompt` slot for custom rules; its first sentence now also says that
everything is read aloud, so numbers, times, dates, units, symbols and abbreviations are written as spoken words.
A general rule about the output form, not a list of words. Digits disappeared from the answers ("Сейчас четыре
часа дня.").

What is left, measured. With all three fixes most Russian answers still end with one or two extra syllables, about
1 s of speech after the last word ("Вот.", "Ок.", "Пай!"), and an occasional longer tail. English answers on the same
engine end cleanly (8 of 9 with only 0.2-0.3 s of silence after the text). MLX with the full BF16 Talker shows the
same Russian tails, and the Talker protocol now matches HF line by line (prefill segments, trailing text one row per
frame with `tts_eos`, CodePredictor input sum, 1D positions for audio, sampling and suppression), so this looks like
the model's own weakness on Russian rather than ours. A lower Talker temperature (0.7) did not change it.

Result, all 8 clips x 3 answers, baseline vs the three fixes (Studio, GPU shared with other work):

| | baseline | now |
|---|---|---|
| loops (repeated n-grams, runaway babble) | long babble in 13 of 24, up to 35 s | 0 of 24 |
| Thinker and Talker stop by themselves (EOS) | 24 / 24 | 24 / 24 |
| clean Russian (Cyrillic, no Ukrainian letters) | 24 / 24 | 24 / 24 |
| extra words after the text | 145 | 9 |
| median WER, heard speech vs Thinker text | 0.17 | 0.06 |
| audio for the same questions | 520 s | 362 s |

Not met: "word for word". About 16 of 24 answers still end with one extra syllable, about 1 s ("Уж?", "Пай!"),
and 2 answers had a 3-word tail.

Rejected: Talker temperature 0.7 (no measurable change on the spot set); 8-bit experts (cost without a measured
gain beyond the dense tensors); trimming the audio with an ASR pass (adds latency and a second model to the path).

Later list: an HF PyTorch BF16 reference run on the Russian clips to confirm the remaining 1 s tail is the model's;
a cheap tail guard driven by the Talker itself (stop when the codec EOS probability stays high after `tts_eos`);
moving the live node to `bundle_t8.uomni` and the new binary. Not deployed: the Studio voice node still runs the old
binary with `bundle.uomni`; only the shared kernel source there was updated, and the old binary was checked to give a
bit-identical answer with it.

## D23. Undertow-Omni voice P1: conversation memory, warm-up when the mic opens, barge-in, a voice screen that explains itself

Goal (Nikita, 2026-12-11, through the main architect): test the new Russian voice as a real conversation, GPT-4o
Voice style. Three gaps: every question was a fresh dialogue; the first answer after ~10 s of quiet started 0.35-0.45 s
later (D19); the screen was a button with captions and per-turn timings.

Memory, in the engine. HF builds the Talker input from every user turn of the dialogue and only the last assistant
turn (`_get_talker_user_parts` over the whole sequence), so a multi-turn prompt needs no new protocol, only the
dialogue's rows. The engine now remembers which rows are in the Thinker KV (ids, input embeddings, accept-layer hidden)
and every prompt is "head + new user turn": the head is the system turn, or with `Options::conversation` (serve mode)
the dialogue so far. The rows of the head that match the cache are not prefilled: ids compared, audio rows compared by
value, so the reuse is exact by construction and the old system-turn reuse (D19) is the same rule's simplest case. When
the next answer would not fit in `max_seq` (Thinker: prompt + max_tokens; Talker: all user rows + 9 + 750 frames of
room) the oldest whole turns are dropped and the rows after them are prefilled again from their stored embeddings. An
answer cut by a cancel stays in the dialogue and is closed with `<|im_end|>` before the next question. Alternatives
rejected: re-sending the dialogue's audio from the app (re-encodes every past question, upload grows with the
dialogue); a KV cache per session (one user, one dialogue at a time; New Chat starts a new id and the old one is
never resumed).

Serve mode reads stdin on its own thread, so `{"t":"cancel"}` reaches the engine during an answer (checked before
every audio frame), `{"t":"warm"}` runs the audio encoder on 0.5 s of silence (skipped within 3 s of other GPU work),
and the question carries `session`: the same id continues, another id starts fresh. undertowd: `session_id` in
`/v1/voice/chat`, `POST /v1/voice/warm` (answers at once, starts the engine if it is not running, skipped while an
answer runs), `POST /v1/voice/cancel`, and a listener that disconnects cancels its answer.

Spot test on the Studio (serve engine and undertowd on a test port, `say` Russian questions, bundle_t8):

| check | result |
|---|---|
| "Меня зовут Никита" ... 3 turns later "Как меня зовут?" | "Тебя зовут Никита." |
| the same question in a new session | "Я не знаю, как тебя зовут..." |
| "Три самые высокие горы" -> "А подробнее про первую" | answers about Everest |
| first audio, turns 2-4 (only the new turn prefilled) | 0.28-0.40 s (turn 1 after load 0.87 s) |
| after 12 s idle, no warm / warm when the mic opens | 0.60 s / 0.33 s (warm 451 ms, while the user talks) |
| barge-in after the first chunk, then a follow-up | answer stopped, follow-up answered in context |
| max_seq 1000 (forces drops) | oldest turns dropped, +50-70 ms re-prefill, the dropped fact is forgotten |

App (VoiceChat.swift). A living orb in the middle is the whole control: it breathes at rest, follows the mic level while
listening, turns while the model thinks and follows the loudness of the played answer (a tap on the output mixer)
while speaking; colour and motion carry the state, no captions. Click or Space: listen, send, or cut the answer and
listen at once (barge-in); Esc stops everything. The mic stops by itself 0.9 s after speech ends (noise floor learned in
the first 0.3 s, speech is 10 dB above it, so a quiet room and a noisy one both work), gives up after 12 s without
speech, cuts at 60 s. Pressing the mic sends the warm-up. The answers stay as plain text above the orb, older ones
faded. Telemetry (first audio, realtime, Thinker tok/s, turns and cached tokens) sits behind a top-bar pill, New Chat
(the pen, Cmd-N) starts a new session id.

Not done on purpose: voice barge-in while the answer plays (needs echo cancellation, or the mic hears the answer);
truncating the remembered answer to what was actually heard; a push-to-talk hotkey outside the app.
Deploy: the live node (:7842) still runs the D19 engine; `/Users/Shared/uomni/switch_live.sh` switches it (and
`--rollback` restores it), run only on Nikita's word.

## D24. Undertow 2.0 Sprint 1: Golden NVMe-MoE Core (Dual-Size Hot/Cold Arena, Zero-Barrier Split-KV Q8 Attention, T<=4 Prefetch, Dynamic Script-Aware FlashHead, Prefix State Cache)

Goal: push the generalized `q4mob` NVMe-MoE core forward without model-specific hardcoding, per-machine constants, or
extra RAM footprint. Every optimization is measured in isolated and paired A/B on Mac Studio (`qwen4-turbo.q4mob`,
1.415 GiB Lite resident + 13.24 GiB Hot Q4 / Cold Hadamard-128 Q2/Q3 experts, `UNDERTOW_NO_PROFILE_SAVE=1` so every
arm uses the exact same warm-start profile) and gated behind env toggles for reproducibility.

### 1. Dual-Size Hot/Cold Expert Arena (`slot_off_4k`, `UNDERTOW_FLAT_POOL=1` to disable)

Problem: in a Hot/Cold bundle, hot Q4 experts weigh 1.6875 MiB (`1,769,472 = 432 * 4096`) and cold Hadamard-128 Q2/Q3
experts weigh 1.0625 MiB (`1,114,112 = 272 * 4096`). Both are exact multiples of 16 KiB (Apple Silicon page size) and
4096 bytes. Previously every cache slot was sized to `expert_bytes`, wasting 0.625 MiB of empty padding on every cached
cold expert (roughly 45-50% of the top-1024 experts in `expert_profile.bin` are cold).

Design: partition the caller's RAM budget (`cache_slots * hot_slot_bytes`) into two contiguous regions inside the same
zero-copy `mmap` Metal buffer: Hot Q4 slots `[0..hot_slots)` and Cold Q2/Q3 slots `[hot_slots..hot_slots+cold_slots)`,
followed by 64 transient staging slots (2 banks x 32). All 6 MoE shaders already address experts as
`exp_pool + ulong(slot) * ulong(p.expert_stride)`, so passing `expert_stride = 4096u` and `slot_off_4k[slot]` enables
dual-size packing with zero changes to the MoE shaders. The hot/cold split ratio is derived automatically from
frequency-weighted access mass in `expert_profile.bin` (falling back to the bundle's hot/cold ratio when no profile
exists). Result: at the exact same `pool_res` RAM, `--cache 512` holds **611 slots** (`343H + 268C`, +19.3%) and
`--cache 768` holds **927 slots** (`497H + 430C`, +20.7%), and cold misses can never evict hot Q4 experts.

Rejected first attempt (per-step global LRU policy): choosing one global `lru_mode = active_slots >= ws_ema` caused
Belady thrashing at `--cache 512` (`hit` dropped from 34.2% to 26.4%) because 611 > 562 turned on LRU while the
individual 343H and 268C sub-arenas dipped below their working sets during `T=3..4` suffix spikes. Fix: track
`ws_hot_ema` and `ws_cold_ema` independently per arena with a 1.15/1.25 LFU safety margin. On `512 p_ru`, hit rate
jumped from 34.2% (BASE) to **46.1%** (+11.9 percentage points) and decode rose from 27.67 to **31.23 tok/s** (+12.9%).

Also fixed a latent bug in `run_mtp`: the MTP MoE path previously omitted `mp.fmt`, `cf` offsets, and Hadamard-128
rotations (`p_had128` / `p_had128_h_t1`), which now work cleanly for any cold expert in layer 40 as well.

### 2. Zero-Barrier 8-SG Split-KV FlashAttention + Q8 Per-(Pos,Head) KV (`--kv-quant q8|bf16`, default `q8`)

Problem: `attn_sdpa_gate` looped serially over `t = 0..seq_len-1` with two `threadgroup_barrier`s per KV token
(6,928 barriers per layer at 3,464 tokens). On `p_long` (3,464 tokens), decode GPU time jumped from 28 ms/tok to
46.6 ms/tok and MTP jumped from 2.0 to 3.5 ms/tok.

Design: replaced with 8-simdgroup split-KV FlashAttention (`attn_sdpa_gate_split` for BF16, `attn_sdpa_gate_split_q8`
for INT8), where each simdgroup processes `t = sg; t < seq_len; t += 8` with 8 head-dim elements in registers per lane,
0 inner threadgroup barriers, and 1 final cross-simdgroup online-softmax merge. With `kv_q8` (default ON, toggleable via
`--kv-quant bf16` or `UNDERTOW_KV_QUANT=bf16`, legacy kernel via `UNDERTOW_OLD_SDPA=1`), `attn_prep_kv_store_q8` stores
symmetric absmax INT8 K/V + per-(pos,head) FP32 scales, cutting `mincore`-measured `kv_res` in half (`0.075 -> 0.038 GiB`
at 3,464 tokens) and cutting long-context decode GPU time from 46.6 to **30.8 ms/tok** (-33.9%).

Parity (T=1 greedy, 64 tokens, 768 cache, `p_en` and `p_ru`):
- `p_en`: BF16 Split+Dual vs Legacy matched 48/64 (first diff token 47, FP reduction-order near-tie); Q8 Split+Dual
  matched 28/64 (first diff token 25).
- `p_ru`: BF16 Split+Dual vs Legacy matched 57/64 (first diff token 57); Q8 Split+Dual matched **64/64 exact**.
- `p_long` (3,464-token logistics ledger needle-in-a-haystack): both BASE BF16 and Sprint 1 Q8 produced the exact same
  answer extracting pin `849271`.

### 3. Cross-Layer `L -> L+1` Prefetch Unlocked for `T <= 4` (`UNDERTOW_PREF_T2_ONLY=1` to disable)

Removed the `T <= 2` gate on `use_prefetch` in `forward_40_pipe` and `forward_40`, and expanded transient staging from
`32` (2x16) to `64` (2x32) slots (`MAP_ANON` pages only fault when used, 0 extra resident RAM for `T<=2`). This unlocks
cross-layer prefetch during `T=4` prefill chunks and `T=3..4` suffix verification, lifting cold `p_long` prefill from
33.90 to **41.21 tok/s** (+21.6%).

### 4. Zero-Extra-RAM Dynamic Script-Aware `FlashHead` for MTP (`UNDERTOW_NO_FLASHHEAD=1` to disable)

Problem: MTP `lm_head` scanned all 248,320 rows every draft step even though a prompt only uses its active script(s).
Because the main model always verifies on the full 248,320-row `lm_head`, restricting MTP's draft candidate rows is
100% lossless on output tokens and uses zero extra weight RAM.

Design: at `load()`, scan `tiktoken.model` (~6 ms) to classify token IDs into script buckets (base `< 32K`, Cyrillic,
CJK/Kana/Hangul, other non-ASCII, and extended ASCII/code `32K..98K`). Build `b_draft_vocab_ids` (`uint32_t`, ~370 KiB)
for each prompt and dispatch indexed kernels (`qmv_q4_indexed`, `qmv_q6_indexed`, `qmv_q8_indexed`,
`argmax_conf_indexed`). If the main model ever emits a token from a new script during generation, `step_mtp_n` expands
`b_draft_vocab_ids` on the fly.

Rejected first attempts:
- Naive `0..32K` ASCII cap dropped `p_en` draft acceptance from 90.4% to 83.3% because common Python/Markdown tokens
  (e.g. triple backticks `71093`, `asyncio` `43424`) live in `32K..98K`. Adding the extended ASCII bucket (`94K` rows,
  37% of vocab) recovered 99.0% English/code coverage while keeping MTP 25-35% faster.
- Classifying partial UTF-8 BPE byte fragments as `other_nonascii` dragged 35K unrelated tokens into Russian runs
  (`86.7K -> 51.5K` rows once fixed).

### 5. Exact Prefix State Cache (`--prefix-cache`, `--repeat-prefix`, auto-enabled in `undertow_bridge.mm`)

Snapshots the complete recurrent + attention state (`pos`, `mtp_pos = L-1`, `ple_hist`, `ple_conv_state`,
`gdn_conv_states`, `gdn_states`, compact `[0..L)` KV + Q8 scales, `mtp_k/v`, plus the 32 KiB `last_hidden` of token
`L-1` so MTP bridges cleanly to ANY suffix token `prompt[L]`, whether identical or a new follow-up question). On
`p_long` (3,464 tokens), repeat TTFT dropped from **84,061.6 ms to 40.1 ms** (**2,095x faster**) with exact
`first_tok=760 (match=1)`.

### Paired A/B Results on Mac Studio (`qwen4-turbo.q4mob`, `--mtp --max-drafts 2`, 96 tokens)

| Benchmark | BASE decode | S1 decode | Delta | BASE -> S1 prefill | BASE -> S1 mtp | BASE -> S1 hit% | BASE -> S1 pool/kv RAM |
|---|---:|---:|---:|---:|---:|---:|---|
| 512 `p_en` | 29.47 tok/s | **31.26 tok/s** | +6.1% | 37.14 -> 37.72 | 2.2 -> 1.6 ms | 34.2% -> 34.5% | 0.949 / 0.004 -> 0.002 GiB |
| 512 `p_ru` | 27.67 tok/s | **31.23 tok/s** | **+12.9%** | 38.88 -> 39.29 | 2.5 -> 1.6 ms | 34.2% -> **46.1%** | 0.949 / 0.004 -> 0.002 GiB |
| 768 `p_en` | 31.09 tok/s | **33.16 tok/s** | +6.7% | 36.79 -> 38.68 | 2.1 -> 1.5 ms | 43.2% -> 47.6% | 1.371 / 0.004 -> 0.002 GiB |
| 768 `p_ru` | 31.19 tok/s | **33.01 tok/s** | +5.8% | 39.08 -> **43.19** | 2.0 -> 1.4 ms | 51.2% -> 53.1% | 1.371 / 0.004 -> 0.002 GiB |
| 768 `p_long` (3464 tok) | 19.09 tok/s | **28.68 tok/s** | **+50.2%** | 33.90 -> **41.21** | 3.5 -> **1.5 ms** | 32.1% -> **39.8%** | 1.371 / 0.075 -> **0.038 GiB** |
| 768 `p_long` repeat TTFT | 84,062 ms | **40.1 ms** | **2,095x** | - | - | - | exact `first_tok` match |

RAM governor smoke check (`UNDERTOW_RAM_GOVERNOR=1` + Dual-Size Arena, 768 cap -> 927 active `497H+430C`): passed
cleanly (31.11 tok/s, 0 swapouts).

Left for Sprint 2: wide batched prefill (`T_pf = 16/32` with expert-grouped GEMM for cold prefill >100 tok/s),
load-time `--lora` merge into `resident.bin`, adaptive middle-loop depth, and a second non-Qwen4 MoE bundle to prove
multi-model generalization.

## D25. Undertow 2.0 Sprint 2: Wide Batched Prefill (`T <= 128`, 4.2x Cold NVMe Speedup) + Load-Time Generalized `--lora` Merge

Goal: smash the cold-NVMe prefill bottleneck (previously capped at ~21 tok/s on real uncached SSD at `T=4`) and add
zero-overhead load-time LoRA merging for both MLX and HuggingFace PEFT adapters.

### 1. Wide Batched Prefill (`T <= 128`, `UNDERTOW_PREFILL_T=4|16|32|64|128`, default `128`)

Root cause: at `T = 4`, each prefill chunk read all 1.415 GiB of resident dense weights and streamed ~12 missed experts
per layer (~170 MiB/tok total NVMe reads), capping cold zero-pagecache prefill at ~21 tok/s on a 6+ GB/s NVMe SSD.
Because each layer has only `E = 256` total experts, scaling chunk size `T` up to `128` amortizes both dense resident
weight reads (32x fewer passes) and NVMe expert reads (`<= 256` unique experts shared across 128 tokens = ~4.2x less
NVMe bytes per token).

Architecture:
- **32x32 Simdgroup-MMA Tiled GEMM (`qmm_q4_pf`, `qmm_q6_pf`, `qmm_q8_pf`, `mm_bf16_pf`)**: 128 threads cooperatively
  dequantize one `32x32` weight tile into 4 KiB threadgroup memory (supporting `group_size` 32/64/128, BF16 scales/biases),
  and all 4 simdgroups run `simdgroup_float8x8` `simdgroup_multiply_accumulate` across 32 tokens simultaneously.
- **In-Place Batched Recurrent Kernels (`ple_conv_add_pf`, `gdn_conv1d_step_pf`, `gdn_recurrent_step_pf`)**: `gdn_recurrent_step_pf`
  loads the 30 MiB FP16 GDN state matrix into registers once across all `T` tokens (up to 32x less GDN state DRAM traffic).
- **Expert-Grouped Wave-Split Batched MoE (`moe_experts_gu_pf`, `hadamard128_rotate_h_pf`, `moe_experts_down_pf_grouped`, `moe_pf_reduce_branch`)**:
  packs all `T * 8 <= 1024` `(token, expert)` pairs in CSR order by unique expert (`MoePrefillMeta`). Each unique expert's
  Gate, Up, and Down weights (Hot Q4 or Cold Hadamard-128 Q2/Q3) are loaded and unpacked into registers **once** and reused
  across all tokens routed to that expert. Zero float atomics (2-8 MiB transient `b_pf_y` + lock-free reduction).
- **Hit/Miss GPU-NVMe Overlap + Multi-Wave Fallback + `madvise` Reclaim**: RAM-hit experts and the shared expert compute
  on GPU while `MTLIOCommandBuffer` streams all misses in parallel. Staging expands to 128 `MAP_ANON` slots during wide
  prefill (supporting `--cache 0` cleanly via automatic multi-wave splitting) and immediately releases slots `[64..127]`
  back to macOS via `MADV_FREE_REUSABLE` right after prefill so decode footprint stays lean.
- **Anti-Thrash LFU Rule (caught by X-ray telemetry)**: initial wide prefill runs (`T=16..128`) showed `pf_hit = 0.1-0.3%`
  because `active_slots = 927` stayed in LRU mode while a wide chunk touched `~6,800` experts, cyclically wiping the cache
  every 5 layers (Belady thrashing). Root-cause fix: `pf_force_lfu = (num_unique * kLayers > active_slots)` switches wide
  prefill admission to scan-resistant LFU automatically whenever the chunk's working set exceeds the pool, lifting
  `p_long` cold prefill from 66.87 to **89.16 tok/s** (+33.3% extra on top of `T=128`).

Measured scaling on real cold zero-pagecache NVMe SSD (Mac Studio, `qwen4-turbo.q4mob`, 768 cache -> 927 dual slots,
`warm=927` taking 215 ms = 6.4 GB/s physical SSD):

| Chunk `T` | `p_512` cold prefill | Speedup vs `T=4` | `pf_io` (ms/tok) | `pf_busy` (ms/tok) | `pf_hit%` |
|---|---:|---:|---:|---:|---:|
| `PF_T = 4` | 21.25 tok/s | 1.00x | 32.7 ms | 44.8 ms | 43.6% |
| `PF_T = 16` | 29.30 tok/s | 1.38x | 23.3 ms | 30.5 ms | 30.1% |
| `PF_T = 32` | 40.23 tok/s | 1.89x | 18.2 ms | 22.0 ms | 22.8% |
| `PF_T = 64` | 59.48 tok/s | 2.80x | 12.2 ms | 14.3 ms | 20.4% |
| **`PF_T = 128`** | **88.43 tok/s** | **4.16x** | **7.7 ms** | **8.2 ms** | 17.5% |

Full 3,464-token `p_long` needle-in-a-haystack on cold NVMe (`PF_T=128`):
- **Cold prefill: `89.16 tok/s`** (`38.8 s` total; `pf_io = 7.3 ms/tok`, `pf_busy = 7.0 ms/tok`, `pf_mtp = 0.1 ms/tok` -
  perfectly balanced between physical NVMe SSD bandwidth and GPU compute!).
- **Needle accuracy:** exact `The emergency override pin for vault sector north-7 is **849271**.`
- **Repeat Prefix TTFT:** `106.6 ms` (`first_tok=760`, `match=1`, 364x vs already-accelerated 38.8 s cold prefill).
- **Parity (`p_ru`):** 64/64 exact token-for-token across `PF_T = 4`, `16`, and `32`; `p_en` 64/64 exact on `PF_T = 16` vs `4`.
- **`--cache 0` multi-wave fallback:** ran cleanly at **1.950 GiB** total footprint (`27.92 tok/s` prefill).

### 2. Load-Time Generalized `--lora` Merge (`Engine::load_lora`)

Zero-dependency safetensors + `adapter_config.json` loader supporting both MLX (`lora_a`/`lora_b`, `lora_parameters.scale`)
and HuggingFace PEFT (`lora_A.weight`/`lora_B.weight`, `lora_alpha / r`) adapters in `F32`, `F16`, or `BF16` with
automatic shape orientation. Merges `scale * (B @ A)` directly into resident Q4, Q6, and Q8 MLX affine tensors in-place
at load time (skipping rows with zero LoRA delta so untouched weights stay bit-exact), costing **0 extra runtime RAM**
and **0 runtime latency overhead**. Verified on Studio with both a 3-tensor MLX zero-delta adapter (`in_proj_qkv` Q8 +
`q_proj` Q4 + `lm_head` Q4) and a PEFT BF16 adapter shifting `lm_head` deterministically.

Left for Sprint 3: native C++ OpenAI/Anthropic HTTP server (`/v1/chat/completions`, `/v1/messages`) with streaming SSE +
automatic Prefix Cache across requests, manifest-driven multi-architecture generalization (removing remaining Qwen4
`constexpr` dims + validating a second MoE architecture), and iPhone 17 Pro port.

## D26. Undertow 2.0 Sprint 3A: Universal Large-MoE Engine (Zero Hardcoded Qwen4 Dimensions + Standard Pre-Norm GQA-MoE Path)

Goal: decouple the `q4mob` NVMe-MoE engine and Metal kernels from hardcoded Qwen4 compile-time dimensions (`40` layers,
`2048` hidden, `256` experts, `8` top-k, `512` `moe_inter`, `256` `head_dim`, `16`/`2` heads, `64` partial RoPE, `1e7`
theta, `248320` vocab) and add a full **Standard Pre-Norm GQA-MoE** execution path (no HyperConnections, no GDN, no PLE),
preserving 100% parity and zero performance regression on existing `qwen4-turbo.q4mob` bundles.

### 1. Dynamic `ModelConfig` + Tensor-Key Introspection (`engine/q4mob_engine.mm`)

Removed all hardcoded model-size `constexpr` constants from `q4mob_engine.mm`, keeping only generous struct capacity
bounds (`kMaxT = 4`, `kMaxPrefillT = 128`, `kMaxTopK = 16`, `kMaxExperts = 512`, `kMaxUniqTN = 64`,
`kMaxPrefillPairs = 2048`, `kRouteStride = 2048`). At `load()`, the engine populates `ModelConfig` directly from
standard HuggingFace `text_config` fields in `manifest.json` (`num_hidden_layers`, `hidden_size`,
`num_attention_heads`, `num_key_value_heads`, `head_dim`, `rotary_dim` / `partial_rotary_factor`, `rope_theta`,
`rms_norm_eps`, `rms_one_plus`, `num_experts` / `num_local_experts`, `num_experts_per_tok` / `experts_per_token`,
`moe_intermediate_size`, `shared_expert_intermediate_size`, `vocab_size`, `eos_token_id`, `norm_topk_prob`,
`router_sigmoid` / `scoring_func`, `router_top_k_first`, `layer_types`) plus automatic tensor-key introspection:

- Prefix detection (`language_model.model` vs `model`, `language_model.lm_head` vs `lm_head`).
- Architecture mode: HyperConnections (`qwen4_hc`), Hybrid GDN+GQA Pre-Norm (`gqa_moe_hybrid`), or Standard Pre-Norm
  GQA-MoE (`gqa_moe`).
- Conditional allocation: HyperConnections scratch (`b_normed`, `b_mix_low`, `b_mix_up`, `b_inj`), PLE tables/states,
  GDN recurrent states (`b_qkv`, `b_gdn_y`, `gdn_states`), shared expert buffers, attention gate buffers, and MTP
  buffers are allocated only when the loaded bundle actually uses them (saving 60+ MiB on standard GQA-MoE models).
- Full support for optional QKV/O/router BF16 biases, optional QK-norm, optional attention output gate, optional shared
  expert (both gated and additive), configurable `rms_one_plus`, Q4/Q6/Q8/BF16 resident projections, Q4/Q8/BF16
  `embed.bin`, and softmax / topk-first-softmax / sigmoid routers.
- Fixed two subtle bugs uncovered during generalization:
  1. Layer-0 full-attention KV cache binding in `forward_40` and `forward_40_prefill` previously passed `nil` assuming
     layer 0 was always GDN; now binds `k_caches[attn_idx[0]]` / `v_caches[attn_idx[0]]` cleanly.
  2. `expert_profile.bin` key count previously changed between `--mtp` (`41 * 256`) and non-`--mtp` (`40 * 256`),
     silently skipping warm-start after a non-MTP run. Now `total_layer_slots` reflects the bundle's total expert layers
     (`num_layers + has_mtp_tensors`) and profile load/save handles `min(hdr.num_keys, kNumKeys)` safely.

### 2. Generalized Metal 3 Kernels (`engine/q4mob_kernels.metal`)

- `mv_bf16`: replaced fixed `threadgroup float4 xs4[512]` (previously capped at `in_dim <= 2048`) with a zero-barrier
  L1-direct `uint4` coalesced kernel supporting arbitrary `hidden_size` (2048, 2880, 4096+).
- Added `residual_add` and `add_bias_bf16` for standard Pre-Norm residual updates and optional projection/router biases.
- `AttnPrepParams` + `attn_prep_q`, `attn_prep_kv_store`, `attn_prep_kv_store_q8`, `attn_sdpa_gate`,
  `attn_sdpa_gate_split`, `attn_sdpa_gate_split_q8`: parameterized for `head_dim` in `{64, 128, 256}`, arbitrary GQA
  head ratios, full or partial RoPE (`rotary_dim <= head_dim`), configurable `rope_theta`, optional QK-norm, optional
  `1+w` vs `w` RMSNorm, and optional attention output gate.
- `MoeExpertParams`, `MoeExpertParamsTN`, `MoePrefillMeta` + all 12 MoE decode and wide-prefill kernels: parameterized
  for arbitrary `hidden_dim`, `moe_inter`, `top_k <= 16`, `num_experts <= 512`, `group_size` in `{64, 128}`, and optional
  shared expert / shared gate. In `moe_experts_down_pf_grouped`, preserved the 1-shot register-reuse fast path when
  `ng_inter <= 8` (`moe_inter <= 512`, zero Qwen4 regression) and added a 4-token-blocked general loop for larger
  `moe_inter` (768, 1024, 1408, 1536, 2880).

### 3. CLI Generalization (`tools/undertow_cli.mm`)

Auto-detects `tiktoken.model` or HuggingFace `tokenizer.json` (`load_hf_json`), allows `--ids` runs without a tokenizer
file for synthetic tests, reads stop tokens from `eng.eos_token_id()` / `eng.im_end_token_id()`, and prints the
auto-detected architecture summary on load.

### 4. Verification Results (Mac Studio, Metal 3 GPU)

**A. Synthetic Standard Pre-Norm GQA-MoE Exact Mathematical Parity (`tools/test_gqa_moe.py`, pure-Python FP32 reference vs Metal GPU, 10/10 PASS):**

| Suite & Architecture | Modes Tested | Token Parity | Max Logit Diff (BF16 / Q8 KV) |
|---|---|---|---:|
| **Case A (Qwen3-style GQA-MoE)**: 4L, h=512, 8Q/2KV, `hd=64`, full RoPE, E=16, k=4, `mi=256`, QK-norm, BF16 embed | `T=1` BF16-KV, `T=1` Q8-KV, Wide `PF_T`, `UNDERTOW_SYNC=1`, low-cache eviction (`cache=16`) | **5 / 5 exact (8/8 tok)** | **0.00003** / 0.01042 |
| **Case B (GPT-OSS / GLM large-inter)**: 2L, h=1024, 8Q/2KV, `hd=128`, partial RoPE (0.5), E=10, k=4, `mi=768 > 512`, additive shared, QKV/O/router biases, `top_k_first`, Q8 embed | `T=1` BF16-KV, Wide `PF_T` (blocked `mi=768`), `T=1` Q8-KV | **3 / 3 exact (6/6 tok)** | **0.00005** / 0.00280 |
| **Case C (GLM sigmoid + gated)**: 2L, h=512, 4Q/2KV, `hd=256`, partial RoPE (0.25), E=16, k=4, `mi=256`, `router_sigmoid`, `attn_gate`, `shared_gate`, `rms_one_plus` | `T=1` BF16-KV, Wide `PF_T` BF16-KV | **2 / 2 exact (6/6 tok)** | **0.00003** |

**B. Zero Regression on Existing Untouched `qwen4-turbo.q4mob` Bundle (Cold Zero-Pagecache NVMe SSD, `warm` 213 ms = physical SSD, `cache=768`):**
- `p_ru` (`mtp=1`): `arch=qwen4_hc (40L h=2048 E=256 k=8)`, `prefill = 57.57 tok/s`, `decode = 19.78 tok/s` (`tok/step=1.75`, `draft_acc=75.0%`, `fp=3.290 GiB`), exact token parity.
- `p_en` (`mtp=0`): `warm=829` preserved cleanly across MTP off/on, `decode = 15.32 tok/s`, exact token parity.
- `p_512` (`prompt=608, mtp=1`): `prefill = 80.01 tok/s`, `warm=829`, exact `## Summary of Warehouse Records` parity.

### 5. Target Large-MoE Readiness Matrix

- **Ready out of the box (universal packer only):** `Qwen3-Next-80B-A3B` (48L hybrid GDN+GQA, Pre-Norm, h=2048, hd=256, 512E, top_k=10, mi=512, gated shared), `Qwen3-30B-A3B` / `Qwen3-235B-A22B` / `Qwen3-Coder-480B-A35B` (Pre-Norm GQA-MoE, hd=128, QK-norm).
- **Small per-family kernel hooks (~20-40 lines when packing):** `GLM-4.5-Air` (`first_k_dense_replace=1` dense layer 0 + selection-only `e_score_correction_bias`), `GPT-OSS-120B` (clamped SwiGLU `alpha=1.702, limit=7.0` + attention sinks + alternating sliding window 128).

## D27. Undertow 2.0 Sprint 3B-1: expert routing resolved on the GPU, one command buffer per token

Author: Neon (Gemini 4 Neon, Antigravity), measured on the Studio before the session hit its quota; committed and
spot-checked on the M5 by the loop session.

Problem. In the pipelined forward the CPU waited for each layer's router, resolved expert ids to cache slots and only
then encoded the routed-expert kernels, so every layer had a GPU -> CPU -> GPU round trip. With the whole model resident
this round trip, not the math, set the token time (Studio all-hit: gpu 22.9 ms/tok for 40 tok/s).

Change. A GPU kernel resolves the router's top-k into slot indices from a GPU-visible key -> slot map
(`encode_gpu_router_resolve`); experts already resident run in the same command buffer (phase 0), and only true misses
go back to the CPU path, whose admissions are published to the map after their IO completes. MoE expert params gained
`k_begin/k_end/accum_mode` so routed experts can be split between phases and accumulated onto the branch. Warm start now
fills the cache from the profile even without a profile path. `UNDERTOW_NO_GPU_ROUTE=1` restores the old path.

Measured (Studio, qwen4-turbo, p_ru, 64 tokens, generated ids identical old vs new in every row):

| mode | old | new |
|---|---|---|
| all-hit (cache 8192, 15 GiB), T=1 | 40.2 tok/s (gpu 22.9 ms) | 61.0 tok/s (gpu 14.4 ms) |
| all-hit, MTP drafts 3 | 62.3 tok/s | 72.0 tok/s |
| cold NVMe (cache 768, 3.1 GiB), T=1 | 17.4 | 17.3 |
| cold NVMe, MTP drafts 2 | 20.7 | 20.8 |

Synthetic GQA-MoE parity (D26 suite) stays 10/10. M5 spot check (cache 768, 40 tokens, RU): identical ids with and
without the GPU route, 16.5 tok/s both.

Why the laptop budget did not move: at 768 slots ~40% of expert reads miss and the step is NVMe reads plus GPU work
plus sync in series (Studio breakdown 50.7 + 20.0 + 9.2 ms of 83 ms). Next lever (3B-2): overlap miss/prefetch IO with
GPU compute and prefetch further ahead.

## D28. Undertow 2.0 Sprint 3B-2/3B-3: Generalized `T <= 8` Speculative Engine, Zero-RAM N-Gram, Fast `T=5..8` Dense GEMM, and NVMe Pipeline Findings

Goal: push lossless decode speed across all large MoE models (`qwen4_hc` and `gqa_moe`) without model-specific hardcoding
or major RAM growth, and test whether deeper NVMe prefetch (`L->L+2`), dual-priority `MTLIOCommandQueue`, or wider
speculation (`T <= 8`) breaks the ~20 tok/s wall at 3.3 GiB cold NVMe.

### 1. Tested & Rejected NVMe Pipeline Hypotheses (Measured on Mac Studio, `qwen4-turbo.q4mob`, `cache=768`, 3.3 GiB)

Every hypothesis was benchmarked head-to-head and cleanly reverted when it lost:

| Hypothesis Tested | Measured Result (`cache=768`) | Root Cause & Disposition |
|---|---:|---|
| Dual `MTLIOCommandQueue` (`MTLIOPriorityNormal` for prefetch) | 21.93 -> **14.04 tok/s** (-36%) | macOS severely throttles `MTLIOPriorityNormal` queues behind `MTLIOPriorityHigh`. **Reverted.** |
| Unchained concurrent `L->L+1` prefetch (`Q4MOB_PREF_MODE=1`) | 21.93 -> **19.36 tok/s** (-12%) | `miss_iocb(l)` already saturates physical SSD (~6.2-6.4 GB/s); concurrent prefetch competes for SSD queue depth and delays current-layer misses. **Reverted.** |
| Deeper `L->L+2` cascade prefetch (`mode=0` / `mode=1`) | 21.93 -> **21.41 / 19.98 tok/s** | Extra speculative reads compete with physical NVMe bandwidth and lower precision at L+2. **Reverted.** |
| `32x32` Simdgroup-MMA (`qmm_*_pf`) at `T = 4..8` | 64.14 -> **31.96 tok/s** (-50%) | 64 threadgroups under-occupy a 60-core GPU and 24-28 of 32 MMA columns are wasted zeros. **Fixed via `mma_min_t = 9`** (2-chunk 256-TG `qmv_*_tn` for `T=5..8`, `32x32` MMA for `T >= 9` wide prefill). |
| `min_gram = 2` / `3` N-gram matching | `p_512` `--spec`: 57.56 -> **47.74 tok/s** (2.2% acc) | Short 2/3-token structural sequences (`\n- `, ` | `) match unrelated table rows. **Fixed via `min_gram = 4`** (`<=3` drafts on 4-gram inside `T<=4` fast path, `4..7` drafts only on `>=5`-gram). |

Kept from 3B-2: `maxCommandBufferCount = 16` and explicit `pref->stage_used` tracking (cleanly prevents staging-slot
collisions under `T=3..4` misses).

### 2. Generalized `T <= 8` Speculative Engine + Zero-RAM `--spec` + Fixed MTP Chaining (Sprint 3B-3)

- **Engine API (`engine/q4mob_engine.h`, `engine/q4mob_engine.mm`):** added `prefill_and_spec` and `step_spec_n`
  supporting up to `T = 8` (`7` drafts) with exact replay rollback (`kMaxSpecT = 8`, `kMaxSpecDrafts = 7`, +~10 MiB on
  `qwen4_hc`, 0 MiB on `gqa_moe`). Existing `prefill_and_draft_n` / `step_mtp_n` / `step_mtp` remain ABI-compatible
  wrappers for `app/bridge/undertow_bridge.mm`.
- **Wide Speculative Verifier (`forward_40_spec_wide`, `T in 5..8`):** non-destructive ping-pong `encode_layer_partA`
  + Expert-Grouped Hit/Miss Wave-Split MoE + fast 2-chunk `qmv_*_tn` dense GEMM (`mma_min_t = 9`) + exact state
  rollback on partial acceptance. Works identically for `qwen4_hc` and `gqa_moe`, and is ready to plug into an external
  block-diffusion drafter (e.g. DFlash2) with zero verifier changes.
- **Zero-RAM Prompt/History N-Gram (`match_ngram_drafts`, CLI `--spec`):** 0 MiB extra RAM, ~2 us lookup, works on ANY
  `q4mob` model even without an MTP head. Requires `min_gram = 4` (caps 4-gram to `<= 3` drafts to stay in `T <= 4`
  1-CB / pipelined fast path; unlocks `4..7` drafts on `>= 5`-gram verbatim matches). Opt-in via `--spec` because
  non-repetitive cold-NVMe table prompts pay SSD reads on rejected drafts.
- **Fixed Self-MTP Chaining (`extend_drafts`):** fixed legacy `if (max_drafts < 3) return;` bug that blocked `d1`
  chaining when `max_drafts == 2`, and added adaptive confidence thresholds (`0.78` in all-hit RAM vs `0.85` on cold
  NVMe so rejected drafts avoid wasted SSD reads).

### 3. Verification & Measured Results (Mac Studio, `UNDERTOW_NO_PROFILE_SAVE=1`, 96 tokens)

**A. Synthetic GQA-MoE Exact Mathematical Parity (`tools/test_gqa_moe.py`):** **12 / 12 PASS** (including two new Case A
tests: `Zero-RAM --spec N-Gram (T<=8)` and `Wide T=8 Spec Verify (oracle)` with `ids_match=True`, `max_logit_diff=0.00000`).

**B. All-Hit RAM (`qwen4-turbo.q4mob`, `cache=8192`, `fp=15.08-15.19 GiB`):**

| Prompt | `T=1` OLD -> NEW | `--spec` (no MTP) | `mtp d=3` OLD -> NEW | `mtp d=7` NEW |
|---|---:|---:|---:|---:|
| `p_ru` | 38.74 -> **58.14 tok/s** (+50.1%) | **58.52 tok/s** (56% acc) | 57.55 -> **64.07 tok/s** (+11.3%) | 61.32 tok/s |
| `p_en` | 39.95 -> **58.94 tok/s** (+47.5%) | **59.85-61.17 tok/s** (56-63% acc) | 72.73 -> **78.10-78.73 tok/s** (+8.2%) | 74.77 tok/s |
| `p_512` | 39.06 -> **57.56 tok/s** (+47.4%) | 57.34 tok/s (0% false fires) | 58.78 -> **65.23 tok/s** (+11.0%) | **66.02 tok/s** (70.7% acc) |

**C. NVMe Streaming Roofline (`qwen4-turbo.q4mob`, physical SSD ~6.4 GB/s):**

| Budget (`--cache` / `fp`) | Prompt | `T=1` | `--spec` (no MTP) | `mtp d=2` | `mtp d=3` | `mtp d=7` |
|---|---|---:|---:|---:|---:|---:|
| `768` (~3.1-3.3 GiB) | `p_ru` / `p_en` / `p_512` | 17.1 / 15.1 / 14.8 | 17.8 / 15.4 / 12.0 | **20.7 / 20.6 / 16.7** | 19.8 / 19.7 / 16.6 | - / **19.9** / 16.2 |
| `1024` (~3.6-3.7 GiB) | `p_ru` / `p_en` / `p_512` | 19.0 / 16.3 / 14.7 | 18.9 / 16.5 / 13.0 | **23.0** / 22.3 / **18.2** | 22.2 / **24.1** / - | - |
| `2048` (~5.3-5.4 GiB) | `p_ru` / `p_en` / `p_512` | 26.1 / 21.9 / 19.4 | 26.0 / **23.0** / 15.1 | **30.1** / 27.9 / **22.5** | 29.5 / **30.5** / 20.3 | 28.3 / 27.5 / 19.6 |

### 4. Fundamental Cold-NVMe Physics Law & Next Lever

At 3.3 GiB (`cache=768`), hit rate is 40-50% and physical SSD bandwidth (~6.4 GB/s) is already 100% saturated by
`miss_iocb(l)` (~28-36 ms/tok). Every rejected draft pulls ~100-150 wasted NVMe expert misses, so an autoregressive MTP
head saturates around `tok/step = 2.2-2.9` (~20-21 tok/s at 3.3 GiB, ~24 tok/s at 3.7 GiB, ~30.5 tok/s at 5.4 GiB).
Breaking **35-45+ tok/s at 3.3 GiB cold NVMe** requires amortizing one SSD pass across `tau = 5-6` accepted tokens per
step - i.e. plugging a lightweight block-diffusion drafter (such as `RadixArk/Qwen4-35B-A3B-Dflash2`, ~350 MB Q4) directly
into the now-verified `T <= 8` `step_spec_n` / `forward_40_spec_wide` verifier.

## D29. DFlash2 block-diffusion drafter on the `T <= 8` verifier: exact, generic, not yet faster than MTP

Goal: plug `RadixArk/Qwen4-35B-A3B-Dflash2` (5-layer block-diffusion drafter, block 8, 395M params) into the D28
`T <= 8` verifier to amortize one cold-NVMe expert pass over 5-6 accepted tokens, without quality loss and without
model-specific constants. Design notes and the math: `docs/dflash2_spec.md`.

### 1. What was built

- `tools/pack_dflash2.py`: generic packer. Reads any DFlash2 HF checkpoint (`config.json` + safetensors), validates
  every option against what the engine implements (rejects the rest), writes a `dflash2-v1` sidecar: dense part
  (q/o/gate/up/down Q4, k/v/fc/conv/selector projections Q8, norms and base kernels F32) and a page-aligned BF16 tail
  with the two selector codebooks (mmapped, only the ~120 rows a step touches become resident). All dims, layer
  windows, tap layers, block size, mask id, conv sizes, selector rank/top-k and logit options live in the manifest.
- `tools/dflash2_ref.py`: NumPy reference of the whole drafter (context, block forward, conv, selector walk), an
  offline acceptance simulator over tap dumps, and `parity`, which replays the engine's `UNDERTOW_DFLASH_DUMP` record
  by record.
- Engine (`engine/q4mob_engine.{h,mm}`, `engine/q4mob_kernels.metal`): `Engine::load_dflash(dir)`; taps are copied
  inside the existing forwards (`encode_layer_partA` / `_pf`, so T=1, all-hit, pipelined, wide prefill and
  `spec_wide` all feed them) with no extra sync; the drafter (context append + block + target `lm_head` on the draft
  rows + top-k + selector projection) is one command buffer per step, the 7-step selector walk runs on the CPU over
  the mmapped codebooks. 7 small kernels (`df_tap_copy`, `df_rmsnorm`, `df_head_norm_rope`, `df_conv`, `df_swiglu`,
  `df_attn` with a ring KV and sliding window, `df_topk`); matmuls reuse `encode_qmv_off` (QProj gained an optional
  buffer). Only the first `1 + max_drafts` block rows run, which is exact because the block is causal.
  `prefill_and_spec` / `step_spec_n` use the drafter when it is loaded; the app bridge is unchanged.
- CLI: `--dflash DIR`, `dflash=... ms/step` in RESULT. Diagnostics: `UNDERTOW_TAP_DUMP` + `UNDERTOW_TAP_LAYERS`,
  `UNDERTOW_DFLASH_DUMP`, `UNDERTOW_DFLASH_PROF`, `UNDERTOW_DFLASH_MMA`.
- Resident cost: 161.9 MiB dense + ring KV, +0.2 GiB footprint; load 21 ms.

### 2. The tap definition, measured

Qwen4 has 4 hyper-connection streams and `fc` expects one 2048-vector per tap layer (19, 23, 27, 31, 35); upstream
SGLang does not capture Qwen4 taps and the fork that does is private. Six candidates were dumped from T=1 runs and
scored offline (BF16 drafter, 128 tokens, acceptance length = tokens per verify step):

| Tap candidate | en | ru | table (512) | math |
|---|---:|---:|---:|---:|
| HC-mixed input of layer L | 2.54 | 1.35 | 2.25 | 3.18 |
| **HC-mixed input of layer L+1 (= output of L)** | **3.66** | **1.97** | **3.66** | **6.40** |
| mean / sum of the 4 streams after L | 2.72 | 1.42 | 2.72 | 3.63 |
| stream 0 after L | 2.12 | 1.42 | 1.78 | 2.40 |
| final HC mixer after L | 2.67 | 1.62 | 2.54 | 4.23 |
| mean of streams before L | 2.46 | 1.39 | 2.51 | 3.18 |

Chosen: input of L+1 (pooled 3.30). Q4/Q8 packing loses nothing (3.77 / 1.97 / 3.66 / 6.40). The model card's 4.66
is on the NVFP4 target; ours is the oQ4e turbo bundle, and Russian is the weak spot of this drafter.

### 3. Exactness

- Drafter, Metal vs NumPy (same packed weights, engine dumps): max relative error of the draft hidden 3.8e-6 to
  6.4e-6, top-16 candidate sets 13/13, 15/15, 29/29, 42/42, drafts and selector slots 100% equal (en, ru, math).
- `tools/test_gqa_moe.py` 12/12, `app/bridge/undertow_bridge.mm` `-fsyntax-only` clean.
- Greedy output: drafts are only proposals, every emitted token is the verifier's argmax. Found while checking: the
  CLI's T=1 reference prefills token by token while every speculative mode uses wide prefill, so comparing against it
  flags differences from token 0-1 for MTP as well (also on the unmodified D28 build). Against a T=1 run with the same
  wide prefill (`UNDERTOW_BATCHED_PREFILL=1`), 29 of 64 runs (mtp + dflash 3/5/7, 4 prompts, 4 budgets) are identical
  for 96 tokens; the rest diverge later (token 7-95), MTP at the same kind of positions as DFlash2. Cause: the
  `T = 2..8` verifier kernels sum in a different order than T=1, and with Q8 KV and 40 layers the drift reaches
  top-2 margins of 0.01-0.85 logits. This is a property of the D28 verifier, not of any drafter; a bit-exact
  verifier is its own task.

### 4. Speed (Mac Studio, `qwen4-turbo.q4mob`, 96 tokens, `UNDERTOW_NO_PROFILE_SAVE=1`)

Caveat: an unrelated ML training job kept the Studio GPU at 94-100% for the whole session, so absolute numbers are
~25% below D28 (T=1 RAM 44 vs 58 tok/s). Modes ran back to back per prompt so the comparison is paired.

decode tok/s, `T=1 / mtp / dflash d3 / d5 / d7` (mtp d=3 at 8192, d=2 below):

| cache (fp T=1 / dflash) | en | ru | table | math |
|---|---|---|---|---|
| 8192 (15.1 / 15.3 GiB) | 44.2 / 64.1 / 51.2 / 40.5 / 40.7 | 43.8 / 53.4 / 34.5 / 22.9 / 19.1 | 43.5 / 50.0 / 50.2 / 39.0 / 29.5 | 44.3 / 66.7 / 65.2 / 53.5 / 53.6 |
| 2048 (5.2 / 5.5 GiB) | 20.8 / 25.9 / 26.4 / 20.8 / 19.7 | 24.6 / 27.2 / 18.3 / 13.6 / 11.4 | 20.2 / 22.1 / 21.1 / 18.5 / 14.0 | 20.4 / 27.5 / 29.8 / 26.2 / 25.4 |
| 1024 (3.5 / 3.8 GiB) | 16.4 / 20.4 / 10.9* / 16.1 / 15.3 | 19.0 / 22.0 / 14.2 / 10.1 / 8.5 | 15.3 / 18.1 / 18.6 / 10.4 / 8.8 | 16.2 / 24.2 / 26.5 / 22.2 / 21.3 |
| 768 (3.1 / 3.4 GiB) | 15.4 / 20.6 / 19.4 / 14.9 / 14.4 | 18.1 / 20.9 / 15.1 / 9.3 / 7.8 | 14.6 / 17.3 / 18.0 / 13.7 / 10.2 | 14.8 / 20.7 / 23.0 / 19.8 / 18.8 |

(*) single outlier run (io 57 ms/tok vs ~30 in its neighbours).

Tokens per step reach 5.59 (math, d7) and 4.32 (en, d7) against 2.4-3.4 for MTP, but speed does not follow:

- Drafter time 5.5-10 ms/step (target 1.5-3). Profiled: context append 0.6 ms, 5 layers ~4 ms (dispatch-bound, ~75
  small kernels), target `lm_head` on 7 rows 3.9 ms with 4-row passes, 2.3 ms with 32x32 MMA (now the default for
  the head; MMA on the small layer matrices was slower, 8.3 ms, and is off).
- Wider verify costs more than it returns: at `T = 6..8` every rejected draft still routes 8 experts per layer, so
  cold-NVMe io grows from ~30 to 45-80 ms/tok, and in RAM `T >= 5` leaves the 1-CB all-hit path for `spec_wide`.
- Acceptance per draft is lower than MTP's except on math and tables (ru 31% vs 63%, en 67% vs 83% at d3).

Net: DFlash2 d3 wins on math (768: 23.0 vs 20.7 MTP, +11%; 1024: +9%; 2048: +8%), ties on tables, loses on English
(-6%) and Russian (-28%). MTP stays the default; `--dflash` is opt-in.

### 5. Next levers, in order of measured weight

1. Adaptive width per step from the selector score and running acceptance (fall back to d1-d3 or to MTP when the
   drafter is unsure); this alone turns ru/en from losses into ties and keeps the math wins.
2. 1-CB all-hit fast path for `T = 5..8` (RAM), and miss-aware drafting on cold NVMe (stop the draft at a token
   whose experts are not resident).
3. Drafter kernels: fuse norm+conv+rope, one dispatch per projection pair, FlashHead vocabulary for the draft head;
   expected ~2-3 ms/step.
4. Bit-exact verifier (`T = 2..8` kernels summing in T=1 order) if strict token parity across modes is required.

## D30. Multi-slot serving, Stage 1: B independent sequences in one batched forward, bitwise the same as alone

Goal: serve 5-10+ parallel agents (or users) from one process on Apple Silicon without changing any agent's answer,
and raise total tokens per second by reading weights and experts once for the whole batch. Stage 1 of four
(engine; then prefix forking + memory reclaim + eviction A/B + speculation governor; then an HTTP server; then
release). This entry covers Stage 1 only.

### 1. What was built

- `Engine::slots_init / slot_prefill / decode_batch / slot_reset / slot_pos` (`engine/q4mob_engine.h`). A slot owns
  its position, PLE history, PLE conv state, GDN conv + recurrent states and KV cache (one bank, sized like the
  engine's own state: 34.3 MiB per slot on `qwen4-turbo` at a 113-token window, 30 MiB of it the FP16 GDN state).
  Weights, the expert cache, scratch and the command queue are shared.
- Prefill binds the slot into the engine's single-sequence state by swapping buffer pointers (no copies) and runs
  the existing wide prefill unchanged; the tail shorter than 5 tokens runs as T=1 steps, so no second state bank
  is needed.
- `decode_batch` runs one token for each of up to 16 slots per forward (more run in groups of 16):
  stateless work (norms, hyper-connections, projections, router, shared expert, lm_head) runs once over all rows;
  each stateful kernel (PLE conv, GDN conv + recurrence, RoPE at the row's own position, KV write, attention over
  the slot's own cache) is the exact T=1 kernel bound to that row's slices and that slot's buffers. Measured: these
  per-row dispatches cost nothing visible at B=8 (step time unchanged with them skipped).
- Routed experts go through the expert-grouped prefill MoE kernels: an expert picked by several slots is read once
  (RAM or NVMe) for all of them. Miss reads are issued in ascending file offset.
- Routing runs on the GPU in every batched step (`gpu_rows_route`: top-k with the same math as
  `gpu_router_resolve`, then the expert-grouped pair lists and the indirect grids of the MoE waves). When every
  expert is resident (Studio, cache >= 8192 with the dual arena), the whole step, 40 layers and routing included, is
  one command buffer (`forward_rows_allhit`); otherwise the per-layer path reads the GPU's routing back, so both
  paths give the same experts and weights bitwise and a slot's tokens do not depend on what was resident.
- Embedding and PLE rows (uncached preads, 17 per token) are read for all rows in parallel: one after another they
  cost 14.5 ms per step at B=8, in parallel 2-4 ms.
- CLI: `--batch N` with `--prompts-file F` (one prompt per line) or `--ids-list "a,b;c,d"`, `--batch-ref` (every
  slot decoded alone first, then all together, compared token by token), `BATCH_RESULT` line. Diagnostics:
  `UNDERTOW_ROWS_HASH=1` (FNV hash of every logits row, alone vs together), `UNDERTOW_ORACLE` (slot 0 is fed a
  reference continuation and its argmax is scored), `UNDERTOW_ROWS_NO_ALLHIT=1`, `UNDERTOW_NO_LBA_SORT=1`.
- `tools/test_gqa_moe.py`: every case also decodes B=4 slots with different prompts (5-20 tokens) together and
  checks each against the Python reference for its own prompt and against itself decoded alone.

### 2. Exactness: the batch must not change any slot's answer

The requirement is that a slot gives the same tokens alone and next to 7 other agents. Measured, step by step:

| Batched matmul kernels | Logits alone vs together (qwen4-turbo, B=4..10) | Cost at B=8 (GPU busy per step) |
|---|---|---|
| existing 4-row `tn` kernels | rows in float4 lanes .x/.y bitwise equal, lanes .z/.w differ; tokens diverge at 23-33 | 71 ms |
| `tn` in 2-row passes | bitwise equal | 107 ms |
| 32x32 MMA (`qmm_*_pf`) for every row count | bitwise equal | 145 ms (131 ms already at B=1) |
| **new rows kernels, 1 weight read per 8 rows** | **bitwise equal (B=3, 8, 10; RAM and cold NVMe)** | **58 ms** |

The lane finding was isolated by forcing every width except one into single-row passes: each of Q4, Q6, Q8 and
BF16 alone reproduced it, and with all of them single-row every slot was bitwise equal, which also cleared the
expert-grouped MoE kernels (a pair's lane there does not matter). The rows kernels (`qmv_q4/q6/q8_rows`,
`mv_bf16_rows`) run the same unconditional scalar code for every row and are specialized by a Metal function
constant for 1, 2, 4 or 8 rows; the specializations agree bitwise with each other.

Against the engine's own single-sequence T=1 path (different kernels, so not bitwise): with slot 0 fed the T=1
run's tokens, its argmax agreed on 61/62 (Russian) and 62/62 (math) steps. A free-running Russian answer of the
aggressive `turbo` bundle can fall into a short loop ("ilaila") on either path once the trajectories part; that is
trajectory sensitivity of this bundle, not a batching error.

Synthetic suite: 16/16 (the 12 existing + 4 new B=4 checks), every slot equal to the reference.

### 3. Speed (Mac Studio M3 Ultra, `qwen4-turbo.q4mob`, 10 different prompts, 32 new tokens)

Caveat: an unrelated training job held the Studio GPU at 94-98% for the whole session (as in D29); absolute
numbers are below an idle machine, comparisons are back to back.

Aggregate tok/s (all slots together), 31 decode steps after per-slot prefill. Reference rows are the existing
single-sequence paths on the same model and cache. fp = process footprint.

| Expert cache | B=1 | B=4 | B=8 | B=10 | legacy T=1 | legacy MTP | fp at B=10 |
|---|---|---|---|---|---|---|---|
| 10496 (all in RAM) | 50.7 | 93.3 | 117.3 | **121.7** | 44.3 | 60.7 | 15.44 GiB |
| 2048 | 19.8 | 26.7 | 28.7 | **30.9** | 23.1 | 28.2 | 5.67 GiB |
| 1024 | 16.2 | 19.5 | 21.7 | 22.5 | 18.6 | 23.3 | 3.98 GiB |
| 768 | 14.9 | 17.4 | 14.9 (*) | 20.7 | 15.9 | 22.0 | 3.56 GiB |

(*) single outlier run (io 451 ms vs 388 ms at B=10, embed/PLE 6.9 ms vs 2.5 ms), consistent with the contended GPU;
not re-measured.

Earlier sweep in RAM: B=16 133.2 tok/s. Swapouts were 0 in every run; slot state is 34.3 MiB per slot.

Reading:
- In RAM the step is GPU-bound and one weight read serves up to 8 rows: B=10 gives 2.0x the best single-sequence
  path (MTP) and 2.7x plain T=1, about 12 tok/s per agent. The rows path also makes B=1 faster than legacy T=1
  (50.7 vs 44.3), because it is one command buffer with GPU routing.
- With the expert cache on NVMe the step is SSD-bound (io is 75-80% of the step at B>=4). Batching helps only through
  expert dedup (8 slots x 8 experts = 64 requests become 49.7 unique per layer), and the hit rate falls as the
  working set grows (cache 1024: 67% at B=1, 37% at B=8). Aggregate stays near the MTP single-sequence number
  (cache 2048: +10%, cache 1024/768: -4..6%). The rows path also lacks the IO/compute overlap that legacy T=1 has
  (`pipelined`), which is why B=1 is behind legacy T=1 at small caches. Both are Stage 2 levers (eviction policy
  A/B at B=8, overlapping miss IO with the dense pass).

LBA-sorted miss reads (cache 1024, B=8, paired back to back, 2 reps):

| | rep 1 | rep 2 | mean | io ms/step (mean) |
|---|---|---|---|---|
| sorted by file offset (default) | 21.62 | 21.09 | 21.36 | 293.7 |
| unsorted (`UNDERTOW_NO_LBA_SORT=1`) | 21.31 | 20.02 | 20.67 | 304.1 |

+3% with lower io in both pairs; a small but consistent win, so sorting stays on. It costs one sort of at most a
few hundred entries per layer.

### 4. What was deliberately left out of Stage 1

- Decode rows riding on a prefill chunk in the same forward (piggybacking): a new slot's prefill runs between decode
  steps. Mixing would also change the dense kernels of the decode rows unless the prefill rows run their own pass,
  so the gain is limited to shared expert reads; it waits for a measured need.
- Paged / shared KV and prefix forking, elastic RAM return, eviction policy A/B at B=8, the speculation governor
  (MTP stays the single-sequence default; batched decode drafts nothing), the HTTP server: Stages 2-3.
- 16-row passes (one weight read for B=9..16) and fused per-row stateful kernels: the step is GPU-bound in RAM, so
  the next measured lever is the dense pass and the MoE waves, not the per-row dispatches.

## D31. Multi-slot serving, Stages 2-4: prefix store, forks, elastic slots, speculation governor, HTTP server

Builds on D30 (exact batched decode of B slots). Goal: serve a swarm of agents from one process on one Mac with
no change to any answer. All numbers: Mac Studio M3 Ultra, `qwen4-turbo.q4mob`, the GPU shared with an unrelated
training job as in D30, so absolute rates are below an idle machine and comparisons are back to back.

### 1. Cold NVMe: what limits it, and why the eviction policy stays

The batched miss path already overlaps the shared expert and the resident-hit wave with the SSD reads of the same
layer (D30). To find the real limit, `UNDERTOW_ROUTE_TRACE` dumps the distinct experts of every batched layer and
an offline simulator replays the trace through each policy (same pinning and admission rules as the engine; its
35.0% hit rate reproduces the engine's measured 36.0%).

| Policy (cache 1024 = 884 hot + 222 cold slots) | Hit, B=8 | Miss MB/step, B=8 | Hit, B=10 |
|---|---|---|---|
| LRU | 0.0% | 3088 | 0.0% |
| LFU with admission (current) | 35.0% | 1894 | 33.0% |
| decay-LFU, halve every 16 steps (best of 4/8/16/32) | 35.6% | 1871 | 33.0% |
| Belady with bypass (clairvoyant bound) | 47.9% | 1449 | 43.5% |

A working set of ~2000 experts per step against 1106 slots: no online policy can gain more than a fraction of
the 23% that even the clairvoyant bound offers, and decay-LFU gains 0.6 points. The current policy stays. 1.9 GB
of misses per step at the SSD's ~7 GB/s is ~270 ms, against 290-300 ms of measured io: the step runs at the
SSD's physical limit. The remaining non-IO share of the step is ~22%, the ceiling for an L+1 prefetch, minus the
reads its wrong predictions would waste; not built (section 6). The real NVMe lever turned out to be speculation
for a lone request (section 4).

### 2. Prefix store and forks (exact)

Anchors are copies of a slot's state (PLE, GDN conv + recurrent, KV rows, MTP KV) at canonical prefill chunk
boundaries b (multiples of the 128-token prefill chunk). The key is tokens [0, b] (the token after b is included,
because the MTP KV row b-1 was primed with it). A prefill that restores anchor b and continues from b runs the
same chunks as a cold prefill, so the result is bitwise the same with or without the store, which the tests
check. Per prefill at most two anchors are written: the last boundary of the prompt (repeats, follow-up turns)
and the last boundary of the longest prefix shared with a recent or queued prompt (`prefix_hint`). Budget
`UNDERTOW_PREFIX_STORE_MIB` (default 1024), least recently used evicted. A fork copies one slot's whole state
into others (`slot_fork`), so K branches cost one prefill.

| Check (3.5K-token shared prefix, B=4) | Result |
|---|---|
| time to first token, cold prefill / restored anchor (3328 tokens) | 13.5 s / 0.68-0.75 s |
| logits with the store vs a cold run (UNDERTOW_ROWS_HASH) | bitwise equal 4/4 |
| fork of a 3497-token state into 3 slots | 3.5-6.5 ms each, outputs equal a cold run 4/4 |
| synthetic suite: 300-token prefix restored (hit 256) and fork, against the Python reference | PASS |

Forks and restores copy (a few ms); sharing KV pages in place would only save RAM and needs paged attention
kernels, so it waits for a memory-bound case (section 6).

### 3. Elastic slots

Slot buffers now sit on anonymous VM (`newBufferWithBytesNoCopy`), so `slot_release` really returns their pages
with `MADV_FREE_REUSABLE`; reset zeroes only the recurrent states, so a new slot touches KV pages only up to the
length it uses. Snapshots live in their own mappings (`VmAlloc`), freed with munmap.

| Footprint (4 slots, ctx 3.5K) | Before the change | After |
|---|---|---|
| release all slots | 0 MiB returned | 265 MiB returned |
| clear the prefix store (5 anchors, 336 MiB) | 0 MiB returned | 325 MiB returned |

### 4. Speculation governor (measured crossover)

Slots now own MTP KV too; `slot_spec_step` binds a slot and runs the exact T<=8 speculative step. Its tokens are
identical to the single-sequence `--mtp` path (40/40), and 4 slots taking turns match their solo runs 4/4. Row
decode does not advance the MTP head, so a slot that was decoded in a batch stays in batched mode.

| Aggregate tok/s | B=1 | B=2 | B=4 |
|---|---|---|---|
| RAM, batched rows | 67.5 | **110.3** | **103.7** |
| RAM, MTP slots taking turns | **75.5** | 68.6 | 58.0 |
| cache 1024, batched rows | 17.8 | **21.1** | **19.6** |
| cache 1024, MTP slots taking turns | **24.6** | 18.4 | 14.4 |

MTP wins only for a lone request (+12% in RAM, +38% on NVMe, where it reuses each expert read for several
tokens); from two requests up, batching wins. Default `--spec-max-b 1`: a greedy request that arrives alone is
prefilled with MTP priming and decodes speculatively until a second request arrives.

### 5. `tools/undertow_serve.mm`

Endpoints: `POST /v1/chat/completions` (OpenAI, SSE, `n`, usage with `cached_tokens`), `POST /v1/messages`
(Anthropic SSE events), `POST /v1/parallel` (one prefill, K forked branches), `GET /health`, `/v1/models`,
`/v1/metrics`. Per-request temperature / top_p / top_k / seed / stop (exact sampling: the nucleus is searched in
the top 4096 tokens and falls back to the full sort when they do not reach top_p), TCP_NODELAY, a dropped client
cancels its slots at the next step. One engine thread: each iteration it prefills one 128-token piece of the
waiting request with the shortest prompt (`slot_prefill_some`), then decodes all live slots in one batched
forward. The chat template is built from the tokenizer and checked against the CLI's at startup; the first
version looked special tokens up by name, got -1 for `<|im_start|>` and `<think>`, and fed them to the model;
the server now reads them off the reference template and refuses to start if any is unknown.

Stress test (`tools/serve_stress.py`, 10 clients: 6 OpenAI streams, 2 streams with a 3.5K shared system prompt
(OpenAI and Anthropic), one `/v1/parallel` n=3 at temperature 0.8, one client that drops after 5 chunks; 10 slots):

| | Whole prompt per request (first version) | Pieces interleaved with decode |
|---|---|---|
| time to first token, short prompts | 15.7 s | 0.4-2.7 s |
| time to first token, 3.5K shared prompt (cold / restored) | 15.6 s | 19.2 s / 17.8 s |
| decode rate of the engine under load (RAM) | | 128.7 tok/s |
| dropped client: cancelled, every slot released | yes | yes |
| text alone vs under load, 6 greedy streams (`--spec-max-b 0`) | 6/6 identical | 6/6 identical (64 and 32 tokens) |

Wall time of the RAM stress run is 21.4 s, of which the engine spent 16.2 s in prefill (two cold 3.5K prompts
under the contended GPU) and 5.1 s in decode. The same run at cache 1024 (before the template fix) completed
with every slot released in 94.7 s, prefill-bound on cold experts.

### 6. Left out deliberately

- Sharing KV pages in place (refcounted 16-token pages): forks and restores copy in milliseconds; in-place sharing
  only saves RAM and needs paged attention kernels.
- L+1 expert prefetch in the batched miss path: ceiling ~22% at cache 1024 minus wasted reads (section 1).
- Drafts inside the batch (B slots x drafts rows): would combine the two winners of section 4; needs per-slot
  MTP in the rows path.
- Prefill rows riding in the same forward as decode rows, HTTP keep-alive, Prometheus text format, more than 16
  slots (one batched forward holds at most 16 rows).

## D32. Vector 1: Qwen3-Next-80B-A3B on the universal NVMe-MoE engine

Full decision record and measured tables: [docs/d32_v1_80b.md](d32_v1_80b.md).
Summary: universal stdlib packer (`tools/pack_universal_moe.py`), bit-exact fused GDN projection splitting, `silu`
GDN output gate, data-driven `chat_format.json`, and `tools/test_qwen3_next.py`. Packed
`Qwen3-Next-80B-A3B-Instruct-4bit` (48L, 512E, top-10, 1.1 GiB resident backbone) in 41 s; exact parity with MLX
reference and 14-19 tok/s off cold SSD at ~5 GiB RAM (0 swap).

## D33. Vector 2: Cold SSD speed and quality breakthrough (GPTQ/MSE cold tail + traffic-sized dual arena)

Full decision record and measured tables: [docs/d33_v2_cold_ssd.md](d33_v2_cold_ssd.md).
Summary: MSE-optimal cold quantizer (`tools/cold_quant.py`), damped GPTQ/LDLQ cold tail (`tools/cold_gptq.py`),
balanced calibration profile (`tools/calib_profile.py`), unclamped traffic-sized dual arena, optional `fmt 2` Q2
down kernels, `tools/undertow_eval.mm`, and SSD byte counters. At the exact same 3.3 GiB RAM (7.4% hot vs 35%
turbo), held-out KL improved 0.186 -> 0.153, perplexity delta dropped 3x (+0.363 -> +0.112), SSD bytes/tok fell
26-38% (223 -> 165 MB/tok), and decode gained +12-29% at B=1 and +25-44% at B=4/8.

## D34. Vector 3: 1-to-1 OpenAI Chat, OpenAI Responses and Anthropic Messages on `undertow_serve`

Full decision record and measured tables: [docs/d34_v3_serve_api.md](d34_v3_serve_api.md).
Summary: modular header-only protocol stack (`tools/serve/json.h`, `tools/serve/json_grammar.h`,
`tools/serve/qwen_protocol.h`) wired into `tools/undertow_serve.mm` with `prefix_store_covered()` accounting,
streaming tool calls, separated reasoning/thinking, byte-level JSON Schema constrained decoding, `/v1/responses`
with `previous_response_id` on Prefix Store, Anthropic `cache_control` and `/v1/messages/count_tokens`, auth,
queue limits, 41 model-free unit tests (`tools/test_serve_unit.cpp`), and live e2e tests (`tools/test_serve_api.py`)
verified against official `openai` and `anthropic` SDKs.
