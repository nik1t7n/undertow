# Stage 0: Silicon & MoE truth probe (2026-12-09)

Scope agreed with Nikita: Qwen4-35B-A3B only (other models, llama.cpp baseline and generalisation of the
prefetcher wait for a later stage). Machines: MacBook Pro M5 (Mac17,2, 16 GiB, APPLE SSD AP0512Z, 4P+6E),
Mac Studio M3 Ultra (traces only).

## Method

1. Routing traces. The q4mob engine (copied to `ref/q4mob`, see `ORIGIN.txt`) runs on Studio at T=1 without MTP
   and writes every routing decision (`UNDERTOW_TRACE`). Six prompts: three chats (EN, RU, code; ~60-77 token
   prompt + 768 generated) and three long documents (code 9.8k, EN 8.9k, RU 7.6k tokens + 256 generated).
   Tool: `stage0/trace/trace_main.mm`.
2. Raw silicon on M5: `stage0/probe/probe_io.mm` (random aligned reads from a 17.30 GiB incompressible file the
   size of `experts.bin`; pread F_NOCACHE vs MTLIOCommandQueue; Metal read bandwidth over 2.25 GiB; page-cache
   residency via mincore).
3. Cache policy simulator: `stage0/sim/cache_sim.cpp` (LRU, the engine's scan-resistant LFU, static oracle).
4. Batch union analysis: `stage0/sim/union.py` (distinct experts per layer for T consecutive tokens).
5. Live replay on M5: `stage0/probe/replay_main.mm` runs the real engine (real kernels, real LFU pool, real
   MTLIO) with router decisions replaced by the recorded traces (`UNDERTOW_REPLAY`). The bundle is a stand-in:
   `experts.bin` is real incompressible data of the exact size, `resident/embed/ple.bin` are sparse files of the
   exact size (resident is still copied into RAM, so footprint is real; embed/ple reads hit holes, about 1-2 ms
   per token of real work is missing). Tokens are meaningless, timing, IO and memory are real. T=1 only: MTP
   cannot be replayed because acceptance depends on real weights.

## Measured on M5

| What | Number |
|---|---|
| Metal read bandwidth | 111 GB/s median (128 best), 22 ms per pass over the 2.25 GiB skeleton |
| pread F_NOCACHE, 1.77 MB random | 3.8 GB/s 1 thread, 6.5 GB/s 4 threads, worse at 8-16 |
| MTLIO, 1.77 MB random | 3.3 GB/s 1 per command buffer, 5.4 at 8, 6.4 at 16, 7.0 at 32 |
| Page cache after 60 GB MTLIO reads | +2.1 GiB without F_GLOBAL_NOCACHE, 0 with it (same GB/s) |
| Sequential write F_NOCACHE | 0.46 GB/s (machine under memory pressure, not a decode factor) |

Live replay (chat traces, prefetch K=9 emulated at the iPhone-measured 91.1% precision):

| Expert slots | Footprint | tok/s | IO ms | GPU+CPU ms | Hit | Swap delta |
|---|---|---|---|---|---|---|
| 512 | 3.28 GiB | 12.1 | 29.0 | 53.5 | 40% | 0 |
| 1024 | 4.13 GiB | 14.3 | 25.4 | 44.8 | 55% | +267 MiB |
| 1024, no prefetch | 4.12 GiB | 10.0 | 49.1 | 51.3 | 58% | +1990 MiB (first run) |
| 2048 | 5.81 GiB | 18.2 | 14.8 | 40.2 | 73% | +680 MiB |
| all hits (no IO) | 3.28 GiB | 26.4 | 0 | 37.9 | 100% | 0 |

Idle control: 0 swapouts in 40 s. Thermal reached "fair" within about 50 s at 1024-2048 slots.

## Cache policy (simulator, hit % on decode after warm-up)

| Slots (GiB) | chat EN+RU+code LRU / LFU | RU doc decode LRU / LFU |
|---|---|---|
| 512 (0.84) | 47.5 / 45.6 | 43.0 / 37.9 |
| 1024 (1.69) | 65.8 / 61.0 | 61.1 / 55.0 |
| 2048 (3.38) | 81.6 / 78.0 | 79.6 / 74.9 |
| 4096 (6.75) | 93.6 / 92.7 | 93.9 / 92.9 |

Decode after the EN doc (8.9k prompt): LRU/LFU 42.8/40.4, 61.9/57.7, 78.7/77.0, 93.4/93.2 at 512/1024/2048/4096.
Decode after the code doc (9.8k prompt): 47.1/44.2, 64.9/60.0, 82.3/76.9, 93.9/91.2. Batch of 2048 prompt tokens:
229-231 distinct experts per layer for code and EN (816-820 tok/s IO-bound), 4096 tokens: 1556-1570 tok/s.

Below 320 slots (one token's working set, 40 layers x 8) LRU is 0% (Belady cyclic thrashing) and LFU is the only
working policy, which is why it was right for the iPhone. At 512+ slots LRU beats LFU by 2-6 points: adjacent tokens
reuse experts, recency wins once a whole token fits.

## Batches (union of experts per layer, RU doc prompt)

| Tokens per batch | Distinct experts / layer | Per token | GB read per batch | IO-bound tok/s at 6.5 GB/s |
|---|---|---|---|---|
| 1 | 8.0 | 8.0 | 0.57 | 11 |
| 2 | 13.0 | 6.5 | 0.92 | 14 |
| 4 | 21.0 | 5.2 | 1.48 | 18 |
| 512 | 187 | 0.37 | 13.3 | 251 |
| 2048 | 223 | 0.11 | 15.8 | 843 |
| 4096 | 235 | 0.06 | 16.7 | 1598 |

(cold, no cache; the cache only helps further)

## Decisions and why

1. macOS IO path: keep MTLIO, mark the experts file F_GLOBAL_NOCACHE. Without it MTLIO fills the unified buffer
   cache (measured), which breaks the "no page cache growth" promise. pread F_NOCACHE with 4 threads is an equal
   alternative (6.5 GB/s) if MTLIO ever misbehaves.
2. Cache policy for laptop budgets: recency-based with scan protection (LRU or ARC-style), not pure LFU. LFU stays as
   the policy for pools below ~320 slots (phones).
3. Bug to fix in the engine: prefetched experts are served from transient staging and never admitted to the pool.
   With a perfect predictor the hit rate collapses to 4.9% and speed drops to 11.4 tok/s (vs 14.3 at 91%).
   Prefetched experts must go through admission.
4. The bottleneck on M5 is the GPU path, not the disk: 37.9 ms/token with zero IO vs a bandwidth floor of about
   27 ms (22 ms skeleton + 5 ms cached experts). At 2048 slots disk is 14.8 ms and mostly overlapped.
5. Memory budget must follow live memory pressure, not a fixed 5-6 GiB: on this machine under normal load
   3.3 GiB caused no swap, 4.1 GiB caused +267 MiB, 5.8 GiB +680 MiB.
6. Long prompts: expert-major prefill with 2048-4096 token chunks makes the disk side ~0.8-1.6k tok/s (estimate from
   traces and measured SSD speed); GPU prefill throughput is still unmeasured.

## Not done on purpose

Other models (Qwen3-30B-A3B, Qwen3-Next-80B-A3B), llama.cpp over-RAM baseline, prefetcher generalisation to standard
MoE, MTP on M5 (needs the real 32 GiB bundle on the laptop), GPU prefill throughput.
