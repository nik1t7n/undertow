# Stage 1 results: real Qwen4-35B-A3B with MTP on the M5 (16 GiB)

Date 2026-12-09. Engine `engine/` at c316c60, CLI `tools/undertow_cli.mm`, script `stage1/run_modes.sh`,
parity `stage1/parity.py`. Rationale for every engine change: `docs/decisions.md` (D1-D6).

## Bundle

Downloaded from HuggingFace (mlx-community/Qwen4-35B-A3B-oQ4e-mtp @ b2ba2a33, 35.2 GB, ~11 MB/s) and packed shard by
shard as each arrived (`tools/pack_incremental.py`, each tensor written at its final offset, shard deleted after),
so the laptop never held source and bundle together. Result 32 GiB at `~/undertow-data/qwen4-35b-a3b.q4mob`.

Verification against the Studio bundle (sha256 of all four files, then per-tensor / per-layer sha1,
`tools/region_diff.py`): embed.bin and ple.bin identical; resident.bin and experts.bin differ in exactly the 67 MTP
tensors and the MTP expert layer. Cause: HF commit b2ba2a33 "Update MTP weights (1207)" on 2026-12-07; Studio has
the 2026-12-04 upload. Studio got a copy-on-write clone patched with the new MTP tensors fetched by HTTP range
(`tools/fetch_tensors.py`, 486 MiB instead of 15 GB of shards): `/Volumes/DEV_TEST2/dev_test2/undertow/
qwen4-35b-a3b-mtp1207.q4mob`, identical to the laptop bundle in every region. The iPhone session's original bundle
is untouched.

The new MTP head accepts more (Studio, 1024 slots): tokens per verify step chat_code 2.82 -> 3.02, chat_en
1.90 -> 2.31, chat_ru 2.12 -> 2.12.

## Parity

- MLX reference prompt (ref_trace.json): M5 and Studio both produce `Paris<|im_end|>`, top-1 logit 33.75 in MLX.
- M5 vs Studio, same engine and mode, 128 greedy tokens, chat_en / chat_ru / chat_code: 18 of 18 runs identical
  (512, 1024, governor; T=1 and MTP).
- MTP vs T=1 on the same machine: identical except at near-ties (top-2 gap <= 0.13 logits), caused by the T=4
  chunked prompt prefill and verify reducing in a different order; oracle-draft and batched-prefill experiments
  in D6.

## Three memory modes on the M5 (decode tok/s, 128 tokens, mean of 3 prompts)

| mode | footprint | T=1 | MTP | hit T=1 | hit MTP | swap |
|---|---|---|---|---|---|---|
| 512 slots | 3.15-3.21 GiB | 11.0 (10.3-12.2) | 12.7 (11.3-13.6) | 41-57% | 32-47% | 0 |
| 1024 slots | 4.00-4.06 GiB | 13.1 (12.4-14.4) | 14.3 (13.1-15.3) | 61-74% | 45-59% | 0 |
| governor (cap 2048) | 2.57-2.63 GiB | 8.6 (8.2-9.2) | 10.4 (9.8-10.8) | 20-31% | 12-20% | +638/-40/+203 MiB T=1, ~0 MTP |

Studio reference, 1024 slots: T=1 21.6 / 18.3 / 17.8, MTP 16.6 / 18.1 / 17.6 (en / ru / code).

512 + MTP is after the working-set policy fix (D1); before it LRU thrashed to 0% hits: 8.7 / 9.9 / 9.9.

Conditions: the laptop was under memory pressure (level 1-2, 6.2-7.1 GB swap in use by other apps) and its GPU was
shared with the Claude UI and WindowServer (30-40% CPU). An all-hit replay ran 47.5 ms/token with both the Stage 0 and
the Stage 1 engine at this time versus 36-38 ms earlier in the day, so absolute numbers are ~25% below a calm
machine; A/B comparisons were interleaved and stay valid. Memory bandwidth itself measured 111-115 GB/s.

## Where the GPU time goes (all-hit replay, real weights, 2048 slots)

| | now (contended) | earlier (calmer, sparse dense weights) |
|---|---|---|
| wall per token | 47.5-48.4 ms | 36.0-37.7 ms |
| GPU executing (sum of command buffers) | 39.1-40.3 ms | 27.2-27.8 ms |
| idle between command buffers | ~8 ms | ~9-10 ms |
| CPU<->GPU round trips per token | 42 | 42 |
| CPU routing + cache resolution | 0.10 ms | 0.07 ms |

Real versus sparse dense weights at the same moment: 47.6 vs 45.8-48.9 ms, i.e. no data effect. The ~8-10 ms of
idle is the stable part: 42 synchronous round trips per token (router readback per layer). That is the Stage 2
target. The "GPU executing" figure includes time the GPU is sliced to other apps, so it moves with machine load.

## MTP on the M5

MTP halves GPU time per token (48 -> 24 ms at T=1 vs MTP) but verifying up to 4 tokens needs the union of their
experts, 550-710 distinct (layer, expert) pairs per step instead of 320, so disk reads per token grow (1024 slots,
chat_en: 28.5 -> 42.6 ms). Net gain on the M5 is +9-16%; the same effect makes MTP slower than T=1 on chat_en on
Studio. Levers: GPU-side routing (Stage 2) shrinks the GPU part further, while draft-aware prefetch and larger caches
attack the IO part.

## Governor

Under real pressure (level 2 reached during the runs, other apps swapping) it shrank 2048 -> 128 slots in 6-8 steps
and never grew back (reclaimable memory stayed under the 1.5 GiB headroom). It kept our footprint at 2.6 GiB, but it
cost ~35% speed against fixed 1024 slots, which in the same window did not swap. Tuning (grow on calm pressure level
instead of free+reclaimable, react to our own growth rather than system-wide swapouts) is on the later list.

## Later (deliberately not done in Stage 1)

- Governor growth rule and sensitivity to other processes' swap.
- Adaptive LRU/LFU near the boundary (1024 slots with MTP: winner depends on the text, +10% / -4%).
- Bit-identical T=1 and T=4 kernels (costs T=4 speed; only matters for near-ties).
- 2048 fixed slots with MTP and longer generations; document-length prompts on real weights.
