# D33. Undertow V2 Cold SSD: fewer SSD bytes per token at 3.3 GiB, with better quality

Goal: raise decode speed of `qwen4-turbo.q4mob` with the expert cache on the NVMe SSD at a 3.3 GiB process budget
(`--cache 768`), with no loss of answer quality against the shipped bundle, no extra RAM, and every change generic
(any q4mob MoE, any Apple Silicon). All measurements on the Mac Studio M3 Ultra. Two other sessions shared the
machine (CPU load 20-34 during most of the work), so tok/s is noisy; SSD MB per token, which does not depend on
contention, is reported next to it and is the primary speed metric for decisions.

## 1. Where the time goes (measured)

| quantity | value |
|---|---|
| turbo, cache 768, B=1 MTP d=2 | 19.8 tok/s RU, 19.4 EN, 16.4 at 512-token context (idle machine) |
| all experts in RAM (cache 10496) | 57.5 tok/s, GPU 11.5 ms per step |
| SSD traffic per token (turbo, cache 768) | 187-266 MB, 134 reads, 58% of reads are cold experts |
| SSD rate while reading | ~5.2 GB/s peak, 2.86 GB/s averaged over the step |
| cache hit rate (turbo, cache 768) | 34-50% |

Decode at 3.3 GiB is bound by bytes read from the SSD per token. Each cut in MB/token is a direct cut in step time;
GPU work is a third of the step. So the plan was: make each expert smaller where quality allows, and fit more of
them into the same RAM.

## 2. What was built

1. **MSE-optimal cold quantizer** (`tools/cold_quant.py`). The cold format (H128-rotated Q2 gate/up, Q3 down, gs64,
   BF16 scale+bias) was packed with min-max rounding. An affine fit with a clip search plus alternating least
   squares halves the Q2 weight error (relative error 0.202 -> 0.105) and cuts Q3 error by a quarter (0.037 ->
   0.028). Same bytes, same kernels, so free quality.
2. **GPTQ/LDLQ for the cold tail** (`tools/cold_gptq.py`, `repack_experts.py --gptq-calib`). Activations come from
   the engine itself (`UNDERTOW_MOE_DUMP`) on 10 calibration prompts (RU, EN, Rust, TS, SQL, math, structured text;
   `tools/calib_prompts`), 3803 tokens per layer. Per-expert Hessians are shrunk toward the layer Hessian
   (n0=256), the down projection uses its real input silu(Wg x)*(Wu x). Damping 1.0 (relative to mean diagonal)
   was chosen on held-out prompts: it beat MSE in every tested layer (output error L5 0.042 vs 0.068, L20 0.058 vs
   0.071, L35 0.037 vs 0.066), while damping 0.01 overfit (in-sample 0.011, held-out 0.092, worse than MSE).
3. **Fewer hot experts.** With a better cold tail, the hot Q4 share drops from 35% (turbo) to 7.4% (5% by profile
   plus the MTP layer, which stays fully Q4). Average expert size falls, so the same 3.3 GiB holds more experts.
4. **Balanced hot profile** (`tools/calib_profile.py`). The hot set is picked from calibration routing with each
   prompt weighted equally, instead of the live profile saved from whatever the machine happened to run. Slightly
   better KL, better on RU and EN, and it removed language switching in a greedy RU answer.
5. **Dual arena sized by traffic** (`q4mob_engine.mm`). The split of the cache between hot and cold slots was
   estimated from the top-N experts only and clamped to [0.25, 0.80]. With few hot experts that gave the cold
   arena too few slots (663 hot + 166 cold for a bundle with 12% hot). Now the split follows the share of all
   routed traffic that lands on hot-format experts, unclamped. Turbo itself moves from 663H+166C to 608H+254C.
6. **Optional fmt 2 (Q2 everywhere)**, 983,040 B per cold expert (-11.8% vs fmt 1), with kernel support in all
   down kernels (`unpack_cold_dn16`) and a load-time check of the cold format.
7. **Tooling.** `tools/undertow_eval.mm` (teacher-forced KL / top-1 / perplexity against a saved reference run,
   computed by the engine itself), SSD counters in `undertow_cli` (`SSD decode: MB/tok reads/tok cold_reads`),
   `tools/route_sim.py` (replays a routing trace against cache policies), `tools/quant_study.py`,
   `repack_experts.py --cold-src` (assemble a new hot/cold split from an existing cold tail in ~35 s).

## 3. Quality (teacher-forced, 1585 tokens, RU / EN / code / math, reference = all-Q4 `qwen4-lite`)

Eval texts (`tools/eval_texts`) are separate from the calibration prompts.

| bundle | KL | top-1 | perplexity vs ref |
|---|---|---|---|
| turbo (shipped, 35% hot, RTN) | 0.186 | 85.43% | +0.363 |
| turbo split, MSE cold | 0.130 | 87.95% | +0.094 |
| 0% hot, MSE | 0.215 | 83.47% | +0.278 |
| 0% hot, GPTQ damp 0.01 (rejected) | 0.264 | 83.22% | +0.330 |
| 0% hot, GPTQ damp 1.0 | 0.194 | 83.97% | +0.181 |
| 7.4% hot (live profile), GPTQ | 0.165 | 85.68% | +0.113 |
| 12.3% hot (live profile), GPTQ | 0.154 | 86.18% | +0.110 |
| **7.4% hot (balanced profile), GPTQ = new bundle** | **0.153** | **86.12%** | **+0.112** |
| 0% hot, fmt 2 (Q2 down), GPTQ | 0.263 | 81.64% | +0.376 |
| 7.4% hot (balanced), fmt 2, GPTQ (rejected: fails the gate) | 0.214 | 83.34% | +0.326 |

The "turbo split, MSE cold" row shows the quantizer alone is worth a large quality gain at turbo's exact size and
speed; it is the fallback if a device prefers quality over speed. The new bundle spends part of that gain on speed
and still ends ahead of turbo.

Per domain, new vs turbo: RU KL 0.272 vs 0.355 (perplexity 5.96 vs 6.63, ref 5.63), EN 0.255 vs 0.320 (4.57 vs
5.64, ref 4.30), math 0.039 vs 0.048, code 0.052 vs 0.026 (perplexity 1.512 vs 1.508, ref 1.495). Code is the one
domain where turbo stays slightly closer to the reference on KL; perplexity is equal.

Greedy answers (RU climate question, EN bug-report tips, Python Fibonacci with docstring, a discount word problem)
were read side by side for lite, turbo and the new bundle. All are correct; the new bundle's RU answer is fluent,
with no language switching (the 7.4% bundle built from the live profile switched into English and Chinese
mid-sentence three times; turbo once).

## 4. Speed (paired A/B, same session, interleaved)

Two interleaved rounds per cell (turbo, new, turbo, new), 48 new tokens, prompts p_ru / p_en / p_512 (512-token
context) for B=1 with MTP d=2, and `--batch B --prompts-file p10.txt` for B=4/8. Footprint (`fp`) is the measured
process RSS. The machine was shared, so single runs vary by up to ±25%; MB/token is exact and repeatable.

| mode | cache (RSS) | turbo tok/s | new tok/s | gain | SSD MB/token turbo -> new |
|---|---|---|---|---|---|
| B=1 MTP | 768 (3.30 GiB) | 15.32 | 17.15 | +12.0% | 223 -> 165 (-26%) |
| B=1 MTP | 1024 (3.72 GiB) | 18.95 | 23.45 | +23.7% | 200 -> 131 (-35%) |
| B=1 MTP | 2048 (5.41 GiB) | 17.79 | 20.16 | +13.3% | 108 -> 67 (-38%) |
| B=4 | 768 | 14.75 | 18.42 | +24.9% | |
| B=4 | 1024 | 19.39 | 20.67 | +6.6% | |
| B=4 | 2048 | 21.14 | 30.35 | +43.6% | |
| B=8 | 768 | 16.23 | 20.32 | +25.2% | |
| B=8 | 1024 | 19.35 | 22.87 | +18.2% | |
| B=8 | 2048 | 17.10 | 22.94 | +34.2% | |

A dedicated rerun of the 512-token context case at cache 768, three interleaved pairs: turbo 12.80 / 15.99 / 17.02,
new 18.25 / 19.52 / 20.14 tok/s (+29% on the means). SSD wait per step 33-46 ms for turbo vs 26 ms for the new
bundle, GPU time per step 52-68 ms vs 44-49 ms. Two single runs of the new bundle at 9.5 and 6.4 tok/s during the
quiet round coincided with a load jump from 4 to 13 caused by another session and did not reproduce.

Per prompt at cache 768: RU 208 -> 162 MB/token (hit 49.9% -> 56.0%), EN 196 -> 146 (48.4% -> 52.8%), 512-token
context 267 -> 186 (34.1% -> 49.3%). The same 3.3 GiB holds 1085 experts (229 Q4 + 856 cold) instead of 862
(608 + 254). Footprint is unchanged or lower in every cell (3.289 vs 3.296 GiB at 768, 5.369 vs 5.408 at 2048).

## 5. Hypotheses tested and rejected

| hypothesis | result |
|---|---|
| Per-layer cache quotas instead of global LFU | route_sim: 54.5% hit vs 55.1% for LFU, 203 vs 200 MB per forward. No gain. |
| Static hot set pinned by profile | 42.0% hit vs 55.1% LFU. Worse. |
| GPTQ with small damping (0.01) | Overfits the 3.8k calibration tokens; KL 0.264, worse than plain MSE (0.215). |
| Compressed RAM tier (LZ4 class) | Quantized experts are near entropy: zlib-1 keeps 92.1% of cold bytes, lzma-6 89.6%, Q4 92.5%. 8-10% at a CPU decode cost per hit. Not worth it. |
| pread thread pool instead of MTLIO for decode reads | Microbench at depth 4 x 1.06 MiB: pread 6.3 GB/s vs MTLIO 3.9 GB/s. Built as a pool feeding the shared pool and
signalling the same events; in real decode it lost every paired run (MTLIO 19.97 / 23.24 / 19.89 / 22.89 vs pread
18.11 / 21.64 / 18.60 / 21.42 tok/s, RU / EN, two rounds, low load). The GPU waits on CPU-set event values and the
CPU threads add wake-up latency that MTLIO avoids. Removed from the engine. |
| MTLIO F_GLOBAL_NOCACHE | fcntl returns 0, no measurable change. |

## 6. IO physics (probe_io, M3 Ultra internal SSD, random aligned reads)

| block | MTLIO, 4 per command buffer | MTLIO, 16 per CB | pread, 4 threads | pread, 8 threads |
|---|---|---|---|---|
| 0.94 MiB (fmt 2) | 3.93 GB/s | 5.41 | 6.31 | 6.76 |
| 1.06 MiB (fmt 1) | 3.94 | 5.00 | 6.32 | 6.77 |
| 1.69 MiB (Q4) | 4.62 | 4.59 | 6.39 | 6.80 |

The drive saturates near 6.8 GB/s. Smaller experts lose little throughput per byte at the queue depths used, so
bytes per token is the right metric.

## 7. Verification

- `tools/test_gqa_moe.py`: ALL PASS, 28/28 on the final engine (the original 18 plus new cases D1 fmt 1 and D2 fmt 2 x 5 modes: T=1
  pipelined, wide PF_T, cache-4 eviction, speculative T<=8, B=4 multi-slot), exact against a NumPy reference that
  dequantizes the rotated cold weights.
- `app/bridge/undertow_bridge.mm`: clean under `clang++ -std=c++17 -fobjc-arc -fsyntax-only -Iengine`.

## 8. How to build the new bundle

```
# 1. MoE inputs of the model's own answers to the calibration prompts (one file per prompt)
for f in tools/calib_prompts/*.txt; do
  UNDERTOW_MOE_DUMP=calib/$(basename $f .txt).bin out/undertow_cli lite.q4mob --prompt-file $f --max-new 320 --cache 10496
done
# 2. balanced profile
python3 tools/calib_profile.py --calib calib --layers 41 --experts 256 --out calib_profile.bin
# 3. all-cold GPTQ tail, then the 5% split that reuses it
python3 tools/repack_experts.py --src lite.q4mob --dst cold-gptq.q4mob --hot-frac 0 --gptq-calib calib
python3 tools/repack_experts.py --src lite.q4mob --dst new.q4mob --profile calib_profile.bin --hot-frac 0.05 \
    --cold-src cold-gptq.q4mob
cp calib_profile.bin new.q4mob/expert_profile.bin
```

The split step takes ~35 s once the cold tail exists, so the hot share can be retuned per device without
re-running GPTQ (~13 min on 28 cores).

## 9. Later

- Hot share per device RAM: at cache 2048 a larger hot share may pay off; the split is cheap to rebuild.
- Speculation inside the batch and L->L+1 overlap were not changed: the engine already prefetches layer L+1
  during L (D28-D30).
- 3-tier hot / warm / ultra-cold layout: fmt 2 is the building block; a mixed fmt 1 / fmt 2 tail needs a per-slot
  size arena, which the dual arena generalizes to.
