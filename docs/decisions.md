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
