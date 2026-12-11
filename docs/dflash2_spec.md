# DFlash2 drafter for Undertow: spec

Written before the code as the stage 1 recon; the implementation, the measured tap definition (B below) and the
benchmarks are in `docs/decisions.md` D29.

Sources read: SGLang `python/sglang/srt/models/dflash.py` and `speculative/dflash_worker_v2.py` at commit
`c19e9c7d19a873498c4fee1d789596c1a2b6e6f0` (the commit named in the checkpoint), SpecForge `docs/.../DFlash2.md` and
`modeling/draft/models/target_features.py`, the HF model card and `config.json` of `RadixArk/Qwen4-35B-A3B-Dflash2`,
and the safetensors header (read with an HTTP range request, no weights downloaded).

## 1. Checkpoint inventory (81 tensors, 395,158,784 params, all BF16)

| Tensor (x count) | Shape | Params | Plan |
|---|---|---:|---|
| `layers.N.self_attn.q_proj` (x5) | 2048 x 2048 | 21.0M | Q4 |
| `layers.N.self_attn.k_proj`, `v_proj` (x5 each) | 256 x 2048 | 5.2M | Q4 (Q8 if parity needs it) |
| `layers.N.self_attn.o_proj` (x5) | 2048 x 2048 | 21.0M | Q4 |
| `layers.N.mlp.gate_proj`, `up_proj` (x5 each) | 6144 x 2048 | 125.8M | Q4 |
| `layers.N.mlp.down_proj` (x5) | 2048 x 6144 | 62.9M | Q4 |
| `layers.N.{attention,mlp}_conv.kernel_projection` (x10) | 512 x 2048 | 10.5M | Q8 (drives per-token coefficients) |
| `layers.N.{attention,mlp}_conv.base_kernel` (x10) | 2 x 2 x 2048 | 82K | fp32 |
| `layers.N.{input,post_attention}_layernorm`, `q_norm`, `k_norm` | 2048 / 128 | small | fp32 |
| `fc` | 2048 x 10240 | 21.0M | Q8 (context features, read every step) |
| `hidden_norm`, `norm` | 2048 | small | fp32 |
| `candidate_selector.hidden_projection` | 256 x 2048 | 0.5M | Q8 or fp16 |
| `candidate_selector.{predecessor,successor}_codebook` | 248320 x 256 | 127.1M | fp16/BF16 rows, mmap (only ~120 rows touched per step) |

No `embed_tokens`, no `lm_head`: the draft uses the target's embedding and output head. Resident estimate: dense
Q4 + Q8 parts ~155-170 MiB, codebooks 254 MB on disk but only touched rows resident, draft KV 5,120 B/token
capped by the 2048 sliding window (~10 MiB).

## 2. Exact math (greedy path)

Config fields that drive it (all read from the manifest, nothing hardcoded): `num_hidden_layers`, `hidden_size`,
`intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, `rope_theta`
(neox style, full rotary), `layer_types` + `sliding_window` + `is_causal`, `dflash_config.{block_size,
target_layer_ids, mask_token_id, conv_kernel_size, conv_group_size, selector_rank, selector_top_k,
output_multiplier, final_logit_softcapping, attention_value_scale}`.

Context (once per committed target token at position p):
`c_p = RMSNorm_hidden_norm(fc @ concat(tap_19, tap_23, tap_27, tap_31, tap_35))`, then for every draft layer
`K = RoPE(k_norm(Wk c_p), p)`, `V = Wv c_p`, stored in that layer's draft KV. Context never goes through the
draft layers; it only feeds K/V.

Block (once per step): ids `[anchor, mask x (B-1)]`, `anchor` = the bonus token the target just emitted (no target
hidden yet), positions `P .. P+B-1` where `P` = anchor position. Input `x = embed_target(ids)`. Per layer (pre-norm,
residual stream `r`):

1. `h = RMSNorm_in(x + r)` (layer 0: `r = x`, `h = RMSNorm_in(x)`; layers > 0 add the previous MLP output after its
   output convolution).
2. Attention conv in: `coef = kernel_projection_attn @ h` reshaped `[2 sides, taps, groups]`;
   `h'_t = sum_tap (base[0,tap] + coef[0,tap,g]) * h_{t-tap}` per channel group of `conv_group_size`, with
   `h_{t-tap} = 0` when `t mod B < tap` (causal inside the block only).
3. Attention: q/k/v from `h'`, q_norm/k_norm per head, RoPE at absolute positions, causal over
   `[context window of 2048, block positions <= t]`, GQA 16q/2kv, scale `head_dim^-0.5`, then `o_proj`.
4. Attention conv out (side 1 coefficients from step 2) applied to the attention output, then
   `h = RMSNorm_post(conv_out + r)`, `r = conv_out + r`.
5. MLP conv in (its own projection of `h`), SwiGLU MLP, MLP conv out, carried into the next layer's add-norm.

Final: `y = RMSNorm_norm(last + r)`. For block rows 1..B-1: `logits = lm_head_target(y_t)`, take top-k
(`selector_top_k` = 16) ids `cand[t]` and values `U[t]` (times `output_multiplier`, optional softcap).

Selector, greedy: `g_t = W_hid @ y_t` (rank 256).
`score_t(a, b) = U_t(b) + sum_r A[a, r] * g_t[r] * B[b, r]`, `A` = predecessor codebook, `B` = successor codebook.
Slot 1 uses `a = anchor`; then `pick_t = argmax_b score_t(pick_{t-1}, b)` over the 16 candidates. Only the path
rows are needed: 1 + (B-1) predecessor rows and (B-1) x 16 successor rows, so the walk is a tiny one-threadgroup
kernel. The B-1 picked ids are the drafts; truncating to the first k drafts is exact because the block is causal.

Losslessness: drafts are only proposals; the existing T<=8 verifier (`step_spec_n`) keeps greedy output identical to
T=1. Parity of `GEN_IDS` is a regression check, not something the drafter can break.

## 3. The one real unknown: what a "tap" is on Qwen4

Qwen4 carries 4 hyper-connection streams (`hc_count = 4`), but `fc` expects 5 x 2048, one 2048-vector per tap layer.
Upstream SGLang at the pinned commit does not wire DFlash capture for Qwen4 (the Qwen4 layer drops
`captured_last_layer_outputs`); the model card says the taps live in a RadixArk fork (`sglang-day0-qwen4` at
`e5465283`) that is not public. Candidates, all computable from one capture of the 4-stream buffer per tap layer:

- A: HC-mixed, normalized input of layer `L` (what layer L's attention sees, `b_mixed` after `encode_pre_attn`).
- B: the same at layer `L+1` (output of layer `L`, Qwen3.5 / Muse "layer output" convention).
- C: mean of the 4 raw streams after layer `L`.
- D: the final HC mixer applied to the streams after layer `L`.

Measured result (D29): B, the HC-mixed input of layer `L+1`, gives offline acceptance 3.3 tokens per step pooled;
every other candidate stays at 1.4-2.7. Resolution is a measurement, not a guess: the right definition gives acceptance near the card's 3-5.8 tokens per
step, wrong ones collapse toward 1. It is chosen once per target and written into the packed manifest
(`tap_mode`), so other targets keep their own convention.

Second risk: the drafter was trained against the NVFP4 target; ours is `oQ4e` turbo. Expect somewhat lower acceptance;
measured in stage 2 before any Metal work.

## 4. Engine hook points (`engine/q4mob_engine.mm`)

- Tap capture: after layer `L` in the tap set, one copy kernel of the `[T, hc_streams, hidden]` slice of `hyper_buf`
  (or of `b_mixed`, per `tap_mode`) into `b_taps[tap][T]`, encoded inside the same command buffer in
  `forward_40_allhit`, `forward_40_pipe`, `forward_40_spec_wide`, `forward_40_prefill`. No extra sync.
- Commit: after `step_spec_n` accepts `m` drafts, rows `0..m` of the tap buffer (tokens `cur_tok, d1..dm`) become
  context; the bonus token becomes the next anchor. Draft KV is append-only on committed positions, so the target's
  rollback needs no draft rollback.
- Prefill: taps for every prompt position, context appended per prefill chunk (T<=128).
- Draft call: context append + block forward + top-k + selector walk in one command buffer; `lm_head` on the B-1 rows
  can reuse FlashHead (draft-only, so a restricted vocabulary cannot affect output). Expected cost: ~150 MiB of
  weights read once per call plus the head, ~1-3 ms on Studio.

## 5. Stages

1. Recon and spec (this file). Done.
2. Generic packer `tools/pack_dflash2.py` + NumPy reference drafter on Studio + a tap dump from the engine (env flag)
   to run the drafter offline against T=1 greedy runs. Deciding output: `tap_mode` and offline acceptance per prompt
   on our turbo target. If acceptance is low, stop and rethink before writing Metal.
3. Metal drafter + C++ (`Dflash2` in the engine), logits parity vs NumPy at BF16 and at the chosen Q4/Q8 mix.
4. Wire into `prefill_and_spec` / `step_spec_n`, CLI `--dflash PATH`, `GEN_IDS` parity, `test_gqa_moe.py` 12/12,
   bridge `-fsyntax-only`.
5. Benchmarks (cache 768 / 1024 / 2048 / 8192, T=1 vs mtp vs dflash2, `--max-drafts 3/5/7`), plus the separate
   1-CB `T<=8` all-hit lever (independent of DFlash2, measurable with `--spec` and `mtp d=7` alone).
6. D29 in `docs/decisions.md`, local commit, HTML report.
