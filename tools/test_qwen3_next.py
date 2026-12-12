#!/usr/bin/env python3
"""
D32: end-to-end exactness of the universal packer + hybrid Gated-DeltaNet / gated-attention MoE path, on a small
synthetic checkpoint with the exact Qwen3-Next structure (needs numpy).

The checkpoint is written in the MLX layout an mlx-community Qwen3-Next conversion has: fused
`linear_attn.in_proj_qkvz` / `in_proj_ba` grouped per key head, `conv1d.weight` [C, 4, 1], stacked
`mlp.switch_mlp.*` experts, 8-bit `mlp.gate` / `mlp.shared_expert_gate`, 4-bit everything else (embed included),
`full_attention_interval` instead of `layer_types`, norms with the `1 + w` shift already baked in.
It is packed by tools/pack_universal_moe.py and decoded by undertow_cli; the reference is a float64 forward
written from mlx_lm/models/qwen3_next.py (split of the fused projections, gated delta rule, silu-gated RMSNorm,
gated attention, softmax top-k router with renormalisation, sigmoid-gated shared expert). Like the other suites it
models the engine's storage precisions: BF16 KV cache and the FP16 GDN recurrent state.

Shape: 4 layers (3 GDN + 1 attention at index 3), hidden 512, attention 16Q / 2KV / head_dim 256 with partial
RoPE 0.25 and theta 1e7, GDN 16 key / 32 value heads of 128 with conv kernel 4, 512 experts, top-10, moe_inter
128, shared expert 512, vocab 256.

Usage:
  python3 tools/test_qwen3_next.py --cli ./out/undertow_cli --metal engine/q4mob_kernels.metal
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_gqa_moe import run_cli, run_cli_batch, batch_prompts_for, compare_top5  # noqa: E402

SPEC = dict(L=4, H=512, QH=16, KVH=2, HD=256, ROT=0.25, THETA=1e7, EPS=1e-6, NK=16, NV=32, DK=128, DV=128,
            CONV=4, E=512, K=10, MI=128, SI=512, V=256, GS=64, FAI=4)


def bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_val(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bf16_round(x):
    return bf16_val(bf16_bits(x))


class Ckpt:
    """Collects tensors in MLX layout; quantized matrices keep their exact dequantized float64 value."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.t = {}

    def bf16(self, name, arr):
        b = bf16_bits(arr)
        self.t[name] = ("BF16", list(arr.shape), b.tobytes())
        return bf16_val(b).reshape(arr.shape)

    def quant(self, name, shape, bits, scale=None):
        """shape = (..., rows, cols). Random codes and per-group affine params, MLX packing."""
        *lead, rows, cols = shape
        GS = SPEC["GS"]
        n = int(np.prod(lead)) if lead else 1
        if scale is None:
            scale = 1.0 / np.sqrt(cols)
        qmax = (1 << bits) - 1
        q = self.rng.integers(0, qmax + 1, size=(n, rows, cols), dtype=np.uint8)
        sc = self.rng.uniform(0.08, 0.16, size=(n, rows, cols // GS)) * scale * (15.0 / qmax)
        mn = -0.5 * qmax * sc + self.rng.uniform(-0.1, 0.1, size=sc.shape) * scale
        sb, bb = bf16_bits(sc), bf16_bits(mn)
        per = 32 // bits
        qw = q.reshape(n, rows, cols // per, per)
        words = np.zeros((n, rows, cols // per), dtype=np.uint32)
        for j in range(per):
            words |= qw[..., j].astype(np.uint32) << np.uint32(bits * j)
        self.t[name + ".weight"] = ("U32", list(lead) + [rows, cols // per], words.tobytes())
        self.t[name + ".scales"] = ("BF16", list(lead) + [rows, cols // GS], sb.tobytes())
        self.t[name + ".biases"] = ("BF16", list(lead) + [rows, cols // GS], bb.tobytes())
        return (q, bf16_val(sb), bf16_val(bb))

    def write(self, path):
        hdr, off, blobs = {}, 0, []
        for k in sorted(self.t):
            dt, sh, raw = self.t[k]
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        hj = json.dumps(hdr).encode()
        hj += b" " * ((-len(hj)) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for b in blobs:
                f.write(b)


def deq(qsb, idx=0):
    q, s, b = qsb
    GS = SPEC["GS"]
    qi = q[idx].astype(np.float64)
    rows, cols = qi.shape
    return (qi.reshape(rows, cols // GS, GS) * s[idx][..., None] + b[idx][..., None]).reshape(rows, cols)


class Model:
    def __init__(self, seed=7):
        S = SPEC
        c = Ckpt(seed)
        r = c.rng
        H, L = S["H"], S["L"]
        self.ck = c
        self.embed = c.quant("model.embed_tokens", (S["V"], H), 4, scale=0.8)
        self.embed_cache = {}
        self.layers = []
        key_dim, val_dim = S["NK"] * S["DK"], S["NV"] * S["DV"]
        for l in range(L):
            p = f"model.layers.{l}"
            lw = {"lin": (l + 1) % S["FAI"] != 0}
            lw["in_norm"] = c.bf16(p + ".input_layernorm.weight", 1.0 + r.uniform(-0.15, 0.15, H))
            lw["post_norm"] = c.bf16(p + ".post_attention_layernorm.weight", 1.0 + r.uniform(-0.15, 0.15, H))
            if lw["lin"]:
                g = p + ".linear_attn"
                lw["qkvz"] = deq(c.quant(g + ".in_proj_qkvz", (2 * key_dim + 2 * val_dim, H), 4))
                lw["ba"] = deq(c.quant(g + ".in_proj_ba", (2 * S["NV"], H), 4, scale=2.0 / np.sqrt(H)))
                lw["conv"] = c.bf16(g + ".conv1d.weight", r.uniform(-0.6, 0.6, (2 * key_dim + val_dim, S["CONV"], 1)))[..., 0]
                lw["A_log"] = c.bf16(g + ".A_log", np.log(r.uniform(1.0, 16.0, S["NV"])))
                lw["dt_bias"] = c.bf16(g + ".dt_bias", r.uniform(0.5, 1.5, S["NV"]))
                lw["gnorm"] = c.bf16(g + ".norm.weight", 1.0 + r.uniform(-0.1, 0.1, S["DV"]))
                lw["out"] = deq(c.quant(g + ".out_proj", (H, val_dim), 4))
            else:
                a = p + ".self_attn"
                lw["q"] = deq(c.quant(a + ".q_proj", (S["QH"] * S["HD"] * 2, H), 4))
                lw["k"] = deq(c.quant(a + ".k_proj", (S["KVH"] * S["HD"], H), 4))
                lw["v"] = deq(c.quant(a + ".v_proj", (S["KVH"] * S["HD"], H), 4))
                lw["o"] = deq(c.quant(a + ".o_proj", (H, S["QH"] * S["HD"]), 4))
                lw["q_norm"] = c.bf16(a + ".q_norm.weight", 1.0 + r.uniform(-0.1, 0.1, S["HD"]))
                lw["k_norm"] = c.bf16(a + ".k_norm.weight", 1.0 + r.uniform(-0.1, 0.1, S["HD"]))
            m = p + ".mlp"
            lw["router"] = deq(c.quant(m + ".gate", (S["E"], H), 8, scale=3.0 / np.sqrt(H)))
            lw["sh_g"] = deq(c.quant(m + ".shared_expert.gate_proj", (S["SI"], H), 4))
            lw["sh_u"] = deq(c.quant(m + ".shared_expert.up_proj", (S["SI"], H), 4))
            lw["sh_d"] = deq(c.quant(m + ".shared_expert.down_proj", (H, S["SI"]), 4))
            lw["sh_gate"] = deq(c.quant(m + ".shared_expert_gate", (1, H), 8))
            lw["ex"] = [c.quant(m + ".switch_mlp.gate_proj", (S["E"], S["MI"], H), 4),
                        c.quant(m + ".switch_mlp.up_proj", (S["E"], S["MI"], H), 4),
                        c.quant(m + ".switch_mlp.down_proj", (S["E"], H, S["MI"]), 4)]
            lw["ex_cache"] = {}
            self.layers.append(lw)
        self.final_norm = c.bf16("model.norm.weight", 1.0 + r.uniform(-0.1, 0.1, H))
        self.lm_head = deq(c.quant("lm_head", (S["V"], H), 4))

    def write_checkpoint(self, d):
        S = SPEC
        os.makedirs(d, exist_ok=True)
        self.ck.write(os.path.join(d, "model.safetensors"))
        q = {"group_size": 64, "bits": 4, "mode": "affine"}
        for l in range(S["L"]):
            q[f"model.layers.{l}.mlp.gate"] = {"group_size": 64, "bits": 8}
            q[f"model.layers.{l}.mlp.shared_expert_gate"] = {"group_size": 64, "bits": 8}
        cfg = {
            "architectures": ["Qwen3NextForCausalLM"], "model_type": "qwen3_next",
            "hidden_size": S["H"], "num_hidden_layers": S["L"], "num_attention_heads": S["QH"],
            "num_key_value_heads": S["KVH"], "head_dim": S["HD"], "partial_rotary_factor": S["ROT"],
            "rope_theta": S["THETA"], "rms_norm_eps": S["EPS"], "linear_num_key_heads": S["NK"],
            "linear_num_value_heads": S["NV"], "linear_key_head_dim": S["DK"], "linear_value_head_dim": S["DV"],
            "linear_conv_kernel_dim": S["CONV"], "num_experts": S["E"], "num_experts_per_tok": S["K"],
            "moe_intermediate_size": S["MI"], "shared_expert_intermediate_size": S["SI"], "norm_topk_prob": True,
            "decoder_sparse_step": 1, "mlp_only_layers": [], "full_attention_interval": S["FAI"],
            "vocab_size": S["V"], "eos_token_id": S["V"] - 1, "tie_word_embeddings": False,
            "quantization": q, "quantization_config": q,
        }
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

    def expert(self, lw, e):
        if e not in lw["ex_cache"]:
            lw["ex_cache"][e] = tuple(deq(t, e) for t in lw["ex"])
        return lw["ex_cache"][e]

    def emb(self, t):
        if t not in self.embed_cache:
            q, s_, b_ = self.embed
            self.embed_cache[t] = deq((q[:, t:t + 1, :], s_[:, t:t + 1, :], b_[:, t:t + 1, :]))[0]
        return self.embed_cache[t]

    def generate(self, prompt, max_new):
        S = SPEC
        H, NK, NV, DK, DV = S["H"], S["NK"], S["NV"], S["DK"], S["DV"]
        rot = int(S["HD"] * S["ROT"])
        conv_st = {l: np.zeros((S["CONV"] - 1, 2 * NK * DK + NV * DV)) for l in range(S["L"]) if self.layers[l]["lin"]}
        rec_st = {l: np.zeros((NV, DV, DK)) for l in conv_st}
        kc = {l: [] for l in range(S["L"]) if not self.layers[l]["lin"]}
        vc = {l: [] for l in kc}

        def rms(x, w, eps=S["EPS"]):
            return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

        def silu(x):
            return x / (1.0 + np.exp(-x))

        def sigm(x):
            return 1.0 / (1.0 + np.exp(-x))

        def rope(x, pos):  # x [..., HD], non-traditional on the first `rot` dims
            half = rot // 2
            inv = S["THETA"] ** (-np.arange(half) * 2.0 / rot)
            ang = pos * inv
            c, s = np.cos(ang), np.sin(ang)
            y = x.copy()
            x0, x1 = x[..., :half], x[..., half:rot]
            y[..., :half] = x0 * c - x1 * s
            y[..., half:rot] = x1 * c + x0 * s
            return y

        def fwd(tok, pos):
            x = self.emb(tok).copy()
            for l, lw in enumerate(self.layers):
                xn = rms(x, lw["in_norm"])
                if lw["lin"]:
                    qkvz = (lw["qkvz"] @ xn).reshape(NK, -1)
                    ba = (lw["ba"] @ xn).reshape(NK, -1)
                    r = NV // NK
                    q, k = qkvz[:, :DK], qkvz[:, DK:2 * DK]
                    v, z = qkvz[:, 2 * DK:2 * DK + r * DV].reshape(NV, DV), qkvz[:, 2 * DK + r * DV:].reshape(NV, DV)
                    b, a = ba[:, :r].reshape(NV), ba[:, r:].reshape(NV)
                    mixed = np.concatenate([q.reshape(-1), k.reshape(-1), v.reshape(-1)])
                    inp = np.vstack([conv_st[l], mixed[None]])
                    conv_st[l] = inp[1:]
                    co = silu((inp.T * lw["conv"]).sum(axis=1))
                    q = co[:NK * DK].reshape(NK, DK)
                    k = co[NK * DK:2 * NK * DK].reshape(NK, DK)
                    v = co[2 * NK * DK:].reshape(NV, DV)
                    q = (1.0 / DK) * q / np.sqrt(np.mean(q * q, -1, keepdims=True) + 1e-6)
                    k = (DK ** -0.5) * k / np.sqrt(np.mean(k * k, -1, keepdims=True) + 1e-6)
                    q, k = np.repeat(q, r, axis=0), np.repeat(k, r, axis=0)
                    sp = np.logaddexp(0.0, a + lw["dt_bias"])
                    g = np.exp(-np.exp(lw["A_log"]) * sp)
                    beta = sigm(b)
                    st = rec_st[l] * g[:, None, None]
                    kv_mem = (st * k[:, None, :]).sum(-1)
                    delta = (v - kv_mem) * beta[:, None]
                    st = st + k[:, None, :] * delta[:, :, None]
                    y = (st * q[:, None, :]).sum(-1)
                    rec_st[l] = st.astype(np.float16).astype(np.float64)  # engine keeps the state in FP16
                    y = rms(y, lw["gnorm"]) * silu(z)
                    br = lw["out"] @ y.reshape(-1)
                else:
                    qp = (lw["q"] @ xn).reshape(S["QH"], 2 * S["HD"])
                    qh, gate = qp[:, :S["HD"]], qp[:, S["HD"]:]
                    kh = (lw["k"] @ xn).reshape(S["KVH"], S["HD"])
                    vh = (lw["v"] @ xn).reshape(S["KVH"], S["HD"])
                    qh = rope(rms(qh, lw["q_norm"]), pos)
                    kh = rope(rms(kh, lw["k_norm"]), pos)
                    kc[l].append(bf16_round(kh))
                    vc[l].append(bf16_round(vh))
                    K_ = np.stack(kc[l], 1)  # [KVH, T, HD]
                    V_ = np.stack(vc[l], 1)
                    grp = S["QH"] // S["KVH"]
                    out = np.zeros((S["QH"], S["HD"]))
                    for h in range(S["QH"]):
                        sc = K_[h // grp] @ qh[h] / np.sqrt(S["HD"])
                        p = np.exp(sc - sc.max())
                        p /= p.sum()
                        out[h] = p @ V_[h // grp]
                    br = lw["o"] @ (out * sigm(gate)).reshape(-1)
                x = x + br
                xm = rms(x, lw["post_norm"])
                lg = lw["router"] @ xm
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                top = np.argsort(-pr, kind="stable")[:S["K"]]
                w = pr[top] / pr[top].sum()
                y = np.zeros(H)
                for e, we in zip(top, w):
                    gw, uw, dw = self.expert(lw, int(e))
                    y += we * (dw @ (silu(gw @ xm) * (uw @ xm)))
                sh = lw["sh_d"] @ (silu(lw["sh_g"] @ xm) * (lw["sh_u"] @ xm))
                y += sigm((lw["sh_gate"] @ xm)[0]) * sh
                x = x + y
            return self.lm_head @ rms(x, self.final_norm)

        pos, logits = 0, None
        for t in prompt:
            logits = fwd(t, pos)
            pos += 1
        gen, top5 = [], None
        for step in range(max_new):
            best = int(np.argmax(logits))
            gen.append(best)
            if best == S["V"] - 1 or len(gen) >= max_new:
                break
            logits = fwd(best, pos)
            pos += 1
            if step == 0:
                order = np.argsort(-logits)[:5]
                top5 = [(int(i), float(logits[i])) for i in order]
        return gen, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--keep-dir", default="")
    args = ap.parse_args()
    work = args.keep_dir or tempfile.mkdtemp(prefix="undertow_q3n_test_")
    ok_all = True
    try:
        t0 = time.time()
        model = Model()
        ck, bundle = os.path.join(work, "ckpt"), os.path.join(work, "bundle")
        model.write_checkpoint(ck)
        print(f"synthetic Qwen3-Next checkpoint written in {time.time() - t0:.1f}s", flush=True)
        pk = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pack_universal_moe.py"),
                             ck, bundle], capture_output=True, text=True)
        print("\n".join("  pack| " + ln for ln in pk.stdout.strip().splitlines()))
        if pk.returncode != 0:
            print(pk.stderr)
            sys.exit(1)
        prompt = [3, 17, 42, 8, 91, 12, 65, 29, 74, 5, 11, 88, 22, 51, 9, 33, 7, 19]
        max_new = 8
        t0 = time.time()
        ref, ref_top5 = model.generate(prompt, max_new)
        print(f"reference in {time.time() - t0:.1f}s: {ref}")
        runs = [
            ("T=1 pipelined BF16-KV", "bf16", {}, 64, []),
            ("T=1 pipelined Q8-KV", "q8", {}, 64, []),
            ("Wide PF_T pipelined BF16-KV", "bf16", {"UNDERTOW_BATCHED_PREFILL": "1"}, 64, []),
            ("T=1 UNDERTOW_SYNC=1 BF16-KV", "bf16", {"UNDERTOW_SYNC": "1"}, 64, []),
            ("Low-cache eviction (cache=24)", "bf16", {}, 24, []),
            ("In-RAM pool (cache=2048 all experts)", "bf16", {}, 2048, []),
            ("Zero-RAM --spec N-Gram (T<=8)", "bf16", {}, 64, ["--spec"]),
        ]
        for label, kvq, env, cache, xargs in runs:
            gpu, top5, loaded, res = run_cli(args.cli, args.metal, bundle, prompt, max_new, cache, kvq, env, xargs)
            ok = gpu == ref
            ok_all &= ok
            md = compare_top5(ref_top5, top5) if (ref_top5 and top5) else 0.0
            print(f"  [{'PASS' if ok else 'FAIL'}] {label:38s} | max_logit_diff={md:.5f} | gpu={gpu}")
            if label.startswith("T=1 pipelined BF16"):
                print(f"         {loaded}")
            if not ok:
                print(f"         gpu TOP5@1: {top5}\n         ref TOP5@1: {ref_top5}")
        # Oracle-drafted T=8 verify: every draft accepted, exercising the 8-wide verifier on GDN + E=512 / k=10.
        of = os.path.join(work, "oracle.txt")
        with open(of, "w") as f:
            f.write("GEN_IDS: " + " ".join(map(str, ref)) + "\n")
        gpu, _, _, _ = run_cli(args.cli, args.metal, bundle, prompt, max_new, 64, "bf16", {"UNDERTOW_ORACLE": of},
                               ["--spec", "--max-drafts", "7"])
        ok = gpu == ref
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {'Wide T=8 Spec Verify (oracle)':38s} | gpu={gpu}")
        prompts = batch_prompts_for(prompt, SPEC["V"])
        refs = [ref] + [model.generate(p, max_new)[0] for p in prompts[1:]]
        for kvq in ("bf16", "q8"):
            got, parity = run_cli_batch(args.cli, args.metal, bundle, prompts, max_new, 64, kvq)
            ok = all(g == r for g, r in zip(got, refs)) and parity.startswith("PARITY PASS")
            ok_all &= ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {'B=4 multi-slot decode ' + kvq.upper() + '-KV':38s} | "
                  f"slots_match_ref={[g == r for g, r in zip(got, refs)]} | {parity}")
            if not ok:
                for k_, (g, r_) in enumerate(zip(got, refs)):
                    print(f"         slot {k_}: gpu={g} ref={r_}")
    finally:
        if not args.keep_dir:
            shutil.rmtree(work, ignore_errors=True)
    print("\n" + ("ALL QWEN3-NEXT PARITY TESTS PASSED!" if ok_all else "SOME TESTS FAILED!"))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
