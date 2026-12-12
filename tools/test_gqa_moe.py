#!/usr/bin/env python3
"""
Exact end-to-end mathematical parity verification for Undertow's universal
Standard Pre-Norm GQA-MoE execution path (zero external dependencies).

Generates synthetic .q4mob bundles covering diverse non-Qwen4 architectures:
  Case A (qwen3_gqa_moe):
    4L, h=512, 8Q/2KV, head_dim=64, full RoPE, 16 experts, top_k=4, moe_inter=256,
    no HC, no GDN, no PLE, no shared expert, QK-norm ON, attn gate OFF, rms_one_plus=False,
    softmax router, BF16 embed.bin, Q4 weights (gs=64).
    Verifies: T=1 (bf16 KV), T=1 (q8 KV), wide batched prefill (PF_T), and UNDERTOW_SYNC=1.
  Case B (gpt_oss_glm_large_inter):
    3L, h=1024, 8Q/2KV, head_dim=128, partial RoPE (0.5), 24 experts, top_k=6, moe_inter=768 (>512!),
    additive shared expert (no shared gate), QK-norm OFF, attn gate OFF, rms_one_plus=False,
    router_top_k_first=True, QKV/O/router biases, Q8 embed.bin (gs=64).
    Verifies: T=1 (bf16 KV) and wide batched prefill (exercises blocked ng_inter > g_step path!).
  Case C (glm_sigmoid_hd256):
    2L, h=512, 4Q/2KV, head_dim=256, partial RoPE (0.25), 16 experts, top_k=4, moe_inter=256,
    gated shared expert, QK-norm ON, attn gate ON, rms_one_plus=True, router_sigmoid=True,
    BF16 embed.bin.
    Verifies: T=1 (bf16 KV) and wide batched prefill.

Every case also decodes B=4 slots together (D30) against the reference; case A additionally checks the D31
prefix store (300-token common prefix restored from an anchor) and a fork of one prefill into 4 slots.

Usage:
  python3 tools/test_gqa_moe.py --cli ./out/undertow_cli --metal src/q4mob_kernels.metal
"""

import argparse
import json
import math
import operator
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time


# ---------------------------------------------------------------------------
# Bit-exact BF16 and Q4/Q8 quantization helpers (matching q4mob_kernels.metal)
# ---------------------------------------------------------------------------

def f32_to_bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    # Round-to-nearest-even to match Metal / PyTorch BF16
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def pack_bf16_vec(vals):
    """Quantize a list of floats to BF16 bytes and return (bytes, exact_f32_list)."""
    bs = [f32_to_bf16(v) for v in vals]
    raw = struct.pack("<" + "H" * len(bs), *bs)
    deq = [bf16_to_f32(b) for b in bs]
    return raw, deq


def pack_bf16_mat(rows, cols, vals_2d):
    flat = [v for row in vals_2d for v in row]
    raw, deq_flat = pack_bf16_vec(flat)
    deq = [deq_flat[r * cols:(r + 1) * cols] for r in range(rows)]
    return raw, deq


def pack_q4_random(rows, cols, rng, scale=None, gs=64):
    """
    Generate a random (rows, cols) matrix directly in Undertow/MLX Q4 format:
      weight: (rows, cols // 8) uint32 (8 4-bit nibbles per word)
      scales: (rows, cols // gs) uint16 bf16
      biases: (rows, cols // gs) uint16 bf16
      deq[r][c] = q * bf16(scale) + bf16(bias)
    Returns (w_bytes, s_bytes, b_bytes, deq_2d).
    """
    assert cols % gs == 0 and gs % 8 == 0
    if scale is None:
        scale = 1.0 / math.sqrt(cols)
    ng = cols // gs
    # Generate random 4-bit nibbles directly via rng.randbytes (deterministic & 20x faster!)
    w_bytes = rng.randbytes(rows * (cols // 2))
    s_bf16 = []
    b_bf16 = []
    deq_2d = []
    byte_stride = cols // 2
    g_bytes = gs // 2
    for r in range(rows):
        row_off = r * byte_stride
        deq_row = [0.0] * cols
        for g in range(ng):
            sc = rng.uniform(0.08 * scale, 0.16 * scale)
            mn = -7.5 * sc + rng.uniform(-0.1 * scale, 0.1 * scale)
            sb = f32_to_bf16(sc)
            bb = f32_to_bf16(mn)
            sf = bf16_to_f32(sb)
            bf = bf16_to_f32(bb)
            s_bf16.append(sb)
            b_bf16.append(bb)
            base = g * gs
            boff = row_off + g * g_bytes
            for k in range(g_bytes):
                bval = w_bytes[boff + k]
                deq_row[base + 2 * k] = (bval & 0xF) * sf + bf
                deq_row[base + 2 * k + 1] = (bval >> 4) * sf + bf
        deq_2d.append(deq_row)
    s_bytes = struct.pack("<" + "H" * len(s_bf16), *s_bf16)
    b_bytes = struct.pack("<" + "H" * len(b_bf16), *b_bf16)
    return w_bytes, s_bytes, b_bytes, deq_2d


def fwht128_rows(mat):
    """Each row times the normalized 128-wide Sylvester Hadamard, block by block (row @ H128, H128 symmetric)."""
    out = []
    inv = 1.0 / math.sqrt(128.0)
    for row in mat:
        r = list(row)
        for b0 in range(0, len(r), 128):
            h = 1
            while h < 128:
                for i in range(b0, b0 + 128, 2 * h):
                    for j in range(i, i + h):
                        a, c = r[j], r[j + h]
                        r[j], r[j + h] = a + c, a - c
                h *= 2
        out.append([v * inv for v in r])
    return out


def pack_cold_random(rows, cols, bits, rng, gs=64):
    """D33: a random H128-rotated cold matrix in the engine's Q2 (16 per u32) or Q3 (16 per 3 x u16) layout.
    Returns (w_bytes, s_bytes, b_bytes, deq_rot_2d)."""
    scale = 1.0 / math.sqrt(cols)
    qmax = (1 << bits) - 1
    codes = [[rng.randrange(qmax + 1) for _ in range(cols)] for _ in range(rows)]
    s_bf16, b_bf16, deq = [], [], []
    for r in range(rows):
        row = [0.0] * cols
        for g in range(cols // gs):
            sc = rng.uniform(0.6, 1.2) * scale * (3.0 / qmax)
            mn = -0.5 * qmax * sc + rng.uniform(-0.1, 0.1) * scale
            sb, bb = f32_to_bf16(sc), f32_to_bf16(mn)
            s_bf16.append(sb); b_bf16.append(bb)
            sf, bf = bf16_to_f32(sb), bf16_to_f32(bb)
            for c in range(g * gs, (g + 1) * gs):
                row[c] = codes[r][c] * sf + bf
        deq.append(row)
    wb = bytearray()
    for r in range(rows):
        for c0 in range(0, cols, 16):
            v = codes[r][c0:c0 + 16]
            if bits == 2:
                w = 0
                for k in range(16):
                    w |= v[k] << (2 * k)
                wb += struct.pack("<I", w)
            else:
                acc = 0
                for k in range(16):
                    acc |= v[k] << (3 * k)
                wb += struct.pack("<HHH", acc & 0xFFFF, (acc >> 16) & 0xFFFF, (acc >> 32) & 0xFFFF)
    return (bytes(wb), struct.pack("<" + "H" * len(s_bf16), *s_bf16),
            struct.pack("<" + "H" * len(b_bf16), *b_bf16), deq)


def pack_q8_embed(vocab, hidden, vals_2d, gs=64):
    """Pack embed.bin in Q8 row-interleaved format: [w_u8(hidden), s_bf16(ng), b_bf16(ng)]."""
    assert hidden % gs == 0
    ng = hidden // gs
    out = bytearray()
    deq_2d = []
    for r in range(vocab):
        row = vals_2d[r]
        deq_row = [0.0] * hidden
        q_row = bytearray(hidden)
        s_bf16 = []
        b_bf16 = []
        for g in range(ng):
            base = g * gs
            grp = row[base:base + gs]
            mn = min(grp)
            mx = max(grp)
            sc = (mx - mn) / 255.0 if mx > mn else 1e-6
            sb = f32_to_bf16(sc)
            bb = f32_to_bf16(mn)
            sf = bf16_to_f32(sb)
            bf = bf16_to_f32(bb)
            if sf == 0.0:
                sf = bf16_to_f32(f32_to_bf16(1e-6))
                sb = f32_to_bf16(sf)
            s_bf16.append(sb)
            b_bf16.append(bb)
            for j in range(gs):
                q = int(round((grp[j] - bf) / sf))
                q = 0 if q < 0 else (255 if q > 255 else q)
                q_row[base + j] = q
                deq_row[base + j] = q * sf + bf
        out.extend(q_row)
        out.extend(struct.pack("<" + "H" * ng, *s_bf16))
        out.extend(struct.pack("<" + "H" * ng, *b_bf16))
        deq_2d.append(deq_row)
    return bytes(out), hidden, ng * 2, ng * 2, deq_2d


# ---------------------------------------------------------------------------
# Pure-Python Float32 Reference Forward Pass
# ---------------------------------------------------------------------------

def dot(a, b):
    return sum(map(operator.mul, a, b))


def matvec(mat, x, bias=None):
    if bias is None:
        return [dot(row, x) for row in mat]
    return [dot(row, x) + bi for row, bi in zip(mat, bias)]


def rmsnorm(x, w, eps, one_plus):
    n = len(x)
    ms = sum(v * v for v in x) / n
    inv = 1.0 / math.sqrt(ms + eps)
    if one_plus:
        return [v * inv * (1.0 + wi) for v, wi in zip(x, w)]
    return [v * inv * wi for v, wi in zip(x, w)]


def apply_rope(vec, pos, rotary_dim, theta):
    out = list(vec)
    half = rotary_dim // 2
    for j in range(half):
        inv_f = theta ** (-2.0 * j / rotary_dim)
        ang = pos * inv_f
        c = math.cos(ang)
        s = math.sin(ang)
        x0 = vec[j]
        x1 = vec[j + half]
        out[j] = x0 * c - x1 * s
        out[j + half] = x1 * c + x0 * s
    return out


def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def silu(x):
    return x * sigmoid(x)


def router_topk_ref(rlog, top_k, norm_topk, use_sigmoid, top_k_first):
    n = len(rlog)
    if use_sigmoid:
        probs = [sigmoid(v) for v in rlog]
        order = sorted(range(n), key=lambda i: -probs[i])[:top_k]
        ws = [probs[i] for i in order]
        if norm_topk:
            s = sum(ws)
            if s > 0:
                ws = [w / s for w in ws]
        return order, ws
    if top_k_first:
        order = sorted(range(n), key=lambda i: -rlog[i])[:top_k]
        rmax = rlog[order[0]]
        ex = [math.exp(rlog[i] - rmax) for i in order]
        s = sum(ex)
        return order, [v / s for v in ex]
    rmax = max(rlog)
    ex = [math.exp(v - rmax) for v in rlog]
    esum = sum(ex)
    probs = [v / esum for v in ex]
    order = sorted(range(n), key=lambda i: -probs[i])[:top_k]
    ws = [probs[i] for i in order]
    if norm_topk:
        s = sum(ws)
        if s > 0:
            ws = [w / s for w in ws]
    return order, ws


class SyntheticModel:
    def __init__(self, spec, seed=42):
        self.spec = spec
        rng = random.Random(seed)

        def rand_vec(n, scale=0.25):
            return [rng.uniform(-scale, scale) for _ in range(n)]

        def rand_mat(r, c, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(c)
            return [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]

        L = spec["num_layers"]
        H = spec["hidden_size"]
        QH = spec["num_attention_heads"]
        KVH = spec["num_key_value_heads"]
        HD = spec["head_dim"]
        E = spec["num_experts"]
        MI = spec["moe_inter"]
        SI = spec.get("shared_inter", 0)
        V = spec["vocab_size"]
        GS = spec.get("group_size", 64)
        q_out = QH * HD * (2 if spec["attn_has_gate"] else 1)
        kv_out = KVH * HD

        self.tensors_meta = {}
        self.res_buf = bytearray()

        def add_tensor(name, raw, shape, bits=0, group_size=0):
            # 64-byte alignment
            pad = (-len(self.res_buf)) & 63
            if pad:
                self.res_buf.extend(b"\x00" * pad)
            off = len(self.res_buf)
            self.res_buf.extend(raw)
            rec = {"offset": off, "nbytes": len(raw), "shape": list(shape)}
            if bits > 0:
                rec["bits"] = bits
                rec["group_size"] = group_size
            self.tensors_meta[name] = rec

        def add_q4(prefix, r, c, has_bias=False):
            wb, sb, bb, deq = pack_q4_random(r, c, rng, gs=GS)
            add_tensor(prefix + ".weight", wb, [r, c // 8], bits=4, group_size=GS)
            add_tensor(prefix + ".scales", sb, [r, c // GS])
            add_tensor(prefix + ".biases", bb, [r, c // GS])
            bias_deq = None
            if has_bias:
                bv = rand_vec(r, 0.15)
                b_raw, bias_deq = pack_bf16_vec(bv)
                add_tensor(prefix + ".bias", b_raw, [r])
            return deq, bias_deq

        def add_bf16_vec(name, vec):
            raw, deq = pack_bf16_vec(vec)
            add_tensor(name, raw, [len(vec)])
            return deq

        def add_bf16_mat(name, r, c, scale=None):
            mat = rand_mat(r, c, scale=scale)
            raw, deq = pack_bf16_mat(r, c, mat)
            add_tensor(name, raw, [r, c])
            return deq

        # Embeddings
        emb_raw_2d = rand_mat(V, H, scale=0.4)
        if spec["embed_bits"] == 16:
            eb, self.embed = pack_bf16_mat(V, H, emb_raw_2d)
            self.embed_bytes = eb
            self.embed_meta = {
                "rows": V, "bits": 16, "group_size": GS,
                "row_bytes": H * 2, "weight_bytes": H * 2, "scales_bytes": 0,
            }
        else:
            eb, wb_len, sb_len, bb_len, self.embed = pack_q8_embed(V, H, emb_raw_2d, gs=GS)
            self.embed_bytes = eb
            self.embed_meta = {
                "rows": V, "bits": 8, "group_size": GS,
                "row_bytes": wb_len + sb_len + bb_len,
                "weight_bytes": wb_len, "scales_bytes": sb_len,
            }

        # Layers
        self.layers = []
        self.experts_deq = []  # [L][E] -> (gate, up, down)
        self.experts_raw = bytearray()
        expert_fields_meta = None
        expert_bytes = 0

        for l in range(L):
            lp = f"model.layers.{l}"
            lw = {}
            norm_base = 0.0 if spec["rms_one_plus"] else 1.0
            lw["in_norm"] = add_bf16_vec(lp + ".input_layernorm.weight", [norm_base + rng.uniform(-0.15, 0.15) for _ in range(H)])
            lw["post_norm"] = add_bf16_vec(lp + ".post_attention_layernorm.weight", [norm_base + rng.uniform(-0.15, 0.15) for _ in range(H)])

            ap = lp + ".self_attn"
            hb = spec.get("attn_biases", False)
            lw["q"], lw["q_b"] = add_q4(ap + ".q_proj", q_out, H, has_bias=hb)
            lw["k"], lw["k_b"] = add_q4(ap + ".k_proj", kv_out, H, has_bias=hb)
            lw["v"], lw["v_b"] = add_q4(ap + ".v_proj", kv_out, H, has_bias=hb)
            lw["o"], lw["o_b"] = add_q4(ap + ".o_proj", H, QH * HD, has_bias=hb)
            if spec["attn_has_qk_norm"]:
                lw["q_norm"] = add_bf16_vec(ap + ".q_norm.weight", [norm_base + rng.uniform(-0.1, 0.1) for _ in range(HD)])
                lw["k_norm"] = add_bf16_vec(ap + ".k_norm.weight", [norm_base + rng.uniform(-0.1, 0.1) for _ in range(HD)])

            mp = lp + ".mlp"
            lw["router"] = add_bf16_mat(mp + ".gate.weight", E, H, scale=0.3)
            lw["router_b"] = None
            if spec.get("router_bias", False):
                lw["router_b"] = add_bf16_vec(mp + ".gate.bias", rand_vec(E, 0.2))

            if spec["has_shared_expert"]:
                lw["sh_g"], _ = add_q4(mp + ".shared_expert.gate_proj", SI, H)
                lw["sh_u"], _ = add_q4(mp + ".shared_expert.up_proj", SI, H)
                lw["sh_d"], _ = add_q4(mp + ".shared_expert.down_proj", H, SI)
                if spec["has_shared_gate"]:
                    lw["sh_gate"], _ = add_q4(mp + ".shared_expert_gate", 1, H)

            self.layers.append(lw)

            # Pack E experts for layer l
            layer_ex = []
            for e in range(E):
                gw, gs_b, gb, g_deq = pack_q4_random(MI, H, rng, gs=GS)
                uw, us_b, ub, u_deq = pack_q4_random(MI, H, rng, gs=GS)
                dw, ds_b, db, d_deq = pack_q4_random(H, MI, rng, gs=GS)
                layer_ex.append((g_deq, u_deq, d_deq))

                slot_buf = bytearray()
                fmeta = []
                parts = [
                    ("gate.weight", gw, [MI, H // 8]),
                    ("gate.scales", gs_b, [MI, H // GS]),
                    ("gate.biases", gb, [MI, H // GS]),
                    ("up.weight", uw, [MI, H // 8]),
                    ("up.scales", us_b, [MI, H // GS]),
                    ("up.biases", ub, [MI, H // GS]),
                    ("down.weight", dw, [H, MI // 8]),
                    ("down.scales", ds_b, [H, MI // GS]),
                    ("down.biases", db, [H, MI // GS]),
                ]
                for fname, raw, sh in parts:
                    pad = (-len(slot_buf)) & 63
                    if pad:
                        slot_buf.extend(b"\x00" * pad)
                    fmeta.append({"name": fname, "offset": len(slot_buf), "nbytes": len(raw), "shape": sh})
                    slot_buf.extend(raw)
                # Align expert_bytes to 4096 bytes for MTLIO
                pad4k = (-len(slot_buf)) & 4095
                if pad4k:
                    slot_buf.extend(b"\x00" * pad4k)
                if expert_fields_meta is None:
                    expert_fields_meta = fmeta
                    expert_bytes = len(slot_buf)
                self.experts_raw.extend(slot_buf)
            self.experts_deq.append(layer_ex)

        norm_base = 0.0 if spec["rms_one_plus"] else 1.0
        self.final_norm = add_bf16_vec("model.norm.weight", [norm_base + rng.uniform(-0.1, 0.1) for _ in range(H)])
        self.lm_head, _ = add_q4("lm_head", V, H)
        self.expert_fields_meta = expert_fields_meta
        self.expert_bytes = expert_bytes

    def make_cold(self, down_bits, pick, seed=7):
        """D33: turn experts with pick(l, e) into H128-rotated cold experts (fmt 1 = Q2 gate/up + Q3 down,
        fmt 2 = Q2 everywhere) with an expert_index.bin; the reference uses their unrotated equivalents."""
        s = self.spec
        L, E, H, MI, GS = s["num_layers"], s["num_experts"], s["hidden_size"], s["moe_inter"], s.get("group_size", 64)
        rng = random.Random(seed)
        fmt = 1 if down_bits == 3 else 2
        fields, off = [], 0
        for name, r, c, b in (("gate", MI, H, 2), ("up", MI, H, 2), ("down", H, MI, down_bits)):
            wb, sb = r * c * b // 8, r * (c // GS) * 2
            fields += [{"name": name + ".weight", "offset": off, "nbytes": wb},
                       {"name": name + ".scales", "offset": off + wb, "nbytes": sb},
                       {"name": name + ".biases", "offset": off + wb + sb, "nbytes": sb}]
            off += wb + 2 * sb
        cold_bytes = (off + 4095) // 4096 * 4096
        raw = bytearray()
        index = []
        n_cold = 0
        for l in range(L):
            for e in range(E):
                slot = l * E + e
                if not pick(l, e):
                    index.append((len(raw), self.expert_bytes, 0))
                    raw += self.experts_raw[slot * self.expert_bytes:(slot + 1) * self.expert_bytes]
                    continue
                buf = bytearray(cold_bytes)
                mats = []
                for m, (r, c, b) in enumerate(((MI, H, 2), (MI, H, 2), (H, MI, down_bits))):
                    wbytes, sbytes, bbytes, deq_rot = pack_cold_random(r, c, b, rng, GS)
                    for k, part in enumerate((wbytes, sbytes, bbytes)):
                        f = fields[3 * m + k]
                        assert len(part) == f["nbytes"]
                        buf[f["offset"]:f["offset"] + len(part)] = part
                    mats.append(fwht128_rows(deq_rot))
                self.experts_deq[l][e] = tuple(mats)
                index.append((len(raw), cold_bytes, fmt))
                raw += buf
                n_cold += 1
        self.experts_raw = raw
        self.expert_index = index
        self.cold_meta = {"fmt_id": fmt, "rotation": "hadamard128", "gate_up_bits": 2, "down_bits": down_bits,
                          "group_size": GS, "expert_bytes": cold_bytes, "cold_count": n_cold, "fields": fields}

    def write_bundle(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "resident.bin"), "wb") as f:
            f.write(self.res_buf)
        with open(os.path.join(out_dir, "embed.bin"), "wb") as f:
            f.write(self.embed_bytes)
        with open(os.path.join(out_dir, "experts.bin"), "wb") as f:
            f.write(self.experts_raw)

        s = self.spec
        tcfg = {
            "num_hidden_layers": s["num_layers"],
            "hidden_size": s["hidden_size"],
            "num_attention_heads": s["num_attention_heads"],
            "num_key_value_heads": s["num_key_value_heads"],
            "head_dim": s["head_dim"],
            "rotary_dim": s["rotary_dim"],
            "rope_theta": s["rope_theta"],
            "rms_norm_eps": s["rms_eps"],
            "rms_one_plus": s["rms_one_plus"],
            "num_experts": s["num_experts"],
            "num_experts_per_tok": s["top_k"],
            "moe_intermediate_size": s["moe_inter"],
            "vocab_size": s["vocab_size"],
            "eos_token_id": s["vocab_size"] - 1,
            "norm_topk_prob": s.get("norm_topk_prob", True),
            "router_sigmoid": s.get("router_sigmoid", False),
            "router_top_k_first": s.get("router_top_k_first", False),
        }
        if s["has_shared_expert"]:
            tcfg["shared_expert_intermediate_size"] = s["shared_inter"]
        manifest = {
            "format": "q4mob",
            "text_config": tcfg,
            "resident": {
                "total_bytes": len(self.res_buf),
                "tensors": self.tensors_meta,
            },
            "embed": self.embed_meta,
            "experts": {
                "num_layers": s["num_layers"],
                "num_experts": s["num_experts"],
                "top_k": s["top_k"],
                "group_size": s.get("group_size", 64),
                "expert_bytes": self.expert_bytes,
                "fields": self.expert_fields_meta,
            },
        }
        if getattr(self, "expert_index", None):
            with open(os.path.join(out_dir, "expert_index.bin"), "wb") as f:
                for o, nb, fm in self.expert_index:
                    f.write(struct.pack("<QII", o, nb, fm))
            manifest["experts"]["index_file"] = "expert_index.bin"
            manifest["experts"]["cold_format"] = self.cold_meta
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    def reference_generate(self, prompt_ids, max_new):
        s = self.spec
        L = s["num_layers"]
        H = s["hidden_size"]
        QH = s["num_attention_heads"]
        KVH = s["num_key_value_heads"]
        HD = s["head_dim"]
        RD = s["rotary_dim"]
        TH = s["rope_theta"]
        EPS = s["rms_eps"]
        ONEP = s["rms_one_plus"]
        SCALE = 1.0 / math.sqrt(HD)
        GQA = QH // KVH

        # KV caches: [L][kvh][pos] -> vec[HD]
        k_cache = [[[] for _ in range(KVH)] for _ in range(L)]
        v_cache = [[[] for _ in range(KVH)] for _ in range(L)]

        def forward_one(tok_id, pos):
            x = list(self.embed[tok_id])
            for l in range(L):
                lw = self.layers[l]
                # Pre-attn norm
                xn = rmsnorm(x, lw["in_norm"], EPS, ONEP)
                qp = matvec(lw["q"], xn, lw["q_b"])
                kp = matvec(lw["k"], xn, lw["k_b"])
                vp = matvec(lw["v"], xn, lw["v_b"])

                q_heads = []
                g_heads = []
                for h in range(QH):
                    if s["attn_has_gate"]:
                        qv = qp[h * 2 * HD:h * 2 * HD + HD]
                        gv = qp[h * 2 * HD + HD:(h + 1) * 2 * HD]
                        g_heads.append(gv)
                    else:
                        qv = qp[h * HD:(h + 1) * HD]
                    if s["attn_has_qk_norm"]:
                        qv = rmsnorm(qv, lw["q_norm"], EPS, ONEP)
                    qv = apply_rope(qv, pos, RD, TH)
                    q_heads.append(qv)

                for kh in range(KVH):
                    kv = kp[kh * HD:(kh + 1) * HD]
                    if s["attn_has_qk_norm"]:
                        kv = rmsnorm(kv, lw["k_norm"], EPS, ONEP)
                    kv = apply_rope(kv, pos, RD, TH)
                    # BF16 KV cache roundtrip to match Metal KV store
                    kv = [bf16_to_f32(f32_to_bf16(v)) for v in kv]
                    vv = [bf16_to_f32(f32_to_bf16(v)) for v in vp[kh * HD:(kh + 1) * HD]]
                    k_cache[l][kh].append(kv)
                    v_cache[l][kh].append(vv)

                # SDPA
                attn_cat = []
                seq_len = pos + 1
                for h in range(QH):
                    kh = h // GQA
                    qh = q_heads[h]
                    scores = [dot(qh, k_cache[l][kh][t]) * SCALE for t in range(seq_len)]
                    m = max(scores)
                    ex = [math.exp(sc - m) for sc in scores]
                    esum = sum(ex)
                    probs = [v / esum for v in ex]
                    out_h = [0.0] * HD
                    for t in range(seq_len):
                        pt = probs[t]
                        vt = v_cache[l][kh][t]
                        for d in range(HD):
                            out_h[d] += pt * vt[d]
                    if s["attn_has_gate"]:
                        gh = g_heads[h]
                        out_h = [o * sigmoid(g) for o, g in zip(out_h, gh)]
                    attn_cat.extend(out_h)

                ao = matvec(lw["o"], attn_cat, lw["o_b"])
                x = [xi + ai for xi, ai in zip(x, ao)]

                # Pre-MLP norm
                xm = rmsnorm(x, lw["post_norm"], EPS, ONEP)
                rlog = matvec(lw["router"], xm, lw["router_b"])
                eids, ews = router_topk_ref(
                    rlog, s["top_k"],
                    s.get("norm_topk_prob", True),
                    s.get("router_sigmoid", False),
                    s.get("router_top_k_first", False),
                )

                moe_out = [0.0] * H
                for eid, ew in zip(eids, ews):
                    gw, uw, dw = self.experts_deq[l][eid]
                    g_act = matvec(gw, xm)
                    u_act = matvec(uw, xm)
                    hid = [silu(gv) * uv for gv, uv in zip(g_act, u_act)]
                    yd = matvec(dw, hid)
                    for d in range(H):
                        moe_out[d] += ew * yd[d]

                if s["has_shared_expert"]:
                    sg = matvec(lw["sh_g"], xm)
                    su = matvec(lw["sh_u"], xm)
                    sh = [silu(gv) * uv for gv, uv in zip(sg, su)]
                    sy = matvec(lw["sh_d"], sh)
                    if s["has_shared_gate"]:
                        gs_val = sigmoid(matvec(lw["sh_gate"], xm)[0])
                        for d in range(H):
                            moe_out[d] += gs_val * sy[d]
                    else:
                        for d in range(H):
                            moe_out[d] += sy[d]

                x = [xi + mi for xi, mi in zip(x, moe_out)]

            xf = rmsnorm(x, self.final_norm, EPS, ONEP)
            logits = matvec(self.lm_head, xf)
            return logits

        pos = 0
        last_logits = None
        for tid in prompt_ids:
            last_logits = forward_one(tid, pos)
            pos += 1

        gen = []
        top5_step1 = None
        for step in range(max_new):
            best = max(range(len(last_logits)), key=lambda i: last_logits[i])
            gen.append(best)
            if best == s["vocab_size"] - 1 or len(gen) >= max_new:
                break
            last_logits = forward_one(best, pos)
            pos += 1
            if step == 0:
                order = sorted(range(len(last_logits)), key=lambda i: -last_logits[i])[:5]
                top5_step1 = [(i, last_logits[i]) for i in order]
        return gen, top5_step1


def run_cli(cli_path, metal_path, bundle_dir, prompt_ids, max_new, cache_slots,
            kv_quant="bf16", extra_env=None, extra_args=None):
    cmd = [
        cli_path, bundle_dir,
        "--metal", metal_path,
        "--ids", ",".join(str(x) for x in prompt_ids),
        "--max-new", str(max_new),
        "--cache", str(cache_slots),
        "--kv-quant", kv_quant,
    ]
    if extra_args:
        cmd.extend(extra_args)
    env = os.environ.copy()
    env["UNDERTOW_TOP5_AT"] = "1"
    env["UNDERTOW_NO_PROFILE_SAVE"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    gen_ids = None
    top5 = []
    loaded_line = ""
    result_line = ""
    for line in proc.stdout.splitlines():
        if line.startswith("loaded "):
            loaded_line = line
        elif line.startswith("GEN_IDS:"):
            gen_ids = [int(x) for x in line.split()[1:]]
        elif line.startswith("TOP5@1:"):
            # parse (id val)
            s = line[len("TOP5@1:"):].strip()
            for part in s.split(")"):
                part = part.strip()
                if part.startswith("("):
                    a, b = part[1:].split()
                    top5.append((int(a), float(b)))
        elif line.startswith("RESULT "):
            result_line = line
    return gen_ids, top5, loaded_line, result_line


def run_cli_batch(cli_path, metal_path, bundle_dir, prompts, max_new, cache_slots, kv_quant="bf16", extra_env=None,
                  extra_args=None, hits=None):
    """D30: B independent slots decoded together; returns per-slot ids and the CLI's alone-vs-together verdict.
    D31: extra_args (e.g. --fork); `hits` (a list) receives each slot's prefix-store hit length."""
    cmd = [
        cli_path, bundle_dir, "--metal", metal_path,
        "--batch", str(len(prompts)), "--batch-ref",
        "--ids-list", ";".join(",".join(str(x) for x in p) for p in prompts),
        "--max-new", str(max_new), "--cache", str(cache_slots), "--kv-quant", kv_quant,
    ] + list(extra_args or [])
    env = os.environ.copy()
    env["UNDERTOW_NO_PROFILE_SAVE"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode not in (0, 3):
        raise RuntimeError(f"CLI batch failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    slots = {}
    parity = ""
    for line in proc.stdout.splitlines():
        if line.startswith("SLOT ") and "GEN_IDS:" in line:
            k = int(line.split()[1])
            slots[k] = [int(x) for x in line.split("GEN_IDS:")[1].split()]
            if hits is not None and "prefix_hit=" in line:
                hits.append(int(line.split("prefix_hit=")[1].split()[0]))
        elif line.startswith("PARITY "):
            parity = line
    return [slots.get(k) for k in range(len(prompts))], parity


def batch_prompts_for(prompt_ids, vocab):
    """Four prompts of different lengths and content, so the slots sit at different positions."""
    return [
        list(prompt_ids),
        [(t * 7 + 3) % vocab for t in prompt_ids[:-3]],
        list(reversed(prompt_ids))[:5],
        [(t + 11) % vocab for t in prompt_ids] + [1, 2],
    ]


def compare_top5(ref_top5, gpu_top5):
    ref_map = dict(ref_top5)
    diffs = []
    for tid, val in gpu_top5:
        if tid in ref_map:
            diffs.append(abs(val - ref_map[tid]))
    return max(diffs) if diffs else 999.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--keep-dir", default="")
    args = ap.parse_args()

    cases = [
        (
            "Case A: Qwen3-style GQA-MoE (4L h=512 8Q/2KV hd=64 E=16 k=4 mi=256 QK-norm BF16-emb)",
            {
                "num_layers": 4, "hidden_size": 512,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
                "rotary_dim": 64, "rope_theta": 1000000.0, "rms_eps": 1e-6,
                "rms_one_plus": False, "num_experts": 16, "top_k": 4, "moe_inter": 256,
                "vocab_size": 128, "has_shared_expert": False, "has_shared_gate": False,
                "attn_has_qk_norm": True, "attn_has_gate": False,
                "embed_bits": 16, "group_size": 64,
            },
            [3, 17, 42, 8, 91, 12, 65, 29, 74, 5, 11, 88, 22, 51, 9, 33, 7, 19],  # 18 tokens -> wide PF_T!
            8,
            [
                ("T=1 pipelined BF16-KV", "bf16", {}),
                ("T=1 pipelined Q8-KV", "q8", {}),
                ("Wide PF_T pipelined BF16-KV", "bf16", {"UNDERTOW_BATCHED_PREFILL": "1"}),
                ("T=1 UNDERTOW_SYNC=1 BF16-KV", "bf16", {"UNDERTOW_SYNC": "1"}),
                ("Low-cache eviction (cache=16)", "bf16", {"_CACHE": "16"}),
                ("Zero-RAM --spec N-Gram (T<=8)", "bf16", {"_ARGS": "--spec"}),
                ("Wide T=8 Spec Verify (oracle)", "bf16", {"_ARGS": "--spec --max-drafts 7", "_ORACLE": "1"}),
            ],
        ),
        (
            "Case B: GPT-OSS/GLM large-inter GQA-MoE (2L h=1024 8Q/2KV hd=128 partialRoPE E=10 k=4 mi=768>512 +shared +biases topk-first Q8-emb)",
            {
                "num_layers": 2, "hidden_size": 1024,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
                "rotary_dim": 64, "rope_theta": 500000.0, "rms_eps": 1e-5,
                "rms_one_plus": False, "num_experts": 10, "top_k": 4, "moe_inter": 768,
                "vocab_size": 128, "has_shared_expert": True, "has_shared_gate": False,
                "shared_inter": 512, "attn_has_qk_norm": False, "attn_has_gate": False,
                "attn_biases": True, "router_bias": True, "router_top_k_first": True,
                "embed_bits": 8, "group_size": 64,
            },
            [4, 21, 55, 13, 82, 37, 64, 9, 101, 18, 44, 72],  # 12 tokens -> wide PF_T with ng_inter=12 > 8!
            6,
            [
                ("T=1 pipelined BF16-KV", "bf16", {}),
                ("Wide PF_T (mi=768 blocked) BF16-KV", "bf16", {"UNDERTOW_BATCHED_PREFILL": "1"}),
                ("T=1 pipelined Q8-KV", "q8", {}),
            ],
        ),
        (
            "Case C: GLM-style sigmoid + hd=256 + attn_gate + shared_gate + rms_one_plus",
            {
                "num_layers": 2, "hidden_size": 512,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256,
                "rotary_dim": 64, "rope_theta": 10000000.0, "rms_eps": 1e-6,
                "rms_one_plus": True, "num_experts": 16, "top_k": 4, "moe_inter": 256,
                "vocab_size": 128, "has_shared_expert": True, "has_shared_gate": True,
                "shared_inter": 256, "attn_has_qk_norm": True, "attn_has_gate": True,
                "router_sigmoid": True, "embed_bits": 16, "group_size": 64,
            },
            [2, 19, 31, 7, 45, 12, 28, 50, 14, 39],
            6,
            [
                ("T=1 pipelined BF16-KV", "bf16", {}),
                ("Wide PF_T pipelined BF16-KV", "bf16", {"UNDERTOW_BATCHED_PREFILL": "1"}),
            ],
        ),
    ]
    # D33: cold experts. Half of the experts are H128-rotated compressed experts read through expert_index.bin:
    # fmt 1 (Q2 gate/up + Q3 down, D11) and fmt 2 (Q2 everywhere, D33), on every MoE kernel family.
    cold_spec = {
        "num_layers": 2, "hidden_size": 256,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "rotary_dim": 64, "rope_theta": 1000000.0, "rms_eps": 1e-6,
        "rms_one_plus": False, "num_experts": 8, "top_k": 2, "moe_inter": 128,
        "vocab_size": 128, "has_shared_expert": False, "has_shared_gate": False,
        "attn_has_qk_norm": True, "attn_has_gate": False,
        "embed_bits": 16, "group_size": 64,
    }
    cold_runs = [
        ("T=1 pipelined BF16-KV", "bf16", {}),
        ("Wide PF_T pipelined BF16-KV", "bf16", {"UNDERTOW_BATCHED_PREFILL": "1"}),
        ("Low-cache eviction (cache=4)", "bf16", {"_CACHE": "4"}),
        ("Zero-RAM --spec N-Gram (T<=8)", "bf16", {"_ARGS": "--spec"}),
    ]
    cold_prompt = [3, 17, 42, 8, 91, 12, 65, 29, 74, 5, 11, 88, 22, 51, 9, 33, 7, 19]
    for dn_bits in (3, 2):
        cases.append((f"Case D{1 if dn_bits == 3 else 2}: cold experts fmt {1 if dn_bits == 3 else 2} "
                      f"(H128 Q2 gate/up + Q{dn_bits} down, half of the experts, 2L h=256 E=8 k=2 mi=128)",
                      cold_spec, cold_prompt, 8, cold_runs,
                      {"down_bits": dn_bits, "pick": lambda l, e: (l * 8 + e) % 2 == 0}))

    work = args.keep_dir if args.keep_dir else tempfile.mkdtemp(prefix="undertow_gqa_test_")
    all_ok = True
    try:
        for idx, case in enumerate(cases):
            title, spec, prompt_ids, max_new, runs = case[:5]
            cold = case[5] if len(case) > 5 else None
            print(f"\n=== {title} ===")
            t0 = time.time()
            model = SyntheticModel(spec, seed=100 + idx)
            if cold:
                model.make_cold(cold["down_bits"], cold["pick"])
            bdir = os.path.join(work, f"case_{idx}")
            model.write_bundle(bdir)
            ref_ids, ref_top5 = model.reference_generate(prompt_ids, max_new)
            print(f"  packed + ref in {time.time() - t0:.2f}s | ref GEN_IDS: {ref_ids}")
            if ref_top5:
                print("  ref TOP5@1:", " ".join(f"({i} {v:.4f})" for i, v in ref_top5))

            for label, kvq, env_ov in runs:
                env_clean = dict(env_ov)
                cache = int(env_clean.pop("_CACHE", "64"))
                xargs = env_clean.pop("_ARGS", "").split()
                if env_clean.pop("_ORACLE", ""):
                    of = os.path.join(work, f"oracle_{idx}.txt")
                    with open(of, "w") as f:
                        f.write("GEN_IDS: " + " ".join(str(x) for x in ref_ids) + "\n")
                    env_clean["UNDERTOW_ORACLE"] = of
                gpu_ids, gpu_top5, loaded, res = run_cli(
                    args.cli, args.metal, bdir, prompt_ids, max_new, cache, kvq, env_clean, xargs
                )
                id_match = (gpu_ids == ref_ids)
                max_diff = compare_top5(ref_top5, gpu_top5) if (ref_top5 and gpu_top5) else 0.0
                status = "PASS" if id_match else "FAIL"
                if not id_match:
                    all_ok = False
                print(f"  [{status}] {label:36s} | ids_match={id_match} max_logit_diff={max_diff:.5f} | gpu={gpu_ids}")
                if not id_match:
                    print(f"         loaded: {loaded}")
                    print(f"         gpu TOP5@1: {gpu_top5}")

            # D30: B=4 slots decoded together, each checked against the reference for its own prompt
            # and against the same slot decoded alone (bitwise batch invariance).
            prompts = batch_prompts_for(prompt_ids, spec["vocab_size"])
            refs = [ref_ids] + [model.reference_generate(p, max_new)[0] for p in prompts[1:]]
            for kvq in (("bf16", "q8") if idx == 0 else ("bf16",)):
                got, parity = run_cli_batch(args.cli, args.metal, bdir, prompts, max_new, 64, kvq)
                ok = all(g == r for g, r in zip(got, refs)) and parity.startswith("PARITY PASS")
                if not ok:
                    all_ok = False
                print(f"  [{'PASS' if ok else 'FAIL'}] {'B=4 multi-slot decode ' + kvq.upper() + '-KV':36s} | "
                      f"slots_match_ref={[g == r for g, r in zip(got, refs)]} | {parity}")
                if not ok:
                    for k, (g, r) in enumerate(zip(got, refs)):
                        print(f"         slot {k}: gpu={g} ref={r}")

            # D31: a 300-token common prefix. Slot 1 stores an anchor at the shared chunk boundary, slots 2-3
            # restore it; every slot must still equal the reference and its own cold run (store off) bitwise.
            # Then --fork: slot 0 is prefilled once and copied into slots 1-3.
            if idx != 0:
                continue
            V = spec["vocab_size"]
            common = [(i * 37 + 5) % (V - 1) for i in range(300)]
            sp = [common + [(t + 3 * k) % (V - 1) for t in prompt_ids[:6]] for k in range(4)]
            sp_refs = [model.reference_generate(p, max_new)[0] for p in sp]
            hits = []
            got, parity = run_cli_batch(args.cli, args.metal, bdir, sp, max_new, 64, "q8", hits=hits)
            ok = all(g == r for g, r in zip(got, sp_refs)) and parity.startswith("PARITY PASS") and max(hits or [0]) > 0
            all_ok = all_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {'B=4 shared 300-token prefix':36s} | "
                  f"slots_match_ref={[g == r for g, r in zip(got, sp_refs)]} prefix_hits={hits} | {parity}")
            got_f, parity = run_cli_batch(args.cli, args.metal, bdir, sp[:1] * 4, max_new, 64, "q8", extra_args=["--fork"])
            ok = all(g == sp_refs[0] for g in got_f) and parity.startswith("PARITY PASS")
            all_ok = all_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {'B=4 fork of one prefill':36s} | "
                  f"slots_match_ref={[g == sp_refs[0] for g in got_f]} | {parity}")
    finally:
        if not args.keep_dir:
            shutil.rmtree(work, ignore_errors=True)

    print("\n" + ("ALL GQA-MOE PARITY TESTS PASSED!" if all_ok else "SOME TESTS FAILED!"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
