#!/usr/bin/env python3
"""NumPy reference for DFlash2 block-diffusion drafters (SGLang `DFlash2DraftModel`) on q4mob targets.

Reads every shape from the HF draft `config.json` (layers, widths, heads, block size, taps, mask id, conv,
selector), so any DFlash2 checkpoint works. Math follows SGLang `models/dflash.py` (commit c19e9c7d):
context features -> fc -> hidden_norm -> per-layer K/V (k_norm, RoPE); block [anchor, mask x (B-1)] through
pre-norm layers with grouped dynamic 2-tap convolutions around attention and MLP; final norm; target lm_head
top-k per slot; low-rank selector greedy walk.

Modes:
  al     offline acceptance from a tap dump of a T=1 greedy run (UNDERTOW_TAP_DUMP), for every candidate tap
         definition: how many greedy tokens per verify step the drafter would give.
  block  dump one block's draft logits / drafts for parity checks against the Metal drafter.

Usage:
  python tools/dflash2_ref.py al --draft DIR --bundle BUNDLE --taps taps.bin --run run.txt --tap-layers 19,...
"""

import argparse
import json
import os
import struct
import sys

import numpy as np


# ---------------------------------------------------------------- loading
def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for k, v in hdr.items():
        a, b = v["data_offsets"]
        raw = mm[a:b]
        if v["dtype"] == "BF16":
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F32":
            arr = raw.view(np.float32)
        elif v["dtype"] == "F16":
            arr = raw.view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"{k}: dtype {v['dtype']}")
        out[k] = np.asarray(arr).reshape(v["shape"])
    return out


def bf16(raw_u16):
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


class Target:
    """Embedding and lm_head of a q4mob bundle (dequantized, float32)."""

    def __init__(self, bundle):
        self.m = json.load(open(os.path.join(bundle, "manifest.json")))
        self.bundle = bundle
        e = self.m["embed"]
        self.e = e
        self.emb_mm = np.memmap(os.path.join(bundle, e["file"]), dtype=np.uint8, mode="r")
        self.hidden = self.m["text_config"]["hidden_size"]
        self._head = None

    def embed(self, ids):
        e, H = self.e, self.hidden
        out = np.empty((len(ids), H), np.float32)
        gs = e.get("group_size", 64)
        for i, t in enumerate(ids):
            row = np.asarray(self.emb_mm[t * e["row_bytes"]:(t + 1) * e["row_bytes"]])
            if e["bits"] == 16:
                out[i] = bf16(row[:H * 2].view(np.uint16))
                continue
            wb, sb = e["weight_bytes"], e["scales_bytes"]
            s = bf16(row[wb:wb + sb].view(np.uint16))
            b = bf16(row[wb + sb:wb + 2 * sb].view(np.uint16))
            if e["bits"] == 8:
                q = row[:wb].astype(np.float32)
            else:
                q = np.empty(H, np.float32)
                q[0::2] = row[:wb] & 0x0F
                q[1::2] = row[:wb] >> 4
            out[i] = (q.reshape(-1, gs) * s[:, None] + b[:, None]).reshape(-1)
        return out

    def head(self):
        if self._head is not None:
            return self._head
        r = self.m["resident"]
        t = r["tensors"]
        mm = np.memmap(os.path.join(self.bundle, r["file"]), dtype=np.uint8, mode="r")

        def get(name):
            d = t[name]
            return np.asarray(mm[d["offset"]:d["offset"] + d["nbytes"]]), d

        name = next(k for k in t if k.endswith("lm_head.weight"))
        base = name[: -len(".weight")]
        w, wd = get(name)
        if wd["dtype"] == "BF16":
            self._head = bf16(w.view(np.uint16)).reshape(wd["shape"])
            return self._head
        bits, gs = wd["bits"], wd["group_size"]
        s = bf16(get(base + ".scales")[0].view(np.uint16)).reshape(wd["shape"][0], -1)
        b = bf16(get(base + ".biases")[0].view(np.uint16)).reshape(wd["shape"][0], -1)
        words = w.view(np.uint32).reshape(wd["shape"][0], -1)
        per = 32 // bits
        mask = (1 << bits) - 1
        rows, cols = words.shape[0], words.shape[1] * per
        q = np.empty((rows, cols), np.float32)
        for j in range(per):
            q[:, j::per] = (words >> (bits * j)) & mask
        q = q.reshape(rows, -1, gs)
        q *= s[:, :, None]
        q += b[:, :, None]
        self._head = q.reshape(rows, cols)
        return self._head


# ---------------------------------------------------------------- draft model
def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def load_packed(ddir):
    """Dequantize an Undertow dflash2-v1 sidecar back to float32 tensors under their checkpoint names."""
    man = json.load(open(os.path.join(ddir, "dflash2_manifest.json")))
    mm = np.memmap(os.path.join(ddir, man["file"]), dtype=np.uint8, mode="r")
    T = man["tensors"]
    W = {}
    for name, d in T.items():
        if name.endswith((".scales", ".biases")):
            continue
        raw = np.asarray(mm[d["offset"]:d["offset"] + d["nbytes"]])
        if d["dtype"] == "F32":
            W[name] = raw.view(np.float32).reshape(d["shape"])
        elif d["dtype"] == "BF16":
            W[name] = bf16(raw.view(np.uint16)).reshape(d["shape"])
        else:
            bits, gs = d["bits"], d["group_size"]
            base = name[: -len(".weight")]
            rows, cols = d["logical_shape"]
            sd, bd = T[base + ".scales"], T[base + ".biases"]
            sc = bf16(np.asarray(mm[sd["offset"]:sd["offset"] + sd["nbytes"]]).view(np.uint16)).reshape(rows, -1)
            bi = bf16(np.asarray(mm[bd["offset"]:bd["offset"] + bd["nbytes"]]).view(np.uint16)).reshape(rows, -1)
            words = raw.view(np.uint32).reshape(rows, -1)
            per, mask = 32 // bits, (1 << bits) - 1
            q = np.empty((rows, cols), np.float32)
            for j in range(per):
                q[:, j::per] = (words >> (bits * j)) & mask
            W[name] = (q.reshape(rows, -1, gs) * sc[..., None] + bi[..., None]).reshape(rows, cols)
    return man["config"], W


class Draft:
    def __init__(self, ddir):
        if os.path.exists(os.path.join(ddir, "dflash2_manifest.json")):
            conf, self.W = load_packed(ddir)
        else:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from pack_dflash2 import hf_conf
            conf = hf_conf(json.load(open(os.path.join(ddir, "config.json"))))
            self.W = {k.removeprefix("model."): v for k, v in load_safetensors(os.path.join(ddir, "model.safetensors")).items()}
        self.conf = conf
        self.L = conf["num_hidden_layers"]
        self.H = conf["hidden_size"]
        self.nh = conf["num_attention_heads"]
        self.nkv = conf["num_key_value_heads"]
        self.hd = conf["head_dim"]
        self.eps = conf["rms_norm_eps"]
        self.theta = conf["rope_theta"]
        self.B = conf["block_size"]
        self.taps = list(conf["target_layer_ids"])
        self.mask_id = conf["mask_token_id"]
        self.ksz = conf["conv_kernel_size"]
        self.gsz = conf["conv_group_size"]
        self.topk = conf["selector_top_k"]
        self.out_mult = conf["output_multiplier"]
        self.softcap = conf["final_logit_softcapping"]
        self.v_scale = conf["attention_value_scale"]
        self.window = conf["layer_windows"]
        self.causal = conf["is_causal"]

    def w(self, k):
        return self.W[k]

    def rope(self, x, pos):  # x [N, heads, hd], neox style, full rotary
        half = self.hd // 2
        inv = self.theta ** (-np.arange(0, half, dtype=np.float64) * 2.0 / self.hd)
        ang = np.asarray(pos, np.float64)[:, None] * inv[None, :]
        c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def context(self, feats, pos):
        """feats [N, n_taps*H] -> per-layer (K [N,nkv,hd] roped, V [N,nkv,hd])."""
        c = rms(feats @ self.w("fc.weight").T, self.w("hidden_norm.weight"), self.eps)
        kv = []
        for i in range(self.L):
            p = f"layers.{i}.self_attn."
            k = (c @ self.w(p + "k_proj.weight").T).reshape(-1, self.nkv, self.hd)
            v = (c @ self.w(p + "v_proj.weight").T).reshape(-1, self.nkv, self.hd)
            if self.v_scale is not None:
                v = v * float(self.v_scale)
            k = self.rope(rms(k, self.w(p + "k_norm.weight"), self.eps), pos)
            kv.append((k, v))
        return kv

    def conv_prepare(self, pre, h):
        if self.ksz == 0:
            return h, None
        G = self.H // self.gsz
        coef = (h @ self.w(pre + "kernel_projection.weight").T).reshape(h.shape[0], 2, self.ksz, G)
        return self.conv(h, coef[:, 0], self.w(pre + "base_kernel")[0]), coef[:, 1]

    def conv(self, x, delta, base):  # x [T,H], delta [T,taps,G], base [taps,H]
        T, G = x.shape[0], self.H // self.gsz
        k = base.reshape(1, self.ksz, G, self.gsz) + delta[..., None]  # [T,taps,G,gs]
        xb = x.reshape(T, G, self.gsz)
        out = k[:, 0] * xb
        posb = np.arange(T) % self.B
        for tap in range(1, self.ksz):
            sh = np.zeros_like(xb)
            sh[tap:] = xb[:-tap]
            sh[posb < tap] = 0
            out = out + k[:, tap] * sh
        return out.reshape(T, self.H)

    def attn(self, i, h, pos, ctx_kv, ctx_pos):
        p = f"layers.{i}.self_attn."
        T = h.shape[0]
        q = (h @ self.w(p + "q_proj.weight").T).reshape(T, self.nh, self.hd)
        k = (h @ self.w(p + "k_proj.weight").T).reshape(T, self.nkv, self.hd)
        v = (h @ self.w(p + "v_proj.weight").T).reshape(T, self.nkv, self.hd)
        if self.v_scale is not None:
            v = v * float(self.v_scale)
        q = self.rope(rms(q, self.w(p + "q_norm.weight"), self.eps), pos)
        k = self.rope(rms(k, self.w(p + "k_norm.weight"), self.eps), pos)
        K = np.concatenate([ctx_kv[0], k], 0)
        V = np.concatenate([ctx_kv[1], v], 0)
        kp = np.concatenate([ctx_pos, pos])
        qp = np.asarray(pos)
        allowed = np.ones((T, K.shape[0]), bool)
        if self.causal:
            allowed &= kp[None, :] <= qp[:, None]
        if self.window[i] > 0:
            allowed &= (qp[:, None] - kp[None, :]) < self.window[i]
        g = self.nh // self.nkv
        out = np.empty((T, self.nh, self.hd), np.float32)
        scale = self.hd ** -0.5
        for hh in range(self.nh):
            kv = hh // g
            s = (q[:, hh] @ K[:, kv].T) * scale
            s = np.where(allowed, s, -np.inf)
            s = s - s.max(-1, keepdims=True)
            e = np.exp(s)
            out[:, hh] = (e / e.sum(-1, keepdims=True)) @ V[:, kv]
        return out.reshape(T, -1) @ self.w(p + "o_proj.weight").T

    def forward_block(self, x, pos, ctx_kv, ctx_pos):
        r = None
        mlp_out, mlp_coef = None, None
        for i in range(self.L):
            p = f"layers.{i}."
            if r is None:
                r = x
            else:
                if mlp_coef is not None:
                    mlp_out = self.conv(mlp_out, mlp_coef, self.w(p_prev + "mlp_conv.base_kernel")[1])
                r = mlp_out + r
            h = rms(r, self.w(p + "input_layernorm.weight"), self.eps)
            h, a_coef = self.conv_prepare(p + "attention_conv.", h)
            a = self.attn(i, h, pos, ctx_kv[i], ctx_pos)
            if a_coef is not None:
                a = self.conv(a, a_coef, self.w(p + "attention_conv.base_kernel")[1])
            r = a + r
            h = rms(r, self.w(p + "post_attention_layernorm.weight"), self.eps)
            h, mlp_coef = self.conv_prepare(p + "mlp_conv.", h)
            gt = h @ self.w(p + "mlp.gate_proj.weight").T
            up = h @ self.w(p + "mlp.up_proj.weight").T
            mlp_out = (gt / (1.0 + np.exp(-gt)) * up) @ self.w(p + "mlp.down_proj.weight").T
            p_prev = p
        if mlp_coef is not None:
            mlp_out = self.conv(mlp_out, mlp_coef, self.w(p_prev + "mlp_conv.base_kernel")[1])
        return rms(mlp_out + r, self.w("norm.weight"), self.eps)

    def unary(self, logits):
        x = logits * self.out_mult
        if self.softcap:
            x = np.tanh(x / self.softcap) * self.softcap
        return x

    def select(self, y, head, anchor):
        """y [B-1,H] draft hidden of proposal slots -> greedy drafts [B-1], plus candidate ids."""
        logits = y @ head.T
        part = np.argpartition(-logits, self.topk, axis=-1)[:, : self.topk]
        order = np.argsort(-np.take_along_axis(logits, part, -1), axis=-1)
        cand = np.take_along_axis(part, order, -1)
        U = self.unary(np.take_along_axis(logits, cand, -1))
        if "candidate_selector.hidden_projection.weight" not in self.W:
            return cand[:, 0], cand
        g = y @ self.w("candidate_selector.hidden_projection.weight").T
        A = self.w("candidate_selector.predecessor_codebook")
        Bc = self.w("candidate_selector.successor_codebook")
        out, pred = [], anchor
        for e in range(y.shape[0]):
            sc = U[e] + (A[pred] * g[e]) @ Bc[cand[e]].T
            pick = cand[e, int(np.argmax(sc))]
            out.append(int(pick))
            pred = pick
        return np.array(out), cand

    def draft(self, tgt, head, anchor, P, ctx_kv, ctx_pos):
        ids = [anchor] + [self.mask_id] * (self.B - 1)
        x = tgt.embed(ids)
        pos = np.arange(P, P + self.B)
        y = self.forward_block(x, pos, ctx_kv, ctx_pos)
        return self.select(y[1:], head, anchor), y


# ---------------------------------------------------------------- tap dumps
def read_taps(path, n_taps, H, hc):
    hcw = H * hc
    per = 2 * hcw + 3 * H
    rec = 8 + 4 * per * n_taps
    raw = np.fromfile(path, dtype=np.uint8)
    n = raw.size // rec
    raw = raw[: n * rec].reshape(n, rec)
    hdr = raw[:, :8].copy().view(np.int32)
    body = raw[:, 8:].copy().view(np.float32).reshape(n, n_taps, per)
    d = {
        "tok": hdr[:, 0], "pos": hdr[:, 1],
        "s_prev": body[:, :, :hcw].reshape(n, n_taps, hc, H),
        "s": body[:, :, hcw:2 * hcw].reshape(n, n_taps, hc, H),
        "mix_l": body[:, :, 2 * hcw:2 * hcw + H],
        "mix_l1": body[:, :, 2 * hcw + H:2 * hcw + 2 * H],
        "final": body[:, :, 2 * hcw + 2 * H:],
    }
    return d


VARIANTS = {
    "mix_in_L": lambda d: d["mix_l"],
    "mix_in_L+1": lambda d: d["mix_l1"],
    "mean_after_L": lambda d: d["s"].mean(2),
    "sum_after_L": lambda d: d["s"].sum(2),
    "stream0_after_L": lambda d: d["s"][:, :, 0],
    "final_mix_after_L": lambda d: d["final"],
    "mean_before_L": lambda d: d["s_prev"].mean(2),
}


def gen_ids(run_path):
    for line in open(run_path):
        if line.startswith("GEN_IDS:"):
            return [int(v) for v in line[8:].split()]
    raise ValueError("no GEN_IDS in " + run_path)


def cmd_al(a):
    dr = Draft(a.draft)
    tgt = Target(a.bundle)
    head = tgt.head()
    tl = [int(v) for v in a.tap_layers.split(",")]
    hc = tgt.m["text_config"].get("hc_count", 1) if tgt.m["text_config"].get("hc_count") else 1
    d = read_taps(a.taps, len(tl), tgt.hidden, hc)
    gen = gen_ids(a.run)
    n_rec = len(d["tok"])
    seq = list(d["tok"]) + [gen[-1]]
    n_prompt = n_rec + 1 - len(gen)
    assert list(seq[n_prompt:]) == gen, "dump tokens do not line up with GEN_IDS"
    sel = [tl.index(L) for L in dr.taps]

    if 39 in tl or (tgt.m["text_config"]["num_hidden_layers"] - 1) in tl:  # lm_head / dump sanity
        li = tl.index(tgt.m["text_config"]["num_hidden_layers"] - 1)
        hfin = d["final"][n_prompt - 1:n_rec, li]
        am = (hfin @ head.T).argmax(-1)
        ok = int((am == np.array(gen[: len(am)])).sum())
        print(f"sanity: lm_head(final mix after last layer) argmax == GEN_IDS on {ok}/{len(am)} positions")

    names = a.variants.split(",") if a.variants else list(VARIANTS)
    res = {}
    for name in names:
        feats = VARIANTS[name](d)[:, sel].reshape(n_rec, -1).astype(np.float32)
        pos_all = d["pos"].astype(np.int64)
        kv_all = dr.context(feats, pos_all)
        n = n_prompt  # anchor index: the first generated token
        steps, produced, per_slot = 0, 0, np.zeros(dr.B - 1)
        cover = 0
        maxd = a.max_drafts or (dr.B - 1)
        while n < len(seq) - 1 and n - 1 < n_rec:
            ctx_kv = [(k[:n], v[:n]) for k, v in kv_all]
            (drafts, cand), _ = dr.draft(tgt, head, seq[n], int(pos_all[0]) + n, ctx_kv, pos_all[:n])
            truth = seq[n + 1:n + 1 + maxd]
            m = 0
            while m < len(truth) and m < maxd and drafts[m] == truth[m]:
                per_slot[m] += 1
                m += 1
            if truth:
                cover += int(truth[0] in cand[0])
            steps += 1
            produced += m + 1
            n += m + 1
        al = produced / max(1, steps)
        res[name] = al
        print(f"{name:20s} AL={al:.3f} steps={steps} tokens={produced} slot1_top{dr.topk}_cover={cover}/{steps} "
              f"per_slot={'/'.join(str(int(x)) for x in per_slot)}", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


def cmd_parity(a):
    """Replay an engine UNDERTOW_DFLASH_DUMP: recompute every draft block and compare hidden states, top-k
    candidates and drafts with the Metal drafter."""
    dr = Draft(a.draft)
    tgt = Target(a.bundle)
    head = tgt.head()
    nt, H = len(dr.taps), tgt.hidden
    raw = open(a.dump, "rb").read()
    o = 0
    feats, poss = [], []
    worst_rel, blocks, cand_eq, draft_eq, slot_eq, slots = 0.0, 0, 0, 0, 0, 0
    while o < len(raw):
        typ = struct.unpack_from("<i", raw, o)[0]
        if typ == 1:
            n, p0 = struct.unpack_from("<ii", raw, o + 4)
            o += 12
            f = np.frombuffer(raw, np.float32, n * nt * H, o).reshape(n, nt * H)
            o += 4 * n * nt * H
            feats.append(f)
            poss.append(np.arange(p0, p0 + n))
        elif typ == 2:
            anchor, P, B, K = struct.unpack_from("<iiii", raw, o + 4)
            o += 20
            y_m = np.frombuffer(raw, np.float32, B * H, o).reshape(B, H)
            o += 4 * B * H
            c_m = np.frombuffer(raw, np.int32, (B - 1) * K, o).reshape(B - 1, K)
            o += 4 * (B - 1) * K
            n = struct.unpack_from("<i", raw, o)[0]
            o += 4
            d_m = np.frombuffer(raw, np.int32, n, o)
            o += 4 * n
            F = np.concatenate(feats)
            Ps = np.concatenate(poss)
            kv = dr.context(F, Ps)
            (d_r, c_r), y_r = dr.draft(tgt, head, anchor, P, kv, Ps)
            y_r = y_r[:B]
            rel = float(np.abs(y_m - y_r).max() / (np.abs(y_r).max() + 1e-9))
            worst_rel = max(worst_rel, rel)
            blocks += 1
            cand_eq += int(all(set(c_m[e]) == set(c_r[e]) for e in range(B - 1)))
            draft_eq += int(list(d_m) == list(d_r[:n]))
            for e in range(n):
                slots += 1
                slot_eq += int(d_m[e] == d_r[e])
            if a.verbose:
                print(f"block P={P} rel={rel:.2e} drafts_metal={list(d_m)} drafts_ref={list(d_r[:n])}")
        else:
            raise ValueError(f"bad record type {typ} at {o}")
    print(f"parity: blocks={blocks} max_rel_err(hidden)={worst_rel:.3e} top{dr.topk}_sets_equal={cand_eq}/{blocks} "
          f"drafts_equal={draft_eq}/{blocks} slots_equal={slot_eq}/{slots}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("parity")
    q.add_argument("--draft", required=True)
    q.add_argument("--bundle", required=True)
    q.add_argument("--dump", required=True)
    q.add_argument("--verbose", action="store_true")
    p = sub.add_parser("al")
    p.add_argument("--draft", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--taps", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--tap-layers", required=True)
    p.add_argument("--variants", default="")
    p.add_argument("--max-drafts", type=int, default=0)
    p.add_argument("--json", default="")
    a = ap.parse_args()
    {"al": cmd_al, "parity": cmd_parity}[a.cmd](a)


if __name__ == "__main__":
    main()
