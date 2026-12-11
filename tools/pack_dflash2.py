#!/usr/bin/env python3
"""Pack any HuggingFace DFlash2 draft (SGLang `DFlash2DraftModel` and aliases) into an Undertow sidecar.

Output: OUT/dflash2.bin + OUT/dflash2_manifest.json (format `dflash2-v1`).

Every shape and hyperparameter comes from the draft's config.json, nothing is model-specific. Quantization is
chosen by tensor role, the same rule for any checkpoint:
  * main linears (attention q/o, MLP gate/up/down)            -> `--bits-main` (default 4, MLX affine, gs 64)
  * auxiliary linears (k/v, context fc, conv kernel projections,
    selector hidden projection)                               -> `--bits-aux`  (default 8)
  * norms and conv base kernels                               -> float32
  * selector codebooks [vocab, rank]                          -> bf16, in a page-aligned tail region that the
                                                                 engine memory-maps (only the rows a step reads
                                                                 become resident)
`--bits-main 16 --bits-aux 16` keeps every linear in BF16 (parity mode).

The layout of quantized tensors (U32 packed weight, BF16 scales and biases per group) is the one the engine's
q4mob kernels already read. The engine decides how target features are collected (`tap_mode`); `auto` means
"the pre-attention input of layer L+1" (the HC-mixed vector on hyper-connection targets, the normed residual
otherwise), which was measured as the right tap on Qwen4 (D29).

Usage: python tools/pack_dflash2.py HF_DIR OUT_DIR [--bits-main 4] [--bits-aux 8] [--group-size 64]
"""

import argparse
import json
import os
import struct

import numpy as np

ALIGN = 64
PAGE = 16384


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for k, v in hdr.items():
        a, b = v["data_offsets"]
        raw = np.asarray(mm[a:b])
        if v["dtype"] == "BF16":
            out[k] = ("bf16", raw.view(np.uint16).reshape(v["shape"]))
        elif v["dtype"] == "F32":
            out[k] = ("f32", raw.view(np.float32).reshape(v["shape"]))
        elif v["dtype"] == "F16":
            out[k] = ("f32", raw.view(np.float16).astype(np.float32).reshape(v["shape"]))
        else:
            raise ValueError(f"{k}: unsupported dtype {v['dtype']}")
    return out


def to_f32(t):
    kind, a = t
    return (a.astype(np.uint32) << 16).view(np.float32) if kind == "bf16" else a.astype(np.float32)


def f32_to_bf16(x):
    x = np.ascontiguousarray(x, np.float32)
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def quantize(w, bits, gs):
    """MLX-style affine: w ~ q * scale + bias per group of `gs` along the input dim."""
    rows, cols = w.shape
    assert cols % gs == 0 and 32 % bits == 0
    g = w.reshape(rows, cols // gs, gs)
    lo, hi = g.min(-1), g.max(-1)
    levels = (1 << bits) - 1
    scale = np.maximum((hi - lo) / levels, 1e-8)
    s_b, b_b = f32_to_bf16(scale), f32_to_bf16(lo)
    s, b = bf16_to_f32(s_b), bf16_to_f32(b_b)
    q = np.clip(np.rint((g - b[..., None]) / s[..., None]), 0, levels).astype(np.uint32).reshape(rows, cols)
    per = 32 // bits
    q = q.reshape(rows, cols // per, per)
    words = np.zeros((rows, cols // per), np.uint32)
    for j in range(per):
        words |= q[:, :, j] << np.uint32(bits * j)
    return words, s_b.reshape(rows, -1), b_b.reshape(rows, -1)


def hf_conf(cfg, W=None):
    """Normalized draft config (the manifest `config` block) from an HF DFlash2 config.json."""
    dc = cfg.get("dflash_config") or {}
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    nh = int(cfg["num_attention_heads"])
    lt = cfg.get("layer_types") or ["full_attention"] * L
    sw = int(cfg.get("sliding_window") or 0)
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    vocab_rows = W["candidate_selector.predecessor_codebook"][1].shape[0] if W and "candidate_selector.predecessor_codebook" in W else 0
    conf = {
        "num_hidden_layers": L,
        "hidden_size": H,
        "intermediate_size": int(cfg["intermediate_size"]),
        "num_attention_heads": nh,
        "num_key_value_heads": int(cfg.get("num_key_value_heads", nh)),
        "head_dim": int(cfg.get("head_dim", H // nh)),
        "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(cfg.get("rope_theta", rope.get("rope_theta", 10000.0))),
        "rope_neox": bool(cfg.get("rope_is_neox_style", cfg.get("is_neox_style", True))),
        "partial_rotary_factor": float(cfg.get("partial_rotary_factor", rope.get("partial_rotary_factor", 1.0))),
        "layer_windows": [sw if t == "sliding_attention" else 0 for t in lt],
        "is_causal": bool(cfg.get("is_causal", any(t == "sliding_attention" for t in lt))),
        "use_gemma_norm": bool(cfg.get("use_gemma_norm", False)),
        "hidden_act": cfg.get("hidden_act", "silu"),
        "block_size": int(dc.get("block_size", cfg.get("block_size", 16))),
        "target_layer_ids": list(dc["target_layer_ids"]),
        "mask_token_id": int(dc["mask_token_id"]),
        "conv_kernel_size": int(dc.get("conv_kernel_size") or 0),
        "conv_group_size": int(dc.get("conv_group_size") or 1),
        "selector_rank": int(dc.get("selector_rank") or 0),
        "selector_top_k": int(dc.get("selector_top_k") or 0),
        "output_multiplier": float(dc.get("output_multiplier") or 1.0),
        "final_logit_softcapping": dc.get("final_logit_softcapping"),
        "attention_value_scale": dc.get("attention_value_scale"),
        "vocab_size": int(cfg.get("vocab_size", vocab_rows)),
    }
    return conf


def role(name, shape):
    if name.endswith("_codebook"):
        return "codebook"
    if len(shape) != 2 or name.endswith("base_kernel"):
        return "f32"
    if any(name.endswith(s) for s in ("self_attn.q_proj.weight", "self_attn.o_proj.weight",
                                      "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")):
        return "main"
    return "aux"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--bits-main", type=int, default=4)
    ap.add_argument("--bits-aux", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--tap-mode", default="auto")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.hf_dir, "config.json")))
    arch = (cfg.get("architectures") or [""])[0]
    if "DFlash" not in arch:
        raise SystemExit(f"not a DFlash draft: architectures={cfg.get('architectures')}")
    dc = cfg.get("dflash_config") or {}
    W = load_safetensors(os.path.join(a.hf_dir, "model.safetensors"))
    W = {k.removeprefix("model."): v for k, v in W.items()}

    conf = hf_conf(cfg, W)
    for k, bad in (("hidden_act", conf["hidden_act"] != "silu"), ("use_gemma_norm", conf["use_gemma_norm"]),
                   ("partial_rotary_factor", conf["partial_rotary_factor"] != 1.0), ("rope_neox", not conf["rope_neox"]),
                   ("projector_type", bool(dc.get("projector_type"))), ("attention_sink_bias", bool(dc.get("attention_sink_bias")))):
        if bad:
            raise SystemExit(f"unsupported DFlash2 option: {k}")
    if dc.get("attention_mode", "gqa") != "gqa":
        raise SystemExit("only GQA DFlash2 drafts are supported")

    os.makedirs(a.out_dir, exist_ok=True)
    tensors, chunks, off = {}, [], 0
    cb_names = []

    def put(name, arr, meta):
        nonlocal off
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        b = np.ascontiguousarray(arr).tobytes()
        meta.update({"offset": off, "nbytes": len(b)})
        tensors[name] = meta
        chunks.append((off, b))
        off += len(b)

    for name in sorted(W):
        t = W[name]
        shape = list(t[1].shape)
        r = role(name, shape)
        if r == "codebook":
            cb_names.append(name)
            continue
        if r == "f32":
            put(name, to_f32(t), {"dtype": "F32", "shape": shape})
            continue
        bits = a.bits_main if r == "main" else a.bits_aux
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        if bits == 16 or shape[1] % a.group_size:
            put(base + ".weight", t[1] if t[0] == "bf16" else f32_to_bf16(to_f32(t)), {"dtype": "BF16", "shape": shape})
            continue
        words, s, b = quantize(to_f32(t), bits, a.group_size)
        put(base + ".weight", words, {"dtype": "U32", "shape": list(words.shape), "bits": bits, "group_size": a.group_size,
                                      "logical_shape": shape})
        put(base + ".scales", s, {"dtype": "BF16", "shape": list(s.shape)})
        put(base + ".biases", b, {"dtype": "BF16", "shape": list(b.shape)})
    dense_bytes = off
    off = (off + PAGE - 1) // PAGE * PAGE
    cb_start = off
    for name in cb_names:
        t = W[name]
        off = (off + PAGE - 1) // PAGE * PAGE
        arr = t[1] if t[0] == "bf16" else f32_to_bf16(to_f32(t))
        b = np.ascontiguousarray(arr).tobytes()
        tensors[name] = {"dtype": "BF16", "shape": list(arr.shape), "offset": off, "nbytes": len(b)}
        chunks.append((off, b))
        off += len(b)

    with open(os.path.join(a.out_dir, "dflash2.bin"), "wb") as f:
        for o, b in chunks:
            f.seek(o)
            f.write(b)
        f.truncate(off)
    man = {
        "format": "dflash2-v1",
        "architecture": arch,
        "source": os.path.basename(os.path.normpath(a.hf_dir)),
        "file": "dflash2.bin",
        "dense_bytes": dense_bytes,
        "mmap_offset": cb_start,
        "total_bytes": off,
        "tap_mode": a.tap_mode,
        "quant": {"bits_main": a.bits_main, "bits_aux": a.bits_aux, "group_size": a.group_size},
        "config": conf,
        "tensors": tensors,
    }
    json.dump(man, open(os.path.join(a.out_dir, "dflash2_manifest.json"), "w"), indent=1)
    print(f"packed {len(tensors)} tensors: dense {dense_bytes / 2**20:.1f} MiB, mmapped codebooks "
          f"{(off - cb_start) / 2**20:.1f} MiB -> {a.out_dir}")


if __name__ == "__main__":
    main()
