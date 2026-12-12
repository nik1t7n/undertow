#!/usr/bin/env python3
"""Pack any MLX-quantized Mixture-of-Experts checkpoint into a streaming .q4mob bundle (D32).

Works from the checkpoint's own structure, not from a model name:
  * tensor directory read from safetensors headers (no tensor is loaded twice, nothing is converted);
  * model prefix (`model` / `language_model.model`) found from the keys;
  * quantization (bits, group size) of every module read from its shapes and checked against config.json;
  * stacked experts (`*.mlp.switch_mlp.{gate,up,down}_proj`) interleaved per expert into 4 KB-aligned blobs, one
    MTLIO read per (layer, expert) miss; an MTP layer (`mtp.layers.0`) becomes expert layer slot `num_layers`;
  * embed_tokens row-interleaved (weight | scales | biases) so one token is one pread;
  * fused Gated-DeltaNet projections (Qwen3-Next `in_proj_qkvz` / `in_proj_ba`, grouped per key head) split into
    the engine's `in_proj_qkv` / `in_proj_z` / `in_proj_b` / `in_proj_a` by permuting whole rows. A quantized row
    carries its own scales and biases, so this is exact (bit for bit the same numbers);
  * hybrid layer pattern written as `layer_types` (from `full_attention_interval` when the config uses that);
  * `rms_one_plus` measured from the norm weights (MLX conversions bake the `1 + w` shift in);
  * the chat template rendered into pieces (chat_format.json) so the engine speaks the model's own format.

Output bundle: manifest.json, resident.bin, embed.bin, experts.bin, tokenizer files, chat_format.json.

Usage:
  python3 tools/pack_universal_moe.py /path/to/mlx-checkpoint /path/to/out.q4mob
"""
import argparse
import fcntl
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

ALIGN_RESIDENT = 64
ALIGN_EXPERT_FIELD = 64
ALIGN_EXPERT = 4096
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
QFIELDS = ("weight", "scales", "biases")
DTYPE_BYTES = {"U32": 4, "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "I32": 4, "U16": 2}
SKIP_PREFIXES = ("vision_tower", "visual", "audio_tower", "model.visual", "multi_modal_projector")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja",
                   "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tiktoken.model")

# Family traits that no config field states. The output gate of a Gated-DeltaNet layer: Qwen3-Next and Qwen3.5
# apply silu(z) inside their gated RMSNorm (Qwen3NextRMSNormGated); the engine's Qwen4 HC bundles use sigmoid(z).
GDN_GATE_ACT = {"qwen3_next": "silu", "qwen3_5": "silu", "qwen3_5_moe": "silu", "qwen3_5_text": "silu"}

F_NOCACHE = 48  # macOS fcntl: keep the source shards and the output out of the page cache


# ----------------------------------------------------------------------------------------------- safetensors

def load_index(model_dir: Path):
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        sys.exit(f"no *.safetensors in {model_dir}")
    index = {}
    for sf in files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            index[k] = {"file": sf, "offset": base + s, "nbytes": e - s, "dtype": v["dtype"], "shape": v["shape"]}
    return index


class Reader:
    def __init__(self):
        self.fds = {}

    def read(self, entry):
        p = entry["file"]
        fd = self.fds.get(p)
        if fd is None:
            fd = os.open(p, os.O_RDONLY)
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
            except OSError:
                pass
            self.fds[p] = fd
        data = os.pread(fd, entry["nbytes"], entry["offset"])
        if len(data) != entry["nbytes"]:
            raise RuntimeError(f"short read in {p}")
        return data


# ----------------------------------------------------------------------------------------------- quantization

def quant_of(index, cfg_q, module, prefix_aliases):
    """(bits, group_size) of a quantized module, derived from its shapes and checked against config.json."""
    w, sc = index[module + ".weight"], index[module + ".scales"]
    rows, packed = w["shape"][-2], w["shape"][-1]
    ngroups = sc["shape"][-1]
    gs = cfg_q.get("group_size", 64)
    bits_cfg = cfg_q.get("bits", 4)
    for alias in prefix_aliases:  # per-module overrides are keyed with or without the language_model prefix
        ov = cfg_q.get(alias(module))
        if isinstance(ov, dict):
            gs = ov.get("group_size", gs)
            bits_cfg = ov.get("bits", bits_cfg)
            break
    word_bits = DTYPE_BYTES[w["dtype"]] * 8
    bits = packed * word_bits // (ngroups * gs)
    if packed * word_bits != bits * ngroups * gs:
        raise RuntimeError(f"{module}: shape {w['shape']} / {sc['shape']} does not fit group size {gs}")
    if bits != bits_cfg:
        print(f"  note: {module} is {bits}-bit by shape, config says {bits_cfg}; using the shape", flush=True)
    return bits, gs


def is_quantized(index, name):
    return name.endswith(".weight") and (name[:-7] + ".scales") in index and (name[:-7] + ".biases") in index


# ----------------------------------------------------------------------------------------------- row permutations

def take_rows(raw: bytes, row_bytes: int, rows):
    return b"".join(raw[r * row_bytes:(r + 1) * row_bytes] for r in rows)


def split_fused_gdn(index, reader, tcfg, lin_prefix):
    """Qwen3-Next fused projections -> engine layout. Returns {name: (bytes, dtype, shape)}.

    in_proj_qkvz rows are grouped per key head g: [q_g (dk), k_g (dk), v_g (r*dv), z_g (r*dv)], r = nv / nk.
    in_proj_ba rows per key head g: [b_g (r), a_g (r)]. The reference splits the output vector the same way and
    concatenates q, k, v of all groups for the conv; v / z head index is g * r + j."""
    nk, nv = tcfg["linear_num_key_heads"], tcfg["linear_num_value_heads"]
    dk, dv = tcfg["linear_key_head_dim"], tcfg["linear_value_head_dim"]
    r = nv // nk
    grp = 2 * dk + 2 * r * dv
    q_rows = [g * grp + i for g in range(nk) for i in range(dk)]
    k_rows = [g * grp + dk + i for g in range(nk) for i in range(dk)]
    v_rows = [g * grp + 2 * dk + i for g in range(nk) for i in range(r * dv)]
    z_rows = [g * grp + 2 * dk + r * dv + i for g in range(nk) for i in range(r * dv)]
    b_rows = [g * 2 * r + i for g in range(nk) for i in range(r)]
    a_rows = [g * 2 * r + r + i for g in range(nk) for i in range(r)]
    out = {}
    for src, parts in (("in_proj_qkvz", (("in_proj_qkv", q_rows + k_rows + v_rows), ("in_proj_z", z_rows))),
                       ("in_proj_ba", (("in_proj_b", b_rows), ("in_proj_a", a_rows)))):
        for field in QFIELDS:
            e = index[f"{lin_prefix}.{src}.{field}"]
            raw = reader.read(e)
            nrows = e["shape"][0]
            if nrows != (nk * grp if src == "in_proj_qkvz" else 2 * nv):
                raise RuntimeError(f"{lin_prefix}.{src}: {nrows} rows does not match the GDN dims in config")
            rb = len(raw) // nrows
            for dst, rows in parts:
                out[f"{lin_prefix}.{dst}.{field}"] = (take_rows(raw, rb, rows), e["dtype"], [len(rows)] + e["shape"][1:])
    return out


# ----------------------------------------------------------------------------------------------- chat template

def chat_format(model_dir: Path, tok_cfg: dict):
    src = None
    if (model_dir / "chat_template.jinja").exists():
        src = (model_dir / "chat_template.jinja").read_text()
    elif isinstance(tok_cfg.get("chat_template"), str):
        src = tok_cfg["chat_template"]
    if src is None:
        return None, "no chat template in the checkpoint"
    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        return None, "jinja2 not installed (run the packer from a Python that has it to carry the chat template)"

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(src)
    special = {k: (v if isinstance(v, str) else (v or {}).get("content", "")) for k, v in tok_cfg.items()
               if k in ("bos_token", "eos_token", "pad_token", "unk_token")}

    def render(msgs, gen=True, **kw):
        return tmpl.render(messages=msgs, add_generation_prompt=gen, tools=None, **special, **kw)

    U, U2, A, SYS = "\x01USER1\x01", "\x01USER2\x01", "\x01ASSISTANT\x01", "\x01SYSTEM\x01"
    r1 = render([{"role": "user", "content": U}])
    r3 = render([{"role": "user", "content": U}, {"role": "assistant", "content": A}, {"role": "user", "content": U2}])
    r2 = render([{"role": "system", "content": SYS}, {"role": "user", "content": U}])
    first_prefix, gen_suffix = r1.split(U)
    i_a, i_u2 = r3.index(A), r3.index(U2)
    followup = r3[i_a + len(A):i_u2]
    gen_in_r3 = r3[r3.index(U) + len(U):i_a]
    if gen_in_r3 != gen_suffix or not r3.endswith(gen_suffix):
        return None, "template is not a plain user/assistant alternation; kept the engine default"
    sys_prefix, rest = r2.split(SYS)
    sys_to_user = rest.split(U)[0]
    return {
        "first_user_prefix": first_prefix,
        "gen_suffix": gen_suffix,
        "followup_prefix": followup,
        "system_prefix": sys_prefix,
        "system_to_user": sys_to_user,
        "rendered_example": render([{"role": "user", "content": "Hello"}]),
    }, "rendered from the checkpoint's chat template"


# ----------------------------------------------------------------------------------------------- packing

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    t_all = time.time()
    md, od = args.model_dir, args.out_dir
    od.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((md / "config.json").read_text())
    tcfg = dict(cfg.get("text_config") or cfg)
    for k in ("quantization", "quantization_config"):
        tcfg.pop(k, None)
    cfg_q = cfg.get("quantization") or cfg.get("quantization_config") or tcfg.get("quantization") or {}
    model_type = tcfg.get("model_type", cfg.get("model_type", ""))
    index = load_index(md)
    reader = Reader()

    # Model prefix from the keys: whatever precedes ".layers.0."
    l0 = next((k for k in index if ".layers.0." in k and not k.startswith("mtp.")), None)
    if l0 is None:
        sys.exit("cannot find decoder layer 0 in the checkpoint")
    prefix = l0.split(".layers.0.")[0]
    L = tcfg["num_hidden_layers"]
    lm_prefix = prefix.rsplit(".model", 1)[0] if prefix.endswith(".model") else ""
    aliases = [lambda m: m, lambda m: m.replace("language_model.", "", 1), lambda m: "language_model." + m]

    def keep(k):
        return not k.startswith(SKIP_PREFIXES) and not (lm_prefix and k.startswith(lm_prefix + ".vision"))

    expert_layers = [f"{prefix}.layers.{l}.mlp.switch_mlp" for l in range(L)]
    missing = [p for p in expert_layers if f"{p}.gate_proj.weight" not in index]
    if missing:
        sys.exit(f"no stacked experts at {missing[0]} (expected *.mlp.switch_mlp.{{gate,up,down}}_proj)")
    has_mtp = "mtp.layers.0.mlp.switch_mlp.gate_proj.weight" in index
    if has_mtp:
        expert_layers.append("mtp.layers.0.mlp.switch_mlp")
    embed_key = f"{prefix}.embed_tokens"

    # Hybrid pattern
    layer_types = tcfg.get("layer_types")
    if not layer_types and tcfg.get("full_attention_interval", 0) > 1:
        fai = tcfg["full_attention_interval"]
        layer_types = ["full_attention" if (l + 1) % fai == 0 else "linear_attention" for l in range(L)]
    if layer_types:
        tcfg["layer_types"] = layer_types
    has_gdn = any(t == "linear_attention" for t in (layer_types or []))
    if has_gdn:
        act = GDN_GATE_ACT.get(model_type)
        if act is None:
            sys.exit(f"model_type {model_type!r} has Gated-DeltaNet layers; add its output-gate activation to GDN_GATE_ACT")
        tcfg["gdn_norm_gate_act"] = act

    # ------------------------------------------------------------------ resident.bin
    t0 = time.time()
    fused = {}
    for l in range(L):
        lp = f"{prefix}.layers.{l}.linear_attn"
        if f"{lp}.in_proj_qkvz.weight" in index:
            fused.update(split_fused_gdn(index, reader, tcfg, lp))
    skip = set()
    for l in range(L):
        lp = f"{prefix}.layers.{l}.linear_attn"
        for src in ("in_proj_qkvz", "in_proj_ba"):
            for f in QFIELDS:
                skip.add(f"{lp}.{src}.{f}")
    names = sorted(k for k in index if keep(k) and ".switch_mlp." not in k and not k.startswith(embed_key + ".")
                   and k not in skip)
    names = sorted(names + list(fused))
    entries, pos = {}, 0
    all_keys = set(index) | set(fused)
    with (od / "resident.bin").open("wb") as out:
        for k in names:
            pad = (-pos) % ALIGN_RESIDENT
            if pad:
                out.write(b"\x00" * pad)
                pos += pad
            if k in fused:
                raw, dtype, shape = fused[k]
            else:
                e = index[k]
                raw, dtype, shape = reader.read(e), e["dtype"], e["shape"]
            out.write(raw)
            rec = {"offset": pos, "nbytes": len(raw), "dtype": dtype, "shape": shape}
            if k.endswith(".weight") and (k[:-7] + ".scales") in all_keys:
                m = k[:-7]
                if k in fused:
                    src = m.rsplit(".", 1)[0] + (".in_proj_qkvz" if m.endswith(("in_proj_qkv", "in_proj_z")) else ".in_proj_ba")
                    rec["bits"], rec["group_size"] = quant_of(index, cfg_q, src, aliases)
                else:
                    rec["bits"], rec["group_size"] = quant_of(index, cfg_q, m, aliases)
                rec["mode"] = cfg_q.get("mode", "affine")
            entries[k] = rec
            pos += len(raw)
    fused.clear()
    resident_bytes = pos
    print(f"resident.bin: {len(entries)} tensors, {pos / 2**30:.3f} GiB in {time.time() - t0:.1f} s", flush=True)

    # rms_one_plus from the data: zero-centred norm weights (mean near 0) need 1 + w, baked ones sit near 1.
    fn = index.get(f"{prefix}.norm.weight")
    norm_mean = None
    if fn and fn["dtype"] == "BF16":
        raw = reader.read(fn)
        vals = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in struct.unpack(f"<{len(raw) // 2}H", raw)]
        norm_mean = sum(vals) / len(vals)
        tcfg["rms_one_plus"] = norm_mean < 0.5
    print(f"final norm mean {norm_mean}: rms_one_plus={tcfg.get('rms_one_plus')}", flush=True)

    # ------------------------------------------------------------------ embed.bin
    t0 = time.time()
    if is_quantized(index, embed_key + ".weight"):
        we, se, be = (index[f"{embed_key}.{f}"] for f in QFIELDS)
        vocab = we["shape"][0]
        bits, gs = quant_of(index, cfg_q, embed_key, aliases)
        wr, sr, br = (e["nbytes"] // vocab for e in (we, se, be))
        row_bytes = wr + sr + br
        CH = 8192
        with (od / "embed.bin").open("wb") as out:
            for r0 in range(0, vocab, CH):
                n = min(CH, vocab - r0)
                parts = []
                for e, rb in ((we, wr), (se, sr), (be, br)):
                    parts.append(reader.read({**e, "offset": e["offset"] + r0 * rb, "nbytes": n * rb}))
                buf = bytearray(n * row_bytes)
                for i in range(n):
                    o = i * row_bytes
                    buf[o:o + wr] = parts[0][i * wr:(i + 1) * wr]
                    buf[o + wr:o + wr + sr] = parts[1][i * sr:(i + 1) * sr]
                    buf[o + wr + sr:o + row_bytes] = parts[2][i * br:(i + 1) * br]
                out.write(buf)
        embed_meta = {"rows": vocab, "row_bytes": row_bytes, "weight_bytes": wr, "scales_bytes": sr,
                      "biases_bytes": br, "bits": bits, "group_size": gs, "mode": cfg_q.get("mode", "affine"),
                      "total_bytes": vocab * row_bytes}
    else:
        we = index[embed_key + ".weight"]
        vocab = we["shape"][0]
        with (od / "embed.bin").open("wb") as out:
            out.write(reader.read(we))
        rb = we["nbytes"] // vocab
        embed_meta = {"rows": vocab, "row_bytes": rb, "weight_bytes": rb, "scales_bytes": 0, "biases_bytes": 0,
                      "bits": 16, "group_size": 0, "total_bytes": we["nbytes"]}
    print(f"embed.bin: {vocab} rows x {embed_meta['row_bytes']} B ({embed_meta['bits']}-bit) in {time.time() - t0:.1f} s", flush=True)

    # ------------------------------------------------------------------ experts.bin
    t0 = time.time()
    E = index[f"{expert_layers[0]}.gate_proj.weight"]["shape"][0]
    fields, cur = [], 0
    for proj in EXPERT_PROJS:
        for f in QFIELDS:
            e = index[f"{expert_layers[0]}.{proj}.{f}"]
            cur += (-cur) % ALIGN_EXPERT_FIELD
            fields.append({"name": f"{proj}.{f}", "offset": cur, "nbytes": e["nbytes"] // E, "dtype": e["dtype"],
                           "shape": e["shape"][1:]})
            cur += e["nbytes"] // E
    expert_bytes = cur + (-cur) % ALIGN_EXPERT
    ebits, egs = quant_of(index, cfg_q, f"{expert_layers[0]}.gate_proj", aliases)
    out_fd = os.open(od / "experts.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        fcntl.fcntl(out_fd, F_NOCACHE, 1)
    except OSError:
        pass
    for li, pref in enumerate(expert_layers):
        raws = []
        for proj in EXPERT_PROJS:
            for f in QFIELDS:
                e = index[f"{pref}.{proj}.{f}"]
                if e["shape"][0] != E or e["nbytes"] // E != fields[len(raws)]["nbytes"]:
                    raise RuntimeError(f"{pref}.{proj}.{f}: expert tensor shape differs from layer 0")
                raws.append(reader.read(e))
        layer = bytearray(E * expert_bytes)
        for x in range(E):
            base = x * expert_bytes
            for fi, fd in enumerate(fields):
                nb = fd["nbytes"]
                layer[base + fd["offset"]:base + fd["offset"] + nb] = raws[fi][x * nb:(x + 1) * nb]
        os.write(out_fd, layer)
        del raws, layer
        if (li + 1) % 8 == 0 or li == len(expert_layers) - 1:
            el = time.time() - t0
            print(f"  experts.bin layer {li + 1}/{len(expert_layers)} ({(li + 1) * E * expert_bytes / 2**30 / el:.2f} GiB/s)", flush=True)
    os.close(out_fd)
    experts_meta = {"num_layers": L, "has_mtp": has_mtp, "mtp_layer_index": L if has_mtp else None,
                    "total_layer_slots": len(expert_layers), "num_experts": E, "top_k": tcfg.get("num_experts_per_tok"),
                    "expert_bytes": expert_bytes, "aligned_4kb": True, "bits": ebits, "group_size": egs,
                    "mode": cfg_q.get("mode", "affine"), "fields": fields,
                    "total_bytes": len(expert_layers) * E * expert_bytes}
    print(f"experts.bin: {len(expert_layers)} x {E} x {expert_bytes:,} B = {experts_meta['total_bytes'] / 2**30:.3f} GiB "
          f"in {time.time() - t0:.1f} s", flush=True)

    # ------------------------------------------------------------------ tokenizer, chat template, manifest
    for fname in TOKENIZER_FILES:
        if (md / fname).exists():
            shutil.copy2(md / fname, od / fname)
    tok_cfg = json.loads((md / "tokenizer_config.json").read_text()) if (md / "tokenizer_config.json").exists() else {}
    if (md / "tokenizer.json").exists():
        tj = json.loads((md / "tokenizer.json").read_text())
        added = {t["content"]: t["id"] for t in tj.get("added_tokens", [])}
        if "<|im_end|>" in added and "im_end_token_id" not in tcfg:
            tcfg["im_end_token_id"] = added["<|im_end|>"]
    gen_cfg = json.loads((md / "generation_config.json").read_text()) if (md / "generation_config.json").exists() else {}
    if "eos_token_id" not in tcfg and "eos_token_id" in gen_cfg:
        tcfg["eos_token_id"] = gen_cfg["eos_token_id"]
    cf, why = chat_format(md, tok_cfg)
    if cf:
        (od / "chat_format.json").write_text(json.dumps(cf, indent=2, ensure_ascii=False))
    print(f"chat_format.json: {why}", flush=True)

    manifest = {
        "format": "q4mob-v1",
        "packer": "pack_universal_moe",
        "source_model": md.name,
        "model_type": model_type,
        "text_config": tcfg,
        "default_quant": {"bits": cfg_q.get("bits", 4), "group_size": cfg_q.get("group_size", 64),
                          "mode": cfg_q.get("mode", "affine")},
        "resident": {"file": "resident.bin", "total_bytes": resident_bytes, "align": ALIGN_RESIDENT, "tensors": entries},
        "embed": {"file": "embed.bin", **embed_meta},
        "experts": {"file": "experts.bin", **experts_meta},
    }
    (od / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = resident_bytes + embed_meta["total_bytes"] + experts_meta["total_bytes"]
    print(f"\nDONE in {time.time() - t_all:.1f} s | bundle {total / 2**30:.3f} GiB | resident {resident_bytes / 2**30:.3f} GiB",
          flush=True)


if __name__ == "__main__":
    main()
