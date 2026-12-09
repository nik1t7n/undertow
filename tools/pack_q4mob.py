#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B-oQ4e-mtp safetensors into mobile streaming .q4mob format (100% bit-exact).

Outputs in OUT_DIR:
  manifest.json   full model config, quant params, tensor directory for resident.bin, layouts for embed/ple/experts
  resident.bin    64B-aligned dense layers + lm_head + mtp_dense + ple metadata (~2.24 GiB, fits in 2.75 GiB RAM)
  embed.bin       row-interleaved embed_tokens (248,320 x 2,176 B = 515.3 MiB, 1 pread/token on NVMe)
  ple.bin         row-interleaved 128 PLE shards (160,003,584 x 80 B = 12.21 GiB, 1 pread/row on NVMe)
  experts.bin     4KB-aligned contiguous (layer, expert) DMA blobs (41 x 256 x 1,769,472 B = 17.30 GiB, 1 MTLIO/expert)
  tokenizer files copied verbatim (tiktoken.model, tokenizer_config.json, generation_config.json)

Pure streaming I/O (low RAM, zero GPU use, safe to run alongside production oMLX).
"""
import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

ALIGN_RESIDENT = 64
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
EXPERT_FIELDS = ("weight", "scales", "biases")


def load_index(model_dir: Path):
    """Read only JSON headers of all model-*.safetensors files."""
    files = sorted(model_dir.glob("model-*.safetensors"))
    if not files:
        sys.exit(f"No model-*.safetensors found in {model_dir}")
    index = {}
    for sf in files:
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            index[k] = {
                "file": sf,
                "offset": data_base + s,
                "nbytes": e - s,
                "dtype": v["dtype"],
                "shape": v["shape"],
            }
    return index


def read_raw(entry: dict) -> bytes:
    with entry["file"].open("rb") as f:
        f.seek(entry["offset"])
        data = f.read(entry["nbytes"])
    if len(data) != entry["nbytes"]:
        raise RuntimeError(f"Short read on {entry['file']}")
    return data


def quant_for(cfg_quant: dict, tensor_name: str):
    """Resolve (bits, group_size, mode) for a quantized module prefix (stripping .weight/.scales/.biases)."""
    default_bits = cfg_quant.get("bits", 4)
    default_gs = cfg_quant.get("group_size", 64)
    default_mode = cfg_quant.get("mode", "affine")
    for suffix in (".weight", ".scales", ".biases"):
        if tensor_name.endswith(suffix):
            prefix = tensor_name[: -len(suffix)]
            if prefix in cfg_quant and isinstance(cfg_quant[prefix], dict):
                q = cfg_quant[prefix]
                return q.get("bits", default_bits), q.get("group_size", default_gs), q.get("mode", default_mode)
            return default_bits, default_gs, default_mode
    return None


def classify(name: str) -> str:
    if name.startswith("vision_tower"):
        return "vision"
    if "ngram_embedding.shards." in name:
        return "ple_table"
    if "switch_mlp" in name:
        return "experts"
    if name.startswith("language_model.model.embed_tokens."):
        return "embed_tokens"
    return "resident"


def pack_resident(index: dict, cfg_quant: dict, out_path: Path):
    names = sorted(k for k in index if classify(k) == "resident")
    entries = {}
    pos = 0
    t0 = time.time()
    with out_path.open("wb") as out:
        for k in names:
            pad = (-pos) % ALIGN_RESIDENT
            if pad:
                out.write(b"\x00" * pad)
                pos += pad
            raw = read_raw(index[k])
            out.write(raw)
            rec = {
                "offset": pos,
                "nbytes": len(raw),
                "dtype": index[k]["dtype"],
                "shape": index[k]["shape"],
            }
            if k.endswith(".weight") and (k[:-7] + ".scales") in index:
                q = quant_for(cfg_quant, k)
                if q:
                    rec["bits"], rec["group_size"], rec["mode"] = q
            entries[k] = rec
            pos += len(raw)
    print(f"resident.bin: {len(entries)} tensors, {pos / (1024**3):.3f} GiB in {time.time() - t0:.1f} s", flush=True)
    return entries, pos


def pack_embed(index: dict, cfg_quant: dict, out_path: Path):
    t0 = time.time()
    w = np.frombuffer(read_raw(index["language_model.model.embed_tokens.weight"]), dtype=np.uint8)
    s = np.frombuffer(read_raw(index["language_model.model.embed_tokens.scales"]), dtype=np.uint8)
    b = np.frombuffer(read_raw(index["language_model.model.embed_tokens.biases"]), dtype=np.uint8)
    vocab = index["language_model.model.embed_tokens.weight"]["shape"][0]
    w = w.reshape(vocab, -1)
    s = s.reshape(vocab, -1)
    b = b.reshape(vocab, -1)
    interleaved = np.concatenate([w, s, b], axis=1)
    interleaved.tofile(out_path)
    q = quant_for(cfg_quant, "language_model.model.embed_tokens.weight")
    meta = {
        "rows": vocab,
        "row_bytes": int(interleaved.shape[1]),
        "weight_bytes": int(w.shape[1]),
        "scales_bytes": int(s.shape[1]),
        "biases_bytes": int(b.shape[1]),
        "bits": q[0],
        "group_size": q[1],
        "mode": q[2],
        "total_bytes": int(interleaved.nbytes),
    }
    print(f"embed.bin: {vocab} rows x {meta['row_bytes']} B = {meta['total_bytes'] / (1024**2):.1f} MiB in {time.time() - t0:.1f} s", flush=True)
    return meta


def pack_ple(index: dict, cfg_quant: dict, out_path: Path):
    t0 = time.time()
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    shard_ids = sorted({int(k[len(prefix):].split(".")[0]) for k in index if k.startswith(prefix)})
    total_rows = 0
    row_bytes = w_b = s_b = b_b = 0
    with out_path.open("wb") as out:
        for sid in shard_ids:
            wk = f"{prefix}{sid}.weight"
            sk = f"{prefix}{sid}.scales"
            bk = f"{prefix}{sid}.biases"
            rows = index[wk]["shape"][0]
            w = np.frombuffer(read_raw(index[wk]), dtype=np.uint8).reshape(rows, -1)
            s = np.frombuffer(read_raw(index[sk]), dtype=np.uint8).reshape(rows, -1)
            b = np.frombuffer(read_raw(index[bk]), dtype=np.uint8).reshape(rows, -1)
            merged = np.ascontiguousarray(np.concatenate([w, s, b], axis=1))
            out.write(merged.tobytes())
            total_rows += rows
            row_bytes, w_b, s_b, b_b = int(merged.shape[1]), int(w.shape[1]), int(s.shape[1]), int(b.shape[1])
            if (sid + 1) % 32 == 0 or sid == shard_ids[-1]:
                print(f"  ple.bin shard {sid + 1}/{len(shard_ids)} ({total_rows:,} rows)", flush=True)
    q = quant_for(cfg_quant, f"{prefix}0.weight")
    meta = {
        "rows": total_rows,
        "shards": len(shard_ids),
        "row_bytes": row_bytes,
        "weight_bytes": w_b,
        "scales_bytes": s_b,
        "biases_bytes": b_b,
        "bits": q[0],
        "group_size": q[1],
        "mode": q[2],
        "total_bytes": total_rows * row_bytes,
    }
    print(f"ple.bin: {total_rows:,} rows x {row_bytes} B = {meta['total_bytes'] / (1024**3):.3f} GiB in {time.time() - t0:.1f} s", flush=True)
    return meta


def pack_experts(index: dict, cfg_quant: dict, num_layers: int, num_experts: int, out_path: Path):
    """Pack layers 0..num_layers-1 plus mtp.layers.0 (as layer index num_layers) into contiguous 4KB-aligned expert blobs."""
    t0 = time.time()
    layer_prefixes = [f"language_model.model.layers.{l}.mlp.switch_mlp" for l in range(num_layers)]
    has_mtp = "mtp.layers.0.mlp.switch_mlp.gate_proj.weight" in index
    if has_mtp:
        layer_prefixes.append("mtp.layers.0.mlp.switch_mlp")

    sub_layout = []
    expert_bytes = 0
    with out_path.open("wb") as out:
        for li, pref in enumerate(layer_prefixes):
            # Read all 9 tensors of this single layer (~432 MiB total), interleave per expert
            parts = []
            offsets = []
            cur = 0
            for proj in EXPERT_PROJS:
                for field in EXPERT_FIELDS:
                    k = f"{pref}.{proj}.{field}"
                    arr = np.frombuffer(read_raw(index[k]), dtype=np.uint8).reshape(num_experts, -1)
                    nb = int(arr.shape[1])
                    parts.append(arr)
                    if li == 0:
                        offsets.append({
                            "name": f"{proj}.{field}",
                            "offset": cur,
                            "nbytes": nb,
                            "dtype": index[k]["dtype"],
                            "shape": index[k]["shape"][1:],
                        })
                    cur += nb
            if li == 0:
                sub_layout = offsets
                expert_bytes = cur
                if expert_bytes % 4096 != 0:
                    raise RuntimeError(f"Expert blob size {expert_bytes} is not 4096-aligned!")
            # Concatenate along axis=1 -> shape [256, 1_769_472], contiguous per expert!
            layer_blob = np.ascontiguousarray(np.concatenate(parts, axis=1))
            out.write(layer_blob.tobytes())
            if (li + 1) % 8 == 0 or li == len(layer_prefixes) - 1:
                print(f"  experts.bin layer {li + 1}/{len(layer_prefixes)}", flush=True)

    q = quant_for(cfg_quant, f"{layer_prefixes[0]}.gate_proj.weight")
    total_layers = len(layer_prefixes)
    meta = {
        "num_layers": num_layers,
        "has_mtp": has_mtp,
        "mtp_layer_index": num_layers if has_mtp else None,
        "total_layer_slots": total_layers,
        "num_experts": num_experts,
        "expert_bytes": expert_bytes,
        "aligned_4kb": expert_bytes % 4096 == 0,
        "bits": q[0],
        "group_size": q[1],
        "mode": q[2],
        "fields": sub_layout,
        "total_bytes": total_layers * num_experts * expert_bytes,
    }
    print(f"experts.bin: {total_layers} x {num_experts} x {expert_bytes:,} B = {meta['total_bytes'] / (1024**3):.3f} GiB in {time.time() - t0:.1f} s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.model_dir / "config.json").read_text())
    tcfg = cfg["text_config"]
    qcfg = cfg.get("quantization", {})
    index = load_index(args.model_dir)

    t_all = time.time()
    resident_entries, resident_bytes = pack_resident(index, qcfg, args.out_dir / "resident.bin")
    embed_meta = pack_embed(index, qcfg, args.out_dir / "embed.bin")
    ple_meta = pack_ple(index, qcfg, args.out_dir / "ple.bin")
    experts_meta = pack_experts(index, qcfg, tcfg["num_hidden_layers"], tcfg["num_experts"], args.out_dir / "experts.bin")

    for fname in ("tiktoken.model", "tokenizer_config.json", "generation_config.json"):
        src = args.model_dir / fname
        if src.exists():
            shutil.copy2(src, args.out_dir / fname)

    manifest = {
        "format": "q4mob-v1",
        "source_model": args.model_dir.name,
        "text_config": tcfg,
        "default_quant": {
            "bits": qcfg.get("bits", 4),
            "group_size": qcfg.get("group_size", 64),
            "mode": qcfg.get("mode", "affine"),
        },
        "resident": {
            "file": "resident.bin",
            "total_bytes": resident_bytes,
            "align": ALIGN_RESIDENT,
            "tensors": resident_entries,
        },
        "embed": {"file": "embed.bin", **embed_meta},
        "ple": {"file": "ple.bin", **ple_meta},
        "experts": {"file": "experts.bin", **experts_meta},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total_gb = (resident_bytes + embed_meta["total_bytes"] + ple_meta["total_bytes"] + experts_meta["total_bytes"]) / (1024**3)
    print(f"\nDONE in {time.time() - t_all:.1f} s | total bundle: {total_gb:.3f} GiB | resident RAM: {resident_bytes / (1024**3):.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
