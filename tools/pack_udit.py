#!/usr/bin/env python3
"""Generalized streaming packer for Undertow-DiT (.udit) bundles.

Packs any single-stream Flow-Matching DiT + Text Encoder + VAE safetensors checkpoint
into 4KB-aligned per-layer binary streams optimized for MTLIOCommandQueue 2-layer
ping-pong DMA streaming (F_GLOBAL_NOCACHE, zero OS page-cache bloat).

Supports incremental component packing with --delete so a 16 GiB laptop with limited
free SSD space never holds source shards and packed files simultaneously.

Usage:
  pack_udit.py dit   SRC_DIR OUT_UDIT [--delete]
  pack_udit.py vae   SRC_DIR OUT_UDIT [--delete]
  pack_udit.py text  SRC_DIR OUT_UDIT [--delete]
  pack_udit.py all   SRC_DIR OUT_UDIT [--delete]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import sys
import ctypes
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None

_C_CONV = None


def _get_c_conv():
    global _C_CONV
    if _C_CONV is not None:
        return _C_CONV
    so_path = Path(tempfile.gettempdir()) / "udit_pack_conv.so"
    if not so_path.exists():
        c_src = r"""
#include <stdint.h>
#include <stddef.h>
void bf16_to_f32(const uint16_t* s, uint32_t* d, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = ((uint32_t)s[i]) << 16;
}
void bf16_to_f16(const uint16_t* s, _Float16* d, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        union { uint32_t u; float f; } v;
        v.u = ((uint32_t)s[i]) << 16;
        d[i] = (_Float16)v.f;
    }
}
void f16_to_f32(const _Float16* s, float* d, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = (float)s[i];
}
void f32_to_f16(const float* s, _Float16* d, size_t n) {
    for (size_t i = 0; i < n; ++i) d[i] = (_Float16)s[i];
}
"""
        c_path = Path(tempfile.gettempdir()) / "udit_pack_conv.c"
        c_path.write_text(c_src, encoding="utf-8")
        subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    for fn in ("bf16_to_f32", "bf16_to_f16", "f16_to_f32", "f32_to_f16"):
        getattr(lib, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    _C_CONV = lib
    return lib

ALIGN = 4096


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def read_st_header(path: Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def read_st_tensor_raw(path: Path, data_base: int, meta: dict[str, Any]) -> bytes:
    a, b = meta["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_base + a)
        return f.read(b - a)


def bf16_bytes_to_fp16_bytes(raw: bytes) -> bytes:
    if np is not None:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.astype(np.float16).tobytes()
    n = len(raw) // 2
    out = bytearray(n * 2)
    src = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
    dst = (ctypes.c_char * len(out)).from_buffer(out)
    _get_c_conv().bf16_to_f16(src, dst, n)
    return bytes(out)


def bf16_bytes_to_fp32_bytes(raw: bytes) -> bytes:
    if np is not None:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).tobytes()
    n = len(raw) // 2
    out = bytearray(n * 4)
    src = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
    dst = (ctypes.c_char * len(out)).from_buffer(out)
    _get_c_conv().bf16_to_f32(src, dst, n)
    return bytes(out)


def convert_tensor(raw: bytes, dtype: str, target_dtype: str) -> tuple[bytes, str]:
    if dtype == target_dtype:
        return raw, dtype
    if dtype == "F8_E4M3":
        return raw, "fp8_e4m3"
    if dtype == "BF16":
        if target_dtype == "fp16":
            return bf16_bytes_to_fp16_bytes(raw), "fp16"
        if target_dtype == "fp32":
            return bf16_bytes_to_fp32_bytes(raw), "fp32"
        return raw, "bf16"
    if dtype == "F16":
        if target_dtype == "fp32":
            if np is not None:
                return np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes(), "fp32"
            n = len(raw) // 2
            out = bytearray(n * 4)
            src = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
            dst = (ctypes.c_char * len(out)).from_buffer(out)
            _get_c_conv().f16_to_f32(src, dst, n)
            return bytes(out), "fp32"
        return raw, "fp16"
    if dtype == "F32":
        if target_dtype == "fp16":
            if np is not None:
                return np.frombuffer(raw, dtype=np.float32).astype(np.float16).tobytes(), "fp16"
            n = len(raw) // 4
            out = bytearray(n * 2)
            src = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
            dst = (ctypes.c_char * len(out)).from_buffer(out)
            _get_c_conv().f32_to_f16(src, dst, n)
            return bytes(out), "fp16"
        return raw, "fp32"
    if dtype in ("I64", "I32", "U8"):
        return raw, dtype.lower()
    raise ValueError(f"Unsupported dtype conversion: {dtype} -> {target_dtype}")


def load_manifest(out_dir: Path) -> dict[str, Any]:
    mp = out_dir / "manifest.json"
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {"schema": "undertow-dit-v1", "arch": "single_stream_dit"}


def save_manifest(out_dir: Path, m: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "manifest.json")


def open_sharded_index(comp_dir: Path, stem: str) -> tuple[dict[str, Path], dict[Path, tuple[dict[str, Any], int]]]:
    idx_path = comp_dir / f"{stem}.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = {k: comp_dir / v for k, v in idx["weight_map"].items()}
        shard_paths = sorted(set(wm.values()))
    else:
        single = comp_dir / f"{stem}.safetensors"
        hdr, _ = read_st_header(single)
        wm = {k: single for k in hdr if k != "__metadata__"}
        shard_paths = [single]
    headers = {p: read_st_header(p) for p in shard_paths}
    return wm, headers


def write_aligned_blob(f, data: bytes, align: int = 256) -> tuple[int, int]:
    pos = align_up(f.tell(), align)
    if pos > f.tell():
        f.write(b"\x00" * (pos - f.tell()))
    f.write(data)
    return pos, len(data)


def pack_dit(src_dir: Path, out_dir: Path, delete_src: bool) -> None:
    comp_dir = src_dir / "transformer"
    cfg = json.loads((comp_dir / "config.json").read_text(encoding="utf-8"))
    wm, headers = open_sharded_index(comp_dir, "diffusion_pytorch_model")

    num_layers = int(cfg["num_layers"])
    layer_keys: list[list[str]] = [[] for _ in range(num_layers)]
    io_keys: list[str] = []
    pat = re.compile(r"^layers\.(\d+)\.(.+)$")

    for k in sorted(wm.keys()):
        m = pat.match(k)
        if m:
            layer_keys[int(m.group(1))].append(k)
        else:
            io_keys.append(k)

    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Pack small non-layer IO / conditioning / final tensors into dit_io.bin
    io_meta: dict[str, Any] = {}
    with open(out_dir / "dit_io.bin", "wb") as f:
        for k in io_keys:
            sp = wm[k]
            hdr, base = headers[sp]
            tmeta = hdr[k]
            raw = read_st_tensor_raw(sp, base, tmeta)
            st_dt = tmeta["dtype"]
            if st_dt == "F8_E4M3":
                data, dt = raw, "fp8_e4m3"
            elif k.endswith(".weight_scale") or k.endswith(".bias") or "norm" in k:
                data, dt = convert_tensor(raw, st_dt, "fp32")
            else:
                data, dt = convert_tensor(raw, st_dt, "fp16")
            off, sz = write_aligned_blob(f, data, 256)
            io_meta[k] = {"offset": off, "bytes": sz, "shape": tmeta["shape"], "dtype": dt}
        io_total = align_up(f.tell(), ALIGN)
        f.truncate(io_total)

    # 2. Pack each transformer layer contiguously & 4KB-aligned into dit_layers.bin
    layers_meta: list[dict[str, Any]] = []
    max_layer_bytes = 0
    with open(out_dir / "dit_layers.bin", "wb") as f:
        for L in range(num_layers):
            layer_start = align_up(f.tell(), ALIGN)
            if layer_start > f.tell():
                f.write(b"\x00" * (layer_start - f.tell()))
            tensors: dict[str, Any] = {}
            for k in layer_keys[L]:
                sp = wm[k]
                hdr, base = headers[sp]
                tmeta = hdr[k]
                raw = read_st_tensor_raw(sp, base, tmeta)
                st_dt = tmeta["dtype"]
                rel_name = k.split(f"layers.{L}.", 1)[1]
                if st_dt == "F8_E4M3":
                    data, dt = raw, "fp8_e4m3"
                elif rel_name.endswith(".weight_scale") or rel_name.endswith(".bias") or "norm" in rel_name:
                    data, dt = convert_tensor(raw, st_dt, "fp32")
                else:
                    data, dt = convert_tensor(raw, st_dt, "fp16")
                abs_off, sz = write_aligned_blob(f, data, 256)
                tensors[rel_name] = {
                    "offset": abs_off - layer_start,
                    "bytes": sz,
                    "shape": tmeta["shape"],
                    "dtype": dt,
                }
            layer_end = align_up(f.tell(), ALIGN)
            if layer_end > f.tell():
                f.write(b"\x00" * (layer_end - f.tell()))
            lsize = layer_end - layer_start
            max_layer_bytes = max(max_layer_bytes, lsize)
            layers_meta.append({"index": L, "offset": layer_start, "bytes": lsize, "tensors": tensors})
            if (L + 1) % 8 == 0 or L == num_layers - 1:
                print(f"[pack_udit:dit] layer {L+1}/{num_layers} ({lsize/1048576:.1f} MiB)", flush=True)

    manifest = load_manifest(out_dir)
    manifest["dit"] = {
        "config": cfg,
        "io_file": "dit_io.bin",
        "io_bytes": io_total,
        "io_tensors": io_meta,
        "layers_file": "dit_layers.bin",
        "num_layers": num_layers,
        "max_layer_bytes": max_layer_bytes,
        "layers": layers_meta,
    }
    save_manifest(out_dir, manifest)
    print(f"[pack_udit:dit] DONE: dit_io={io_total/1048576:.1f} MiB, max_layer={max_layer_bytes/1048576:.1f} MiB", flush=True)

    if delete_src:
        for sp in sorted(set(wm.values())):
            print(f"[pack_udit:dit] deleting source shard {sp.name}", flush=True)
            sp.unlink(missing_ok=True)


def rewrite_vae_key(key: str) -> str | None:
    """Canonical Flux2 KL AutoEncoder key mapping (matches ideogram4/autoencoder.py)."""
    if key.startswith("bn."):
        return key
    if key.startswith("quant_conv."):
        return "encoder." + key
    if key.startswith("post_quant_conv."):
        return "decoder." + key
    if key.startswith(("encoder.conv_in.", "encoder.conv_out.", "decoder.conv_in.", "decoder.conv_out.")):
        return key
    if key.startswith("encoder.conv_norm_out."):
        return key.replace("encoder.conv_norm_out.", "encoder.norm_out.", 1)
    if key.startswith("decoder.conv_norm_out."):
        return key.replace("decoder.conv_norm_out.", "decoder.norm_out.", 1)
    m = re.match(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)$", key)
    if m:
        side, idx, rest = m.group(1), int(m.group(2)), m.group(3)
        rest = rest.replace("conv_shortcut.", "nin_shortcut.")
        return f"{side}.mid.block_{idx + 1}.{rest}"
    m = re.match(r"^(encoder|decoder)\.mid_block\.attentions\.0\.(.+)$", key)
    if m:
        side, rest = m.group(1), m.group(2)
        mapping = {
            "group_norm.": "norm.",
            "to_q.": "q.",
            "to_k.": "k.",
            "to_v.": "v.",
            "to_out.0.": "proj_out.",
        }
        for a, b in mapping.items():
            if rest.startswith(a):
                return f"{side}.mid.attn_1.{b}{rest[len(a):]}"
    m = re.match(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", key)
    if m:
        lvl, idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        rest = rest.replace("conv_shortcut.", "nin_shortcut.")
        return f"encoder.down.{lvl}.block.{idx}.{rest}"
    m = re.match(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.(.+)$", key)
    if m:
        return f"encoder.down.{int(m.group(1))}.downsample.{m.group(2)}"
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", key)
    if m:
        # Diffusers up_blocks are reversed relative to AutoEncoder.decoder.up (4 resolutions: 0..3)
        lvl = 3 - int(m.group(1))
        idx, rest = int(m.group(2)), m.group(3)
        rest = rest.replace("conv_shortcut.", "nin_shortcut.")
        return f"decoder.up.{lvl}.block.{idx}.{rest}"
    m = re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.+)$", key)
    if m:
        lvl = 3 - int(m.group(1))
        return f"decoder.up.{lvl}.upsample.{m.group(2)}"
    return None


def pack_vae(src_dir: Path, out_dir: Path, delete_src: bool) -> None:
    comp_dir = src_dir / "vae"
    cfg = json.loads((comp_dir / "config.json").read_text(encoding="utf-8"))
    st_path = comp_dir / "diffusion_pytorch_model.safetensors"
    hdr, base = read_st_header(st_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    vae_meta: dict[str, Any] = {}
    with open(out_dir / "vae.bin", "wb") as f:
        for k in sorted(hdr.keys()):
            if k == "__metadata__":
                continue
            ck = rewrite_vae_key(k)
            if ck is None:
                raise KeyError(f"Unrecognized VAE key: {k}")
            tmeta = hdr[k]
            raw = read_st_tensor_raw(st_path, base, tmeta)
            shape = list(tmeta["shape"])
            if ".mid.attn_1." in ck and ck.endswith(".weight") and len(shape) == 2:
                shape = shape + [1, 1]
            # Store all VAE weights cleanly in FP32 for exact GroupNorm/Conv accuracy (only ~335 MB; runs once at end!)
            # 170 MB in FP16 or 335 MB in FP32 - FP32 is tiny (0.33 GiB), zero precision risk, and trivial in Metal.
            data, dt = convert_tensor(raw, tmeta["dtype"], "fp32")
            off, sz = write_aligned_blob(f, data, 64)
            vae_meta[ck] = {"offset": off, "bytes": sz, "shape": shape, "dtype": dt}
        total = align_up(f.tell(), ALIGN)
        f.truncate(total)

    manifest = load_manifest(out_dir)
    manifest["vae"] = {
        "config": cfg,
        "file": "vae.bin",
        "bytes": total,
        "tensors": vae_meta,
    }
    save_manifest(out_dir, manifest)
    print(f"[pack_udit:vae] DONE: vae.bin={total/1048576:.1f} MiB ({len(vae_meta)} tensors)", flush=True)

    if delete_src:
        st_path.unlink(missing_ok=True)


def pack_text(src_dir: Path, out_dir: Path, delete_src: bool) -> None:
    comp_dir = src_dir / "text_encoder"
    cfg = json.loads((comp_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    wm, headers = open_sharded_index(comp_dir, "model")

    num_layers = int(tcfg["num_hidden_layers"])
    layer_keys: list[list[str]] = [[] for _ in range(num_layers)]
    pat = re.compile(r"^language_model\.layers\.(\d+)\.(.+)$")

    embed_key = "language_model.embed_tokens.weight"
    norm_key = "language_model.norm.weight"
    dropped_visual = 0

    for k in sorted(wm.keys()):
        if k.startswith("visual."):
            dropped_visual += 1
            continue
        m = pat.match(k)
        if m:
            layer_keys[int(m.group(1))].append(k)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Store embed_tokens on disk for zero-RAM row pread (~1.24 GiB FP16)
    sp = wm[embed_key]
    hdr, base = headers[sp]
    emeta = hdr[embed_key]
    eraw = read_st_tensor_raw(sp, base, emeta)
    edata, edt = convert_tensor(eraw, emeta["dtype"], "fp16")
    with open(out_dir / "text_embed.bin", "wb") as f:
        f.write(edata)

    # 2. Pack 36 language_model layers contiguously & 4KB-aligned for 2-layer MTLIO ping-pong!
    layers_meta: list[dict[str, Any]] = []
    max_layer_bytes = 0
    with open(out_dir / "text_layers.bin", "wb") as f:
        for L in range(num_layers):
            layer_start = align_up(f.tell(), ALIGN)
            if layer_start > f.tell():
                f.write(b"\x00" * (layer_start - f.tell()))
            tensors: dict[str, Any] = {}
            for k in layer_keys[L]:
                sp = wm[k]
                hdr, base = headers[sp]
                tmeta = hdr[k]
                raw = read_st_tensor_raw(sp, base, tmeta)
                st_dt = tmeta["dtype"]
                rel_name = k.split(f"language_model.layers.{L}.", 1)[1]
                if st_dt == "F8_E4M3":
                    data, dt = raw, "fp8_e4m3"
                elif rel_name.endswith(".weight_scale") or rel_name.endswith(".bias") or "norm" in rel_name:
                    data, dt = convert_tensor(raw, st_dt, "fp32")
                else:
                    data, dt = convert_tensor(raw, st_dt, "fp16")
                abs_off, sz = write_aligned_blob(f, data, 256)
                tensors[rel_name] = {
                    "offset": abs_off - layer_start,
                    "bytes": sz,
                    "shape": tmeta["shape"],
                    "dtype": dt,
                }
            layer_end = align_up(f.tell(), ALIGN)
            if layer_end > f.tell():
                f.write(b"\x00" * (layer_end - f.tell()))
            lsize = layer_end - layer_start
            max_layer_bytes = max(max_layer_bytes, lsize)
            layers_meta.append({"index": L, "offset": layer_start, "bytes": lsize, "tensors": tensors})
            if (L + 1) % 9 == 0 or L == num_layers - 1:
                print(f"[pack_udit:text] layer {L+1}/{num_layers} ({lsize/1048576:.1f} MiB)", flush=True)

    # Copy tokenizer.json for native BPE tokenization
    tok_src = src_dir / "tokenizer/tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")

    manifest = load_manifest(out_dir)
    manifest["text_encoder"] = {
        "config": tcfg,
        "activation_layers": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35],
        "embed_file": "text_embed.bin",
        "embed_shape": emeta["shape"],
        "embed_dtype": edt,
        "layers_file": "text_layers.bin",
        "num_layers": num_layers,
        "max_layer_bytes": max_layer_bytes,
        "layers": layers_meta,
    }
    save_manifest(out_dir, manifest)
    print(
        f"[pack_udit:text] DONE: dropped {dropped_visual} unused visual tensors, "
        f"embed={len(edata)/1048576:.1f} MiB, max_layer={max_layer_bytes/1048576:.1f} MiB",
        flush=True,
    )

    if delete_src:
        for sp in sorted(set(wm.values())):
            print(f"[pack_udit:text] deleting source shard {sp.name}", flush=True)
            sp.unlink(missing_ok=True)


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    cmd = sys.argv[1]
    src_dir = Path(sys.argv[2]).expanduser()
    out_dir = Path(sys.argv[3]).expanduser()
    delete_src = "--delete" in sys.argv[4:]

    if cmd in ("dit", "all"):
        pack_dit(src_dir, out_dir, delete_src)
    if cmd in ("vae", "all"):
        pack_vae(src_dir, out_dir, delete_src)
    if cmd in ("text", "all"):
        pack_text(src_dir, out_dir, delete_src)


if __name__ == "__main__":
    main()
