#!/usr/bin/env python3
"""
Model-agnostic `.q4mob` resident repacker.

Applies a sensitivity policy JSON (from `tools/calibrate_resident.py`) to an existing
`.q4mob` bundle and writes a new compact bundle directory:
  - Untouched large files (`experts.bin`, `embed.bin`, `ple.bin`, tokenizer files) are
    cloned with APFS copy-on-write (`cp -c`, 0 extra disk bytes on macOS; falls back to
    symlink across filesystems) so the original bundle is never modified.
  - Only `resident.bin` and `manifest.json` are rewritten, using exact MLX-compatible
    affine quantization (uint32 LSB-first packing, BF16 scales/biases, 64-byte alignment).
  - Pure NumPy implementation: runs in ~10s on Apple Silicon with zero MLX dependency.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


def role_of(name: str) -> str:
    return re.sub(r"\.\d+\.", ".*.", name)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    # Round-to-nearest-even float32 -> bfloat16 (matches IEEE / MLX)
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def unpack_affine(w_u32: np.ndarray, bits: int, in_dim: int) -> np.ndarray:
    """Unpack MLX affine uint32 weights [out_dim, packed_u32] -> uint8 [out_dim, in_dim]."""
    out_dim = w_u32.shape[0]
    if bits == 8:
        return w_u32.view(np.uint8).reshape(out_dim, in_dim)
    if bits == 4:
        b = w_u32.view(np.uint8).reshape(out_dim, in_dim // 2)
        out = np.empty((out_dim, in_dim), dtype=np.uint8)
        out[:, 0::2] = b & np.uint8(0x0F)
        out[:, 1::2] = (b >> np.uint8(4)) & np.uint8(0x0F)
        return out
    if bits == 6:
        # 16 values packed in 3 uint32 words (96 bits = 16 * 6 bits), LSB-first
        w3 = w_u32.reshape(out_dim, in_dim // 16, 3)
        u0 = w3[:, :, 0]
        u1 = w3[:, :, 1]
        u2 = w3[:, :, 2]
        out = np.empty((out_dim, in_dim // 16, 16), dtype=np.uint8)
        out[:, :, 0]  = u0 & 0x3F
        out[:, :, 1]  = (u0 >> 6) & 0x3F
        out[:, :, 2]  = (u0 >> 12) & 0x3F
        out[:, :, 3]  = (u0 >> 18) & 0x3F
        out[:, :, 4]  = (u0 >> 24) & 0x3F
        out[:, :, 5]  = ((u0 >> 30) | (u1 << 2)) & 0x3F
        out[:, :, 6]  = (u1 >> 4) & 0x3F
        out[:, :, 7]  = (u1 >> 10) & 0x3F
        out[:, :, 8]  = (u1 >> 16) & 0x3F
        out[:, :, 9]  = (u1 >> 22) & 0x3F
        out[:, :, 10] = ((u1 >> 28) | (u2 << 4)) & 0x3F
        out[:, :, 11] = (u2 >> 2) & 0x3F
        out[:, :, 12] = (u2 >> 8) & 0x3F
        out[:, :, 13] = (u2 >> 14) & 0x3F
        out[:, :, 14] = (u2 >> 20) & 0x3F
        out[:, :, 15] = (u2 >> 26) & 0x3F
        return out.reshape(out_dim, in_dim)
    raise ValueError(f"Unsupported unpack bits: {bits}")


def pack_affine(q_u8: np.ndarray, bits: int) -> np.ndarray:
    """Pack uint8 [out_dim, in_dim] -> MLX affine uint32 [out_dim, packed_u32]."""
    out_dim, in_dim = q_u8.shape
    if bits == 8:
        return np.ascontiguousarray(q_u8, dtype=np.uint8).view(np.uint32).reshape(out_dim, in_dim // 4)
    if bits == 4:
        lo = q_u8[:, 0::2] & np.uint8(0x0F)
        hi = (q_u8[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
        packed_u8 = np.ascontiguousarray(lo | hi, dtype=np.uint8)
        return packed_u8.view(np.uint32).reshape(out_dim, in_dim // 8)
    if bits == 6:
        q = q_u8.reshape(out_dim, in_dim // 16, 16).astype(np.uint32)
        u0 = (
            q[:, :, 0]
            | (q[:, :, 1] << 6)
            | (q[:, :, 2] << 12)
            | (q[:, :, 3] << 18)
            | (q[:, :, 4] << 24)
            | ((q[:, :, 5] & 0x3) << 30)
        )
        u1 = (
            (q[:, :, 5] >> 2)
            | (q[:, :, 6] << 4)
            | (q[:, :, 7] << 10)
            | (q[:, :, 8] << 16)
            | (q[:, :, 9] << 22)
            | ((q[:, :, 10] & 0xF) << 28)
        )
        u2 = (
            (q[:, :, 10] >> 4)
            | (q[:, :, 11] << 2)
            | (q[:, :, 12] << 8)
            | (q[:, :, 13] << 14)
            | (q[:, :, 14] << 20)
            | (q[:, :, 15] << 26)
        )
        out = np.stack([u0, u1, u2], axis=-1).reshape(out_dim, (in_dim * 3) // 16)
        return np.ascontiguousarray(out, dtype=np.uint32)
    raise ValueError(f"Unsupported pack bits: {bits}")


def requantize_matrix(
    w_u32: np.ndarray,
    scales_bf16: np.ndarray,
    biases_bf16: np.ndarray,
    in_bits: int,
    in_gs: int,
    out_bits: int,
    out_gs: int,
):
    """Dequantize MLX affine matrix in row chunks and re-quantize to (out_bits, out_gs)."""
    out_dim = w_u32.shape[0]
    in_dim = scales_bf16.shape[1] * in_gs
    assert in_dim % out_gs == 0, f"in_dim={in_dim} not divisible by out_gs={out_gs}"

    n_out_g = in_dim // out_gs
    packed_cols = (in_dim * out_bits) // 32
    new_w = np.empty((out_dim, packed_cols), dtype=np.uint32)
    new_s = np.empty((out_dim, n_out_g), dtype=np.uint16)
    new_b = np.empty((out_dim, n_out_g), dtype=np.uint16)

    qmax = float((1 << out_bits) - 1)
    # Process in row chunks to keep peak RAM tiny (< 128 MiB even for 248k-row lm_head!)
    chunk = 4096
    for r0 in range(0, out_dim, chunk):
        r1 = min(out_dim, r0 + chunk)
        q_in = unpack_affine(w_u32[r0:r1], in_bits, in_dim).astype(np.float32)
        s_in = bf16_to_f32(scales_bf16[r0:r1])
        b_in = bf16_to_f32(biases_bf16[r0:r1])

        fp = q_in.reshape(r1 - r0, in_dim // in_gs, in_gs)
        fp = fp * s_in[:, :, None] + b_in[:, :, None]
        fp = fp.reshape(r1 - r0, n_out_g, out_gs)

        mn = fp.min(axis=-1)
        mx_v = fp.max(axis=-1)
        # Round scale & bias through BF16 (matches MLX affine quantization behavior)
        sc_f32 = (mx_v - mn) / qmax
        sc_bf16 = f32_to_bf16(sc_f32)
        bi_bf16 = f32_to_bf16(mn)
        sc_eff = bf16_to_f32(sc_bf16)
        bi_eff = bf16_to_f32(bi_bf16)

        inv_sc = np.where(sc_eff > 0.0, 1.0 / np.where(sc_eff > 0.0, sc_eff, 1.0), 0.0)
        q_out = np.rint((fp - bi_eff[:, :, None]) * inv_sc[:, :, None])
        q_out = np.clip(q_out, 0.0, qmax).astype(np.uint8).reshape(r1 - r0, in_dim)

        new_w[r0:r1] = pack_affine(q_out, out_bits)
        new_s[r0:r1] = sc_bf16
        new_b[r0:r1] = bi_bf16

    return new_w, new_s, new_b


def clone_or_link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    # Try APFS zero-byte copy-on-write clone first on macOS
    r = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
    if r.returncode == 0:
        return "apfs-clone"
    os.symlink(src.resolve(), dst)
    return "symlink"


def align_up(v: int, align: int) -> int:
    return (v + align - 1) & ~(align - 1)


def main():
    ap = argparse.ArgumentParser(description="Repack .q4mob resident.bin using a generalized sensitivity policy")
    ap.add_argument("--src", required=True, help="Source .q4mob bundle directory (never modified)")
    ap.add_argument("--policy", required=True, help="Sensitivity policy JSON from calibrate_resident.py")
    ap.add_argument("--dst", required=True, help="Destination .q4mob bundle directory")
    args = ap.parse_args()

    t0 = time.time()
    src_dir = Path(args.src).resolve()
    dst_dir = Path(args.dst).resolve()
    if src_dir == dst_dir:
        raise SystemExit("Refusing to overwrite source bundle in-place; choose a separate --dst directory.")

    policy = json.loads(Path(args.policy).read_text())
    role_map = policy["roles"]

    manifest = json.loads((src_dir / "manifest.json").read_text())
    res_meta = manifest["resident"]
    align = int(res_meta.get("align", 64))
    tensors = res_meta["tensors"]

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Clone untouched files (experts.bin, embed.bin, ple.bin, tokenizer, etc.)
    for item in sorted(src_dir.iterdir()):
        if item.name in ("resident.bin", "manifest.json", ".packed.json"):
            continue
        if item.is_file():
            mode = clone_or_link(item, dst_dir / item.name)
            print(f"  linked {item.name:26s} ({mode})")

    # Build lookup of quantized projection prefixes (.weight + .scales + .biases)
    proj_targets = {}
    for k, meta in tensors.items():
        if not k.endswith(".weight") or "bits" not in meta:
            continue
        prefix = k[:-len(".weight")]
        if (prefix + ".scales") not in tensors or (prefix + ".biases") not in tensors:
            continue
        r = role_of(prefix)
        # Match either full role or suffix role (in case prefix_root differed)
        rule = role_map.get(r)
        if rule is None:
            for pr, rv in role_map.items():
                if r == pr or r.endswith("." + pr) or pr.endswith("." + r):
                    rule = rv
                    break
        if rule is not None:
            tb = int(rule["target_bits"])
            tgs = int(rule.get("group_size", meta["group_size"]))
            if tb < int(meta["bits"]):
                proj_targets[prefix] = (tb, tgs)

    print(f"Re-quantizing {len(proj_targets)} quantized projections inside resident.bin...")

    src_res = np.memmap(src_dir / "resident.bin", dtype=np.uint8, mode="r")
    new_tensors = {}
    out_bin_path = dst_dir / "resident.bin"

    handled = set()
    offset = 0
    saved_bytes = 0
    repacked_count = 0

    with open(out_bin_path, "wb") as fout:
        def write_aligned(raw: bytes) -> int:
            nonlocal offset
            aligned = align_up(offset, align)
            if aligned > offset:
                fout.write(b"\x00" * (aligned - offset))
                offset = aligned
            start = offset
            fout.write(raw)
            offset += len(raw)
            return start

        for name in list(tensors.keys()):
            if name in handled:
                continue

            # Check if this tensor belongs to a projection being re-quantized
            prefix = None
            for suf in (".weight", ".scales", ".biases"):
                if name.endswith(suf) and name[:-len(suf)] in proj_targets:
                    prefix = name[:-len(suf)]
                    break

            if prefix is not None:
                tb, tgs = proj_targets[prefix]
                wm = tensors[prefix + ".weight"]
                sm = tensors[prefix + ".scales"]
                bm = tensors[prefix + ".biases"]
                handled.update([prefix + ".weight", prefix + ".scales", prefix + ".biases"])

                in_bits = int(wm["bits"])
                in_gs = int(wm["group_size"])
                w_arr = np.frombuffer(src_res[wm["offset"]:wm["offset"] + wm["nbytes"]], dtype=np.uint32).reshape(wm["shape"])
                s_arr = np.frombuffer(src_res[sm["offset"]:sm["offset"] + sm["nbytes"]], dtype=np.uint16).reshape(sm["shape"])
                b_arr = np.frombuffer(src_res[bm["offset"]:bm["offset"] + bm["nbytes"]], dtype=np.uint16).reshape(bm["shape"])

                nw, ns, nb = requantize_matrix(w_arr, s_arr, b_arr, in_bits, in_gs, tb, tgs)
                old_tot = wm["nbytes"] + sm["nbytes"] + bm["nbytes"]
                new_tot = nw.nbytes + ns.nbytes + nb.nbytes
                saved_bytes += (old_tot - new_tot)
                repacked_count += 1

                boff = write_aligned(nb.tobytes())
                soff = write_aligned(ns.tobytes())
                woff = write_aligned(nw.tobytes())

                new_tensors[prefix + ".biases"] = {
                    "offset": boff, "nbytes": int(nb.nbytes), "dtype": "BF16", "shape": list(nb.shape)
                }
                new_tensors[prefix + ".scales"] = {
                    "offset": soff, "nbytes": int(ns.nbytes), "dtype": "BF16", "shape": list(ns.shape)
                }
                new_tensors[prefix + ".weight"] = {
                    "offset": woff,
                    "nbytes": int(nw.nbytes),
                    "dtype": "U32",
                    "shape": list(nw.shape),
                    "bits": tb,
                    "group_size": tgs,
                    "mode": "affine",
                }
            else:
                meta = tensors[name]
                handled.add(name)
                raw = bytes(src_res[meta["offset"]:meta["offset"] + meta["nbytes"]])
                off = write_aligned(raw)
                entry = dict(meta)
                entry["offset"] = off
                new_tensors[name] = entry

        # Final pad to alignment
        end_aligned = align_up(offset, align)
        if end_aligned > offset:
            fout.write(b"\x00" * (end_aligned - offset))
            offset = end_aligned

    old_total = int(res_meta["total_bytes"])
    manifest["resident"]["total_bytes"] = offset
    manifest["resident"]["tensors"] = new_tensors
    manifest["resident_compression"] = {
        "schema": policy.get("schema", "undertow-resident-policy-v1"),
        "orig_total_bytes": old_total,
        "new_total_bytes": offset,
        "saved_mb": round((old_total - offset) / (1024 * 1024), 2),
        "repacked_projections": repacked_count,
        "calibration_summary": policy.get("summary", {}),
    }
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(
        f"\nDone in {time.time() - t0:.1f}s: resident.bin {old_total / 1024**3:.3f} GiB -> "
        f"{offset / 1024**3:.3f} GiB (saved {(old_total - offset) / 1024**2:.1f} MiB, {repacked_count} projections)"
    )


if __name__ == "__main__":
    main()
