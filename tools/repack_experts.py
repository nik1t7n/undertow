#!/usr/bin/env python3
"""
Model-agnostic Hotness-Split + Hadamard-128 Expert Repacker for `.q4mob` bundles.

Reads an existing `.q4mob` bundle + an `expert_profile.bin` ("UTP1" per-expert routing
frequencies from real traffic or multi-domain calibration) and builds a compact output
bundle where:
  - Top `hot_frac` (default 35%) hottest experts per layer stay bit-exact Q4 (fmt=0, 1.69 MiB).
  - Remaining cold tail experts (fmt=1, 1.0625 MiB = -37.3% SSD bytes) are rotated by a
    normalized 128-wide Walsh-Hadamard transform (H128) and quantized to Q2 gate/up + Q3 down
    (gs=64, exact BF16 affine scales/biases, 64-KiB aligned).
  - Writes `expert_index.bin` (16 B/entry: u64 offset, u32 nbytes, u32 fmt) and updates
    `manifest.json` while APFS-cloning untouched files (`resident.bin`, `embed.bin`, `ple.bin`).
"""
import argparse
import concurrent.futures
import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

# Precomputed normalized 128x128 Walsh-Hadamard matrix (symmetric orthogonal: H128^T == H128)
def _make_h128():
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return np.ascontiguousarray((H / np.sqrt(128.0)).astype(np.float32))

H128 = _make_h128()

# Exact fixed byte layout for Cold Expert (fmt=1, total = 1,114,112 B = 1.0625 MiB)
COLD_FIELDS = [
    ("gate_proj.weight", 0,       262144),
    ("gate_proj.scales", 262144,   32768),
    ("gate_proj.biases", 294912,   32768),
    ("up_proj.weight",   327680,  262144),
    ("up_proj.scales",   589824,   32768),
    ("up_proj.biases",   622592,   32768),
    ("down_proj.weight", 655360,  393216),
    ("down_proj.scales", 1048576,  32768),
    ("down_proj.biases", 1081344,  32768),
]
COLD_BYTES = 1114112


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def unpack_q4_u8(raw: np.ndarray, out_dim: int, in_dim: int) -> np.ndarray:
    b = raw.reshape(out_dim, in_dim // 2)
    out = np.empty((out_dim, in_dim), dtype=np.uint8)
    out[:, 0::2] = b & np.uint8(0x0F)
    out[:, 1::2] = (b >> np.uint8(4)) & np.uint8(0x0F)
    return out


def pack_q2_u32(q: np.ndarray) -> np.ndarray:
    """Pack uint8 [out_dim, in_dim] (values 0..3) -> uint32 [out_dim, in_dim // 16], LSB-first."""
    out_dim, in_dim = q.shape
    v = q.reshape(out_dim, in_dim // 16, 16).astype(np.uint32)
    w = np.zeros((out_dim, in_dim // 16), dtype=np.uint32)
    for k in range(16):
        w |= (v[:, :, k] & np.uint32(3)) << np.uint32(2 * k)
    return np.ascontiguousarray(w, dtype=np.uint32)


def pack_q3_u16(q: np.ndarray) -> np.ndarray:
    """Pack uint8 [out_dim, in_dim] (values 0..7) -> uint16 [out_dim, (in_dim // 16) * 3], 16 vals -> 3 u16."""
    out_dim, in_dim = q.shape
    v = q.reshape(out_dim, in_dim // 16, 16).astype(np.uint16)
    u0 = (
        v[:, :, 0]
        | (v[:, :, 1] << 3)
        | (v[:, :, 2] << 6)
        | (v[:, :, 3] << 9)
        | (v[:, :, 4] << 12)
        | ((v[:, :, 5] & 1) << 15)
    )
    u1 = (
        (v[:, :, 5] >> 1)
        | (v[:, :, 6] << 2)
        | (v[:, :, 7] << 5)
        | (v[:, :, 8] << 8)
        | (v[:, :, 9] << 11)
        | ((v[:, :, 10] & 3) << 14)
    )
    u2 = (
        (v[:, :, 10] >> 2)
        | (v[:, :, 11] << 1)
        | (v[:, :, 12] << 4)
        | (v[:, :, 13] << 7)
        | (v[:, :, 14] << 10)
        | (v[:, :, 15] << 13)
    )
    out = np.stack([u0, u1, u2], axis=-1).reshape(out_dim, (in_dim // 16) * 3)
    return np.ascontiguousarray(out, dtype=np.uint16)


def quant_had128(fp: np.ndarray, bits: int, gs: int = 64):
    """Apply H128 rotation along input dim and affine-quantize to `bits` with BF16 scales/biases."""
    out_dim, in_dim = fp.shape
    # Rotate last dim in 128-wide blocks
    rot = (fp.reshape(out_dim, in_dim // 128, 128) @ H128).reshape(out_dim, in_dim // gs, gs)
    qmax = float((1 << bits) - 1)
    mn = rot.min(axis=-1)
    mx = rot.max(axis=-1)
    sc_bf16 = f32_to_bf16((mx - mn) / qmax)
    bi_bf16 = f32_to_bf16(mn)
    sc_eff = bf16_to_f32(sc_bf16)
    bi_eff = bf16_to_f32(bi_bf16)
    inv_sc = np.where(sc_eff > 0.0, 1.0 / np.where(sc_eff > 0.0, sc_eff, 1.0), 0.0)
    q = np.clip(np.rint((rot - bi_eff[:, :, None]) * inv_sc[:, :, None]), 0.0, qmax).astype(np.uint8)
    q = q.reshape(out_dim, in_dim)
    packed = pack_q2_u32(q) if bits == 2 else pack_q3_u16(q)
    return packed, sc_bf16, bi_bf16


# Globals initialized per worker process
_SRC_PATH = None
_FIELDS = None
_EXPERT_BYTES = 0


def _init_worker(src_path: str, fields, expert_bytes: int):
    global _SRC_PATH, _FIELDS, _EXPERT_BYTES
    _SRC_PATH = src_path
    _FIELDS = fields
    _EXPERT_BYTES = expert_bytes


def _compress_cold_batch(slot_ids):
    """Compress a batch of cold experts [slot_ids] -> list of (slot_id, bytes)."""
    mm = np.memmap(_SRC_PATH, dtype=np.uint8, mode="r")
    results = []
    for slot in slot_ids:
        base = slot * _EXPERT_BYTES
        buf = bytearray(COLD_BYTES)
        # gate [512, 2048] -> Q2, up [512, 2048] -> Q2, down [2048, 512] -> Q3
        specs = [
            (0, 1, 2, 512, 2048, 2, 0),
            (3, 4, 5, 512, 2048, 2, 3),
            (6, 7, 8, 2048, 512, 3, 6),
        ]
        for wi, si, bi, out_d, in_d, tbits, ci in specs:
            w_off, w_len = _FIELDS[wi]
            s_off, s_len = _FIELDS[si]
            b_off, b_len = _FIELDS[bi]
            w_q4 = unpack_q4_u8(mm[base + w_off:base + w_off + w_len], out_d, in_d).astype(np.float32)
            s_f32 = bf16_to_f32(np.frombuffer(mm[base + s_off:base + s_off + s_len], dtype=np.uint16).reshape(out_d, in_d // 64))
            b_f32 = bf16_to_f32(np.frombuffer(mm[base + b_off:base + b_off + b_len], dtype=np.uint16).reshape(out_d, in_d // 64))
            fp = (w_q4.reshape(out_d, in_d // 64, 64) * s_f32[:, :, None] + b_f32[:, :, None]).reshape(out_d, in_d)
            pw, ps, pb = quant_had128(fp, tbits, 64)
            for k, arr in enumerate((pw, ps, pb)):
                _, dst_off, dst_len = COLD_FIELDS[ci + k]
                raw = arr.tobytes()
                assert len(raw) == dst_len, f"len {len(raw)} != {dst_len}"
                buf[dst_off:dst_off + dst_len] = raw
        results.append((slot, bytes(buf)))
    return results


def clone_or_link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    r = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
    if r.returncode == 0:
        return "apfs-clone"
    os.symlink(src.resolve(), dst)
    return "symlink"


def main():
    ap = argparse.ArgumentParser(description="Hotness-Split + Hadamard-128 Q2/Q3 Expert Repacker")
    ap.add_argument("--src", required=True, help="Source .q4mob bundle directory")
    ap.add_argument("--profile", required=True, help="expert_profile.bin (UTP1 format) for hotness ranking")
    ap.add_argument("--dst", required=True, help="Destination .q4mob bundle directory")
    ap.add_argument("--hot-frac", type=float, default=0.35, help="Fraction of hottest experts per layer kept at Q4")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    args = ap.parse_args()

    t0 = time.time()
    src_dir = Path(args.src).resolve()
    dst_dir = Path(args.dst).resolve()
    if src_dir == dst_dir:
        raise SystemExit("Refusing to overwrite source bundle in-place.")

    manifest = json.loads((src_dir / "manifest.json").read_text())
    xm = manifest["experts"]
    expert_bytes = int(xm["expert_bytes"])
    num_experts = int(xm["num_experts"])
    fields = [(int(f["offset"]), int(f["nbytes"])) for f in xm["fields"]]
    src_exp_path = src_dir / "experts.bin"
    total_slots = src_exp_path.stat().st_size // expert_bytes
    num_layers = total_slots // num_experts

    # Load UTP1 profile scores
    prof_raw = Path(args.profile).read_bytes()
    magic, num_keys, sessions, _ = struct.unpack("<4I", prof_raw[:16])
    assert magic == 0x55545031, f"Bad profile magic: {hex(magic)}"
    scores = np.frombuffer(prof_raw[16:16 + num_keys * 4], dtype=np.float32)

    # Decide hot vs cold per layer (MTP layer kept 100% hot Q4 to preserve max draft acceptance!)
    k_hot = max(1, min(num_experts, int(round(num_experts * args.hot_frac))))
    is_hot = np.zeros(total_slots, dtype=bool)
    for l in range(num_layers):
        base = l * num_experts
        if l >= num_layers - 1 and bool(xm.get("has_mtp", total_slots > 40 * num_experts)):
            # Last slot is the MTP head's expert layer: keep 100% Q4 for peak draft accept (D32: read from the
            # manifest, so a 48-layer model without MTP keeps its real last layer tiered like the others)
            is_hot[base:base + num_experts] = True
            continue
        layer_scores = scores[base:base + num_experts] if (base + num_experts <= len(scores)) else np.zeros(num_experts)
        top_idx = np.argsort(-layer_scores)[:k_hot]
        is_hot[base + top_idx] = True

    hot_count = int(is_hot.sum())
    cold_ids = [int(i) for i in range(total_slots) if not is_hot[i]]
    print(f"Hotness-Split plan: {total_slots} total experts ({num_layers} layers x {num_experts}): "
          f"{hot_count} HOT Q4 ({100*hot_count/total_slots:.1f}%), {len(cold_ids)} COLD Hadamard-128 Q2/Q3")

    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.name in ("experts.bin", "expert_index.bin", "manifest.json", ".packed.json"):
            continue
        if item.is_file():
            mode = clone_or_link(item, dst_dir / item.name)
            print(f"  linked {item.name:26s} ({mode})")

    # Stream output experts.bin + expert_index.bin cleanly layer-by-layer (low peak RAM!)
    src_mm = np.memmap(src_exp_path, dtype=np.uint8, mode="r")
    index_records = [(0, 0, 0)] * total_slots
    out_exp_path = dst_dir / "experts.bin"
    offset = 0

    # Compress cold experts in parallel layer chunks (4 layers = ~660 cold experts per batch -> ~750 MB RAM)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(src_exp_path), fields, expert_bytes),
    ) as pool, open(out_exp_path, "wb") as fout:
        for l_start in range(0, num_layers, 4):
            l_end = min(num_layers, l_start + 4)
            s_start = l_start * num_experts
            s_end = l_end * num_experts
            batch_cold = [s for s in range(s_start, s_end) if not is_hot[s]]
            # Split batch_cold across workers
            cold_map = {}
            if batch_cold:
                chunk_sz = max(1, (len(batch_cold) + args.workers * 2 - 1) // (args.workers * 2))
                chunks = [batch_cold[i:i + chunk_sz] for i in range(0, len(batch_cold), chunk_sz)]
                for res_list in pool.map(_compress_cold_batch, chunks):
                    for slot, data in res_list:
                        cold_map[slot] = data

            for s in range(s_start, s_end):
                if is_hot[s]:
                    raw = bytes(src_mm[s * expert_bytes:(s + 1) * expert_bytes])
                    fout.write(raw)
                    index_records[s] = (offset, expert_bytes, 0)
                    offset += expert_bytes
                else:
                    raw = cold_map[s]
                    fout.write(raw)
                    index_records[s] = (offset, COLD_BYTES, 1)
                    offset += COLD_BYTES
            print(f"  packed layers {l_start:2d}..{l_end - 1:2d} | written {offset / 1024**3:5.2f} GiB | elapsed {time.time() - t0:5.1f}s", flush=True)

    # Write expert_index.bin (16 bytes per slot: u64 offset, u32 nbytes, u32 fmt)
    idx_path = dst_dir / "expert_index.bin"
    with open(idx_path, "wb") as fi:
        for off, nb, fmt in index_records:
            fi.write(struct.pack("<QII", off, nb, fmt))

    # Update manifest.json with generalized cold-format metadata
    manifest["experts"]["index_file"] = "expert_index.bin"
    manifest["experts"]["cold_format"] = {
        "fmt_id": 1,
        "rotation": "hadamard128",
        "gate_up_bits": 2,
        "down_bits": 3,
        "group_size": 64,
        "expert_bytes": COLD_BYTES,
        "hot_frac": args.hot_frac,
        "hot_count": hot_count,
        "cold_count": len(cold_ids),
        "fields": [{"name": n, "offset": o, "nbytes": nb} for n, o, nb in COLD_FIELDS],
    }
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    orig_gb = src_exp_path.stat().st_size / 1024**3
    new_gb = offset / 1024**3
    print(f"\nDone in {time.time() - t0:.1f}s: experts.bin {orig_gb:.2f} GiB -> {new_gb:.2f} GiB "
          f"(saved {orig_gb - new_gb:.2f} GiB, cold miss reads -37.3%!)")


if __name__ == "__main__":
    main()
