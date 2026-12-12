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

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process (no oversubscription)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from cold_quant import fit_affine  # noqa: E402

# Precomputed normalized 128x128 Walsh-Hadamard matrix (symmetric orthogonal: H128^T == H128)
def _make_h128():
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return np.ascontiguousarray((H / np.sqrt(128.0)).astype(np.float32))

H128 = _make_h128()

# Cold expert layouts (D11 fmt 1, D33 fmt 2). Fields in the order the kernels expect: weight, scales, biases for
# gate, up, down. Q2 packs 16 values per uint32, Q3 packs 16 values per 3 x uint16 (48 bits); BF16 scale + bias per
# group of 64 input values. The payload is padded to a 4 KiB multiple (slot_off_4k addressing).
COLD_FORMATS = {
    "q2q3": {"fmt_id": 1, "gate_up_bits": 2, "down_bits": 3},  # D11: Q2 gate/up + Q3 down
    "q2q2": {"fmt_id": 2, "gate_up_bits": 2, "down_bits": 2},  # D33: Q2 everywhere (-11.8% bytes per miss)
}


def cold_layout(inter: int, hidden: int, gu_bits: int, dn_bits: int, gs: int = 64):
    fields, off = [], 0
    for name, out_d, in_d, bits in (("gate_proj", inter, hidden, gu_bits), ("up_proj", inter, hidden, gu_bits),
                                    ("down_proj", hidden, inter, dn_bits)):
        wb = out_d * in_d * bits // 8
        sb = out_d * (in_d // gs) * 2
        fields += [(name + ".weight", off, wb), (name + ".scales", off + wb, sb), (name + ".biases", off + wb + sb, sb)]
        off += wb + 2 * sb
    total = (off + 4095) // 4096 * 4096
    return fields, total


COLD_FIELDS, COLD_BYTES = cold_layout(512, 2048, 2, 3)  # set for the source model in main()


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


def quant_had128(fp: np.ndarray, bits: int, gs: int = 64, iters: int = 12, eff_bits: int = 0, eff_gs: int = 0):
    """Apply H128 rotation along input dim and affine-quantize to `bits` with BF16 scales/biases.
    iters > 0: MSE-optimal clip search + alternating least squares (tools/cold_quant.py, D33);
    iters == 0: plain min-max RTN (the original D11 packer)."""
    out_dim, in_dim = fp.shape
    rot = (fp.reshape(out_dim, in_dim // 128, 128) @ H128).reshape(out_dim, in_dim)
    eb = eff_bits or bits
    eg = eff_gs or gs
    q, sc_bf16, bi_bf16, _ = fit_affine(rot, eb, eg, iters=iters)
    if eg != gs:  # research emulation (--emulate-gs): one scale per eg weights, stored repeated per gs group
        sc_bf16 = np.repeat(sc_bf16, eg // gs, axis=1)
        bi_bf16 = np.repeat(bi_bf16, eg // gs, axis=1)
    packed = pack_q2_u32(q) if bits == 2 else pack_q3_u16(q)
    return packed, sc_bf16, bi_bf16


# Globals initialized per worker process
_SRC_PATH = None
_FIELDS = None
_EXPERT_BYTES = 0
_ITERS = 12
_EMU = (0, 0, 0)  # (gate/up effective bits, down effective bits, effective group size); 0 = the container's own
_CFG = None       # dict: inter, hidden, num_experts, gu_bits, dn_bits, cold_fields, cold_bytes, calib_dir, n0
_LAYER_CACHE = {}


def _init_worker(src_path: str, fields, expert_bytes: int, iters: int = 12, emu=(0, 0, 0), cfg=None):
    global _SRC_PATH, _FIELDS, _EXPERT_BYTES, _ITERS, _EMU, _CFG
    _SRC_PATH = src_path
    _FIELDS = fields
    _EXPERT_BYTES = expert_bytes
    _ITERS = iters
    _EMU = tuple(emu)
    _CFG = cfg


def _layer_calib(l):
    """Rotated MoE inputs, raw inputs, routed ids and the layer-mean Hessian of layer l (None if not calibrated)."""
    if not _CFG or not _CFG.get("calib_dir"):
        return None
    if l not in _LAYER_CACHE:
        f = Path(_CFG["calib_dir"]) / f"layer{l:03d}.npz"
        if not f.exists():
            _LAYER_CACHE[l] = None
        else:
            z = np.load(f)
            _LAYER_CACHE.clear()
            _LAYER_CACHE[l] = (z["xrot"], z["xraw"], z["ids"], z["hlayer"])
    return _LAYER_CACHE[l]


def _dequant_q4(mm, base, wi, out_d, in_d):
    w_off, w_len = _FIELDS[wi]
    s_off, s_len = _FIELDS[wi + 1]
    b_off, b_len = _FIELDS[wi + 2]
    w_q4 = unpack_q4_u8(mm[base + w_off:base + w_off + w_len], out_d, in_d).astype(np.float32)
    s_f32 = bf16_to_f32(np.frombuffer(mm[base + s_off:base + s_off + s_len], dtype=np.uint16).reshape(out_d, in_d // 64))
    b_f32 = bf16_to_f32(np.frombuffer(mm[base + b_off:base + b_off + b_len], dtype=np.uint16).reshape(out_d, in_d // 64))
    return (w_q4.reshape(out_d, in_d // 64, 64) * s_f32[:, :, None] + b_f32[:, :, None]).reshape(out_d, in_d)


def _pack(q, bits):
    return pack_q2_u32(q) if bits == 2 else pack_q3_u16(q)


def _compress_cold_batch(slot_ids):
    """Compress a batch of cold experts [slot_ids] -> list of (slot_id, bytes)."""
    from cold_gptq import gptq_affine, expert_hessians
    mm = np.memmap(_SRC_PATH, dtype=np.uint8, mode="r")
    inter, hidden, E = _CFG["inter"], _CFG["hidden"], _CFG["num_experts"]
    gu_bits, dn_bits = _CFG["gu_bits"], _CFG["dn_bits"]
    cfields, cbytes = _CFG["cold_fields"], _CFG["cold_bytes"]
    results = []
    for slot in slot_ids:
        base = slot * _EXPERT_BYTES
        wg = _dequant_q4(mm, base, 0, inter, hidden)
        wu = _dequant_q4(mm, base, 3, inter, hidden)
        wd = _dequant_q4(mm, base, 6, hidden, inter)
        rot = lambda w: (w.reshape(w.shape[0], w.shape[1] // 128, 128) @ H128).reshape(w.shape)
        cal = _layer_calib(slot // E)
        if cal is not None:  # activation-aware GPTQ (cold_gptq.py)
            xrot, xraw, ids, hlayer = cal
            H_gu, H_dn, _ = expert_hessians(xrot, xraw, ids, slot % E, hlayer, wg, wu, H128, _CFG["n0"])
            qgu, sgu, bgu, _ = gptq_affine(np.concatenate([rot(wg), rot(wu)], 0), H_gu, _EMU[0] or gu_bits)
            outs = [(qgu[:inter], sgu[:inter], bgu[:inter]), (qgu[inter:], sgu[inter:], bgu[inter:])]
            qd, sd, bd, _ = gptq_affine(rot(wd), H_dn, _EMU[1] or dn_bits)
            outs.append((qd, sd, bd))
        else:
            outs = []
            for w, bits, eb in ((wg, gu_bits, _EMU[0]), (wu, gu_bits, _EMU[0]), (wd, dn_bits, _EMU[1])):
                q, s16, b16, _ = fit_affine(rot(w), eb or bits, _EMU[2] or 64, iters=_ITERS)
                if (_EMU[2] or 64) != 64:
                    s16 = np.repeat(s16, _EMU[2] // 64, axis=1)
                    b16 = np.repeat(b16, _EMU[2] // 64, axis=1)
                outs.append((q, s16, b16))
        buf = bytearray(cbytes)
        for m, (q, s16, b16) in enumerate(outs):
            bits = dn_bits if m == 2 else gu_bits
            for k, arr in enumerate((_pack(q, bits), s16, b16)):
                _, dst_off, dst_len = cfields[3 * m + k]
                raw = np.ascontiguousarray(arr).tobytes()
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
    ap.add_argument("--hot-index", default="",
                    help="Take the hot/cold split from an existing expert_index.bin (fmt 0 = hot) instead of --profile")
    ap.add_argument("--profile", default="", help="expert_profile.bin (UTP1 format) for hotness ranking")
    ap.add_argument("--dst", required=True, help="Destination .q4mob bundle directory")
    ap.add_argument("--hot-frac", type=float, default=0.35, help="Fraction of hottest experts per layer kept at Q4")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    ap.add_argument("--cold-format", choices=sorted(COLD_FORMATS), default="q2q3",
                    help="q2q3: fmt 1 (Q2 gate/up + Q3 down, D11); q2q2: fmt 2 (Q2 everywhere, D33)")
    ap.add_argument("--gptq-calib", default="",
                    help="Directory with UNDERTOW_MOE_DUMP *.bin files of the reference model: activation-aware GPTQ "
                         "instead of the plain MSE fit (cold_gptq.py)")
    ap.add_argument("--gptq-n0", type=float, default=256.0,
                    help="Shrinkage: routed-token count at which an expert's own Hessian and the layer prior weigh equally")
    ap.add_argument("--emulate", default="0,0,0",
                    help="Research: GU_BITS,DOWN_BITS,GS quantize cold experts at these (lower) settings but store them in "
                         "the standard Q2/Q3 gs64 container, to measure the quality of a smaller format before building it")
    ap.add_argument("--cold-src", default="",
                    help="Copy cold payloads from another bundle with the same cold format (e.g. a --hot-frac 0 build) "
                         "instead of recomputing them: a new hot/cold split is then only an assembly")
    ap.add_argument("--quantizer", choices=["mse", "rtn"], default="mse",
                    help="mse: MSE-optimal affine fit (D33, same format, ~half the Q2 error); rtn: min-max (D11)")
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
    shapes = {f["name"]: f["shape"] for f in xm["fields"]}
    inter = int(shapes["gate_proj.weight"][0])
    hidden = int(shapes["down_proj.weight"][0])
    cf = COLD_FORMATS[args.cold_format]
    global COLD_FIELDS, COLD_BYTES
    COLD_FIELDS, COLD_BYTES = cold_layout(inter, hidden, cf["gate_up_bits"], cf["down_bits"])
    print(f"cold format {args.cold_format} (fmt {cf['fmt_id']}): {COLD_BYTES} B per expert ({COLD_BYTES / expert_bytes:.3f} of Q4)")
    calib_dir = ""
    if args.gptq_calib:
        # Turn the dump into one npz per layer (rotated + raw inputs, routed ids, layer-mean Hessian) for the workers.
        from cold_gptq import load_dump, rotate_rows
        dumps = sorted(Path(args.gptq_calib).glob("*.bin"))
        per = load_dump(dumps, hidden)
        calib_dir = str(dst_dir / ".calib")
        Path(calib_dir).mkdir(parents=True, exist_ok=True)
        for l, (X, ids) in per.items():
            xr = rotate_rows(X, H128)
            hl = (xr.astype(np.float64).T @ xr.astype(np.float64)) / len(xr)
            np.savez(Path(calib_dir) / f"layer{l:03d}.npz", xrot=xr, xraw=X, ids=ids, hlayer=hl)
        print(f"gptq calibration: {len(dumps)} dumps, {len(per)} layers, {len(next(iter(per.values()))[0])} tokens/layer")
    wcfg = {"inter": inter, "hidden": hidden, "num_experts": num_experts, "gu_bits": cf["gate_up_bits"],
            "dn_bits": cf["down_bits"], "cold_fields": COLD_FIELDS, "cold_bytes": COLD_BYTES,
            "calib_dir": calib_dir, "n0": args.gptq_n0}

    # Load UTP1 profile scores
    if not args.profile and not args.hot_index:
        raise SystemExit("need --profile or --hot-index")
    prof_raw = Path(args.profile).read_bytes() if args.profile else struct.pack("<4I", 0x55545031, 0, 0, 0)
    magic, num_keys, sessions, _ = struct.unpack("<4I", prof_raw[:16])
    assert magic == 0x55545031, f"Bad profile magic: {hex(magic)}"
    scores = np.frombuffer(prof_raw[16:16 + num_keys * 4], dtype=np.float32)

    # Decide hot vs cold per layer (MTP layer kept 100% hot Q4 to preserve max draft acceptance!)
    k_hot = max(1, min(num_experts, int(round(num_experts * args.hot_frac))))
    is_hot = np.zeros(total_slots, dtype=bool)
    for l in range(num_layers):
        base = l * num_experts
        has_mtp = bool(xm["has_mtp"]) if "has_mtp" in xm else (num_layers == 41 and num_experts == 256)
        if has_mtp and l == int(xm.get("mtp_layer_index", num_layers - 1)):
            # MTP head's expert layer: keep 100% Q4 for peak draft acceptance (48L models without MTP tier normally)
            is_hot[base:base + num_experts] = True
            continue
        layer_scores = scores[base:base + num_experts] if (base + num_experts <= len(scores)) else np.zeros(num_experts)
        top_idx = np.argsort(-layer_scores)[:k_hot]
        is_hot[base + top_idx] = True

    if args.hot_index:
        rec = np.frombuffer(Path(args.hot_index).read_bytes(), dtype=np.dtype([("off", "<u8"), ("nb", "<u4"), ("fmt", "<u4")]))
        assert len(rec) == total_slots, f"index has {len(rec)} entries, expected {total_slots}"
        is_hot = rec["fmt"] == 0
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

    if args.cold_src:
        cs = Path(args.cold_src)
        cold_rec = np.frombuffer((cs / "expert_index.bin").read_bytes(),
                                 dtype=np.dtype([("off", "<u8"), ("nb", "<u4"), ("fmt", "<u4")]))
        cold_rec = [(int(r["off"]), int(r["nb"]), int(r["fmt"])) for r in cold_rec]
        cold_mm = np.memmap(cs / "experts.bin", dtype=np.uint8, mode="r")

    # Stream output experts.bin + expert_index.bin cleanly layer-by-layer (low peak RAM!)
    src_mm = np.memmap(src_exp_path, dtype=np.uint8, mode="r")
    index_records = [(0, 0, 0)] * total_slots
    out_exp_path = dst_dir / "experts.bin"
    offset = 0

    # Compress cold experts in parallel layer chunks (4 layers = ~660 cold experts per batch -> ~750 MB RAM)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(src_exp_path), fields, expert_bytes, 12 if args.quantizer == "mse" else 0,
                  tuple(int(x) for x in args.emulate.split(",")), wcfg),
    ) as pool, open(out_exp_path, "wb") as fout:
        for l_start in range(0, num_layers, 4):
            l_end = min(num_layers, l_start + 4)
            s_start = l_start * num_experts
            s_end = l_end * num_experts
            batch_cold = [s for s in range(s_start, s_end) if not is_hot[s]]
            # Split batch_cold across workers
            cold_map = {}
            todo = batch_cold
            if batch_cold and args.cold_src:
                # Reuse cold payloads of the same format; slots that are hot in cold-src are quantized here.
                todo = []
                for s_ in batch_cold:
                    o_, n_, f_ = cold_rec[s_]
                    if f_ == cf["fmt_id"] and n_ == COLD_BYTES:
                        cold_map[s_] = bytes(cold_mm[o_:o_ + n_])
                    else:
                        todo.append(s_)
            if todo:
                chunk_sz = max(1, (len(todo) + args.workers * 2 - 1) // (args.workers * 2))
                chunks = [todo[i:i + chunk_sz] for i in range(0, len(todo), chunk_sz)]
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
                    index_records[s] = (offset, COLD_BYTES, cf["fmt_id"])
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
        "fmt_id": cf["fmt_id"],
        "rotation": "hadamard128",
        "gate_up_bits": cf["gate_up_bits"],
        "down_bits": cf["down_bits"],
        "group_size": 64,
        "quantizer": ("gptq" if args.gptq_calib else args.quantizer),
        "emulate": args.emulate,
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
          f"(saved {orig_gb - new_gb:.2f} GiB)")
    if calib_dir:
        import shutil
        shutil.rmtree(calib_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
