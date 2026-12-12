#!/usr/bin/env python3
"""D33 quick physics: relative weight error of cold-expert quantizers on a sample of real experts.

Reads Q4 experts from a .q4mob bundle (the dequantized Q4 weights are the reference), rotates by H128 and
compares min-max affine RTN (what repack_experts.py did) with an MSE-optimal affine fit, at several bit widths and
group sizes. Prints relative Frobenius error ||W - Wq||^2 / ||W||^2 per matrix kind.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repack_experts import H128, unpack_q4_u8, bf16_to_f32  # noqa: E402
from cold_quant import fit_affine  # noqa: E402


def load_fp(mm, base, fields, wi, out_d, in_d):
    w_off, w_len = fields[wi]
    s_off, s_len = fields[wi + 1]
    b_off, b_len = fields[wi + 2]
    q = unpack_q4_u8(mm[base + w_off:base + w_off + w_len], out_d, in_d).astype(np.float32)
    s = bf16_to_f32(np.frombuffer(mm[base + s_off:base + s_off + s_len], dtype=np.uint16).reshape(out_d, in_d // 64))
    b = bf16_to_f32(np.frombuffer(mm[base + b_off:base + b_off + b_len], dtype=np.uint16).reshape(out_d, in_d // 64))
    return (q.reshape(out_d, in_d // 64, 64) * s[:, :, None] + b[:, :, None]).reshape(out_d, in_d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=24)
    args = ap.parse_args()
    man = json.loads((Path(args.src) / "manifest.json").read_text())
    xm = man["experts"]
    eb = int(xm["expert_bytes"])
    fields = [(int(f["offset"]), int(f["nbytes"])) for f in xm["fields"]]
    mm = np.memmap(Path(args.src) / "experts.bin", dtype=np.uint8, mode="r")
    rng = np.random.default_rng(0)
    slots = rng.choice(40 * 256, size=args.n, replace=False)
    kinds = {"gate": (0, 512, 2048), "up": (3, 512, 2048), "down": (6, 2048, 512)}
    configs = [("rtn", 2, 64), ("opt", 2, 64), ("opt", 2, 128), ("rtn", 3, 64), ("opt", 3, 64), ("opt", 3, 128)]
    acc = {(k, c): [] for k in kinds for c in configs}
    for slot in slots:
        base = int(slot) * eb
        for k, (wi, od, idim) in kinds.items():
            fp = load_fp(mm, base, fields, wi, od, idim)
            rot = (fp.reshape(od, idim // 128, 128) @ H128).reshape(od, idim)
            den = float((rot ** 2).sum())
            for c in configs:
                mode, bits, gs = c
                deq = fit_affine(rot, bits, gs, iters=0 if mode == "rtn" else 12)[3]
                acc[(k, c)].append(float(((rot - deq) ** 2).sum()) / den)
    for k in kinds:
        print(k, "  ".join(f"{m}-Q{b}g{g}={np.mean(acc[(k, (m, b, g))]):.4f}" for m, b, g in configs))


if __name__ == "__main__":
    main()
