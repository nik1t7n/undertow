#!/usr/bin/env python3
"""D33: expert hotness profile (UTP1 expert_profile.bin) from calibration routing dumps (UNDERTOW_MOE_DUMP).

Each dump file (one prompt / domain) gets equal weight: score = sum over files of (routings of the expert in the
file / tokens in the file). A profile saved from live traffic reflects whatever the machine happened to run; the
hot set of a bundle should follow a balanced mix of the languages and tasks it must serve.
usage: calib_profile.py --calib DIR --layers 41 --experts 256 --out expert_profile.bin
"""
import argparse
import struct
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--layers", type=int, required=True, help="total layer slots in experts.bin (incl. MTP)")
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    score = np.zeros(a.layers * a.experts, dtype=np.float64)
    files = sorted(Path(a.calib).glob("*.bin"))
    for f in files:
        raw = f.read_bytes()
        cnt = np.zeros_like(score)
        i, toks = 0, 0
        while i + 8 <= len(raw):
            l, k = struct.unpack_from("<ii", raw, i)
            ids = np.frombuffer(raw, dtype="<i4", count=k, offset=i + 8)
            i += 8 + 8 * k + 4 * a.hidden
            cnt[l * a.experts + ids] += 1
            toks += (l == 0)
        score += cnt / max(1, toks)
    score /= max(1, len(files))
    with open(a.out, "wb") as fo:
        fo.write(struct.pack("<4I", 0x55545031, len(score), len(files), 0))
        fo.write(score.astype(np.float32).tobytes())
    print(f"{len(files)} files -> {a.out}")


if __name__ == "__main__":
    main()
