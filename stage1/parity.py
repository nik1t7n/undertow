#!/usr/bin/env python3
"""Compare generated token ids of M5 runs (out/stage1) with the Studio reference (out/ref): same engine, same mode."""
import glob, os
def ids(f):
    for l in open(f):
        if l.startswith("GEN_IDS:"): return l.split()[1:]
    return None
rows = []
for f in sorted(glob.glob("out/stage1/*_*_chat_*.txt")):
    mode, kind, rest = os.path.basename(f).split("_", 2)
    p = rest[:-4]
    a, b = ids(f), ids(f"out/ref/{p}_{kind}.txt")
    if a is None or b is None:
        rows.append((mode, kind, p, "missing")); continue
    d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    rows.append((mode, kind, p, f"{len(a)}/{len(b)} identical" if d is None and len(a) == len(b) else f"first diff at {d}"))
for r in rows: print(*r)
