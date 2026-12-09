#!/usr/bin/env python3
"""Per-tensor (resident) and per-layer (experts) sha1 of a q4mob bundle, to locate differences between two bundles.
usage: region_diff.py BUNDLE > out.json"""
import hashlib, json, sys
from pathlib import Path
b = Path(sys.argv[1]); m = json.loads((b / "manifest.json").read_text())
out = {}
with open(b / "resident.bin", "rb") as f:
    for k, r in m["resident"]["tensors"].items():
        f.seek(r["offset"]); out["R:" + k] = hashlib.sha1(f.read(r["nbytes"])).hexdigest()
E = m["experts"]; span = E["num_experts"] * E["expert_bytes"]
with open(b / "experts.bin", "rb") as f:
    for l in range(E["total_layer_slots"]):
        f.seek(l * span); out[f"E:{l}"] = hashlib.sha1(f.read(span)).hexdigest()
print(json.dumps(out, sort_keys=True))
