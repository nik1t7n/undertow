#!/usr/bin/env python3
"""Pack safetensors shards into a q4mob bundle one shard at a time, writing every tensor straight to its final
offset, so a laptop with little free disk never holds the full source and the full bundle at once.

Why: on the 16 GiB M5 the source (35 GB) plus the bundle (32 GB) did not fit next to everything else; packing as
shards arrive keeps the peak near bundle size + one shard, and overlaps packing with the download.

The target layout comes from an existing manifest.json (produced by tools/pack_q4mob.py for the same model
revision), so the result is byte-identical to the bundle the full packer makes; verify with --hash.

usage:
  pack_incremental.py init   MANIFEST OUT_DIR            create sparse output files of final size + copy manifest
  pack_incremental.py shard  OUT_DIR SHARD [--delete] [--only=PREFIX]  write tensors of one shard (optionally only
                                                         names starting with PREFIX), record progress
  pack_incremental.py status OUT_DIR                     which tensors are still missing
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
EXPERT_FIELDS = ("weight", "scales", "biases")
PLE_PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
EMBED_PREFIX = "language_model.model.embed_tokens."


def header(path: Path):
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    return {k: (base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"])
            for k, v in hdr.items() if k != "__metadata__"}


def expected_tensors(m):
    names = set(m["resident"]["tensors"])
    names |= {EMBED_PREFIX + f for f in EXPERT_FIELDS}
    names |= {f"{PLE_PREFIX}{s}.{f}" for s in range(m["ple"]["shards"]) for f in EXPERT_FIELDS}
    layers = [f"language_model.model.layers.{l}.mlp.switch_mlp" for l in range(m["experts"]["num_layers"])]
    if m["experts"]["has_mtp"]:
        layers.append("mtp.layers.0.mlp.switch_mlp")
    names |= {f"{p}.{proj}.{f}" for p in layers for proj in EXPERT_PROJS for f in EXPERT_FIELDS}
    return names, layers


def cmd_init(manifest: Path, out: Path):
    m = json.loads(manifest.read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(m, indent=2))
    for part in ("resident", "embed", "ple", "experts"):
        with (out / m[part]["file"]).open("ab") as f:
            f.truncate(m[part]["total_bytes"])
    (out / ".packed.json").write_text("[]")
    print("init ok", {p: m[p]["total_bytes"] for p in ("resident", "embed", "ple", "experts")})


def cmd_shard(out: Path, shard: Path, delete: bool, only: str = ""):
    m = json.loads((out / "manifest.json").read_text())
    names, layers = expected_tensors(m)
    done = set(json.loads((out / ".packed.json").read_text()))
    hdr = header(shard)
    E = m["experts"]
    fields = {f["name"]: f for f in E["fields"]}
    emb_cols = {"weight": 0, "scales": m["embed"]["weight_bytes"], "biases": m["embed"]["weight_bytes"] + m["embed"]["scales_bytes"]}
    ple_cols = {"weight": 0, "scales": m["ple"]["weight_bytes"], "biases": m["ple"]["weight_bytes"] + m["ple"]["scales_bytes"]}
    ple_rows_per_shard = m["ple"]["rows"] // m["ple"]["shards"]
    files = {p: np.memmap(out / m[p]["file"], dtype=np.uint8, mode="r+") for p in ("resident", "embed", "ple", "experts")}
    emb = files["embed"].reshape(m["embed"]["rows"], m["embed"]["row_bytes"])
    ple = files["ple"].reshape(m["ple"]["rows"], m["ple"]["row_bytes"])
    exp = files["experts"].reshape(E["total_layer_slots"] * E["num_experts"], E["expert_bytes"])
    n = 0
    with shard.open("rb") as f:
        for name, (off, nbytes, shape) in hdr.items():
            if name not in names or not name.startswith(only):
                continue  # vision tower etc. (text-only bundle)
            f.seek(off)
            raw = np.frombuffer(f.read(nbytes), dtype=np.uint8)
            if name in m["resident"]["tensors"]:
                r = m["resident"]["tensors"][name]
                assert r["nbytes"] == nbytes, name
                files["resident"][r["offset"]:r["offset"] + nbytes] = raw
            elif name.startswith(EMBED_PREFIX):
                fld = name.rsplit(".", 1)[1]
                a = raw.reshape(m["embed"]["rows"], -1)
                emb[:, emb_cols[fld]:emb_cols[fld] + a.shape[1]] = a
            elif name.startswith(PLE_PREFIX):
                sid, fld = name[len(PLE_PREFIX):].split(".")
                a = raw.reshape(shape[0], -1)
                assert shape[0] == ple_rows_per_shard, (name, shape)
                r0 = int(sid) * ple_rows_per_shard
                ple[r0:r0 + shape[0], ple_cols[fld]:ple_cols[fld] + a.shape[1]] = a
            else:
                pref, proj, fld = name.rsplit(".", 2)
                li = layers.index(pref)
                fd = fields[f"{proj}.{fld}"]
                a = raw.reshape(E["num_experts"], -1)
                assert a.shape[1] == fd["nbytes"], name
                exp[li * E["num_experts"]:(li + 1) * E["num_experts"], fd["offset"]:fd["offset"] + fd["nbytes"]] = a
            done.add(name)
            n += 1
    for mm in files.values():
        mm.flush()
    (out / ".packed.json").write_text(json.dumps(sorted(done)))
    print(f"{shard.name}: {n} tensors written, {len(done)}/{len(names)} total")
    if delete:
        os.remove(shard)
        print(f"deleted {shard}")


def cmd_status(out: Path):
    m = json.loads((out / "manifest.json").read_text())
    names, _ = expected_tensors(m)
    done = set(json.loads((out / ".packed.json").read_text()))
    missing = sorted(names - done)
    print(f"{len(done)}/{len(names)} packed, {len(missing)} missing")
    for k in missing[:10]:
        print("  missing", k)
    return 0 if not missing else 1


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "init":
        cmd_init(Path(sys.argv[2]), Path(sys.argv[3]))
    elif c == "shard":
        only = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), "")
        cmd_shard(Path(sys.argv[2]), Path(sys.argv[3]), "--delete" in sys.argv, only)
    elif c == "status":
        sys.exit(cmd_status(Path(sys.argv[2])))
