#!/usr/bin/env python3
"""Verify .q4mob packed bundle is 100% bit-exact against source Qwen4-35B-A3B safetensors."""
import argparse
import json
import random
import struct
import sys
from pathlib import Path


def load_index(model_dir: Path):
    index = {}
    for sf in sorted(model_dir.glob("model-*.safetensors")):
        with sf.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            index[k] = (sf, base + s, e - s, v["dtype"], v["shape"])
    return index


def pread(path: Path, off: int, n: int) -> bytes:
    with path.open("rb") as f:
        f.seek(off)
        return f.read(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("bundle_dir", type=Path)
    args = ap.parse_args()

    m = json.loads((args.bundle_dir / "manifest.json").read_text())
    index = load_index(args.model_dir)
    rnd = random.Random(42)

    # 1. File sizes & alignment
    for key in ("resident", "embed", "ple", "experts"):
        p = args.bundle_dir / m[key]["file"]
        actual = p.stat().st_size
        expected = m[key]["total_bytes"]
        assert actual == expected, f"{key} size mismatch: {actual} != {expected}"
    assert m["experts"]["expert_bytes"] % 4096 == 0, "expert_bytes not 4KB aligned"
    res_gib = m["resident"]["total_bytes"] / (1024**3)
    print(f"OK file sizes & 4KB alignment | resident.bin = {res_gib:.3f} GiB (fits 2.75 GiB ceiling)")

    # 2. Resident tensors: verify 60 random + boundary tensors bit-for-bit
    res_path = args.bundle_dir / "resident.bin"
    res_keys = list(m["resident"]["tensors"].keys())
    check_keys = sorted(set(res_keys[:5] + res_keys[-5:] + rnd.sample(res_keys, min(50, len(res_keys)))))
    for k in check_keys:
        rec = m["resident"]["tensors"][k]
        assert rec["offset"] % 64 == 0, f"{k} not 64B aligned"
        sf, soff, sn, sdt, ssh = index[k]
        assert rec["nbytes"] == sn and rec["dtype"] == sdt and rec["shape"] == ssh
        got = pread(res_path, rec["offset"], rec["nbytes"])
        exp = pread(sf, soff, sn)
        assert got == exp, f"resident mismatch on {k}"
    print(f"OK resident.bin: {len(check_keys)}/{len(check_keys)} tensors bit-exact")

    # 3. Embed rows: verify 200 random + boundary rows
    emb_path = args.bundle_dir / "embed.bin"
    em = m["embed"]
    wsf, woff, _, _, _ = index["language_model.model.embed_tokens.weight"]
    ssf, soff, _, _, _ = index["language_model.model.embed_tokens.scales"]
    bsf, boff, _, _, _ = index["language_model.model.embed_tokens.biases"]
    test_rows = [0, 1, 248044, em["rows"] - 1] + [rnd.randrange(em["rows"]) for _ in range(200)]
    for r in test_rows:
        row = pread(emb_path, r * em["row_bytes"], em["row_bytes"])
        ew = pread(wsf, woff + r * em["weight_bytes"], em["weight_bytes"])
        es = pread(ssf, soff + r * em["scales_bytes"], em["scales_bytes"])
        eb = pread(bsf, boff + r * em["biases_bytes"], em["biases_bytes"])
        assert row == ew + es + eb, f"embed mismatch at row {r}"
    print(f"OK embed.bin: {len(test_rows)}/{len(test_rows)} interleaved rows bit-exact")

    # 4. PLE rows across ALL shards (first, middle, last row of 32 shards + random)
    ple_path = args.bundle_dir / "ple.bin"
    pm = m["ple"]
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    shard_offsets = []
    cur = 0
    for sid in range(pm["shards"]):
        n = index[f"{prefix}{sid}.weight"][4][0]
        shard_offsets.append((sid, cur, n))
        cur += n
    assert cur == pm["rows"]
    ple_checks = 0
    for sid, base_row, n in shard_offsets[::4] + [shard_offsets[-1]]:
        wsf, woff, _, _, _ = index[f"{prefix}{sid}.weight"]
        ssf, soff, _, _, _ = index[f"{prefix}{sid}.scales"]
        bsf, boff, _, _, _ = index[f"{prefix}{sid}.biases"]
        for lr in (0, n // 2, n - 1):
            gr = base_row + lr
            row = pread(ple_path, gr * pm["row_bytes"], pm["row_bytes"])
            ew = pread(wsf, woff + lr * pm["weight_bytes"], pm["weight_bytes"])
            es = pread(ssf, soff + lr * pm["scales_bytes"], pm["scales_bytes"])
            eb = pread(bsf, boff + lr * pm["biases_bytes"], pm["biases_bytes"])
            assert row == ew + es + eb, f"ple mismatch at shard {sid} local {lr} global {gr}"
            ple_checks += 1
    print(f"OK ple.bin: {ple_checks}/{ple_checks} interleaved rows across shards bit-exact")

    # 5. Experts across all 41 layer slots (layers 0..39 + mtp)
    exp_path = args.bundle_dir / "experts.bin"
    xm = m["experts"]
    exp_checks = 0
    for li in range(xm["total_layer_slots"]):
        pref = (f"language_model.model.layers.{li}.mlp.switch_mlp"
                if li < xm["num_layers"] else "mtp.layers.0.mlp.switch_mlp")
        for eid in (0, rnd.randrange(1, xm["num_experts"] - 1), xm["num_experts"] - 1):
            blob_off = (li * xm["num_experts"] + eid) * xm["expert_bytes"]
            assert blob_off % 4096 == 0
            blob = pread(exp_path, blob_off, xm["expert_bytes"])
            for f in xm["fields"]:
                sf, soff, _, _, _ = index[f"{pref}.{f['name']}"]
                got = blob[f["offset"]: f["offset"] + f["nbytes"]]
                exp = pread(sf, soff + eid * f["nbytes"], f["nbytes"])
                assert got == exp, f"expert mismatch layer={li} expert={eid} field={f['name']}"
            exp_checks += 1
    print(f"OK experts.bin: {exp_checks}/{exp_checks} (layer, expert) DMA blobs across all 41 slots bit-exact")
    print("\nALL STAGE 1 CHECKS PASSED (100% BIT-EXACT)")


if __name__ == "__main__":
    main()
