"""uomni_requant_talker.py - rebuild a bundle's talker_resident slab with chosen tensors at 8 bits (D21).

The mlx-community 4-bit checkpoint quantizes every Talker matrix to 4 bits, including codec_head (the codec EOS
decision) and the codec embedding; on Russian answers the Talker then keeps vocalising after the text ends. This
script takes the original BF16 Talker tensors (mlx-community bf16 conversion, same tensor names) and re-quantizes the
selected ones with mx.quantize at 8 bits (MLX affine, group 64, the layout the engine's q8 kernels read), copying all
other tensors byte for byte. The new bundle links every other slab to the source bundle, so it costs only the slab.

Studio usage (mlx venv):
  python3 uomni_requant_talker.py SRC_BUNDLE OUT_BUNDLE BF16_TALKER.safetensors [--keep REGEX] [--bits 8]
REGEX selects talker_resident tensor names (without .weight) to requantize; default: every quantized one.
"""
import argparse, json, os, re, shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

ALIGN = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("bf16")
    ap.add_argument("--keep", default=".")
    ap.add_argument("--bits", type=int, default=8)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((src / "manifest.json").read_text())
    for f in src.iterdir():  # everything but the rebuilt slab and the manifest is shared with the source bundle
        if f.name not in ("manifest.json", "talker_resident.bin") and not (out / f.name).exists():
            os.symlink(f.resolve(), out / f.name)
    slab = man["slabs"]["talker_resident"]
    raw = np.memmap(src / slab["file"], dtype=np.uint8, mode="r")
    bf = mx.load(a.bf16)
    keep = re.compile(a.keep)
    names = sorted(slab["tensors"])
    quantized = {n[: -len(".scales")] for n in names if n.endswith(".scales")}
    pick = {q for q in quantized if keep.search(q)}
    entries, off, n8 = {}, 0, 0
    with open(out / "talker_resident.bin", "wb") as wf:
        def put(name, data: bytes, dtype, shape):
            nonlocal off
            pad = (-off) % ALIGN
            wf.write(b"\0" * pad); off += pad
            wf.write(data)
            entries[name] = {"offset": off, "nbytes": len(data), "dtype": dtype, "shape": list(shape)}
            off += len(data)
        for n in names:
            base = n.rsplit(".", 1)[0]
            if base in pick and (n.endswith(".scales") or n.endswith(".biases")):
                continue  # written with their weight (a Linear's own ".bias" is copied as is)
            if base in pick and n.endswith(".weight"):
                w = bf["talker." + n]
                qw, sc, bi = mx.quantize(w, group_size=64, bits=a.bits)
                mx.eval(qw, sc, bi)
                put(n, np.array(qw).tobytes(), "U32", qw.shape)
                put(base + ".scales", np.array(sc.view(mx.uint16)).tobytes(), "BF16", sc.shape)
                put(base + ".biases", np.array(bi.view(mx.uint16)).tobytes(), "BF16", bi.shape)
                n8 += 1
                continue
            e = slab["tensors"][n]
            put(n, raw[e["offset"]: e["offset"] + e["nbytes"]].tobytes(), e["dtype"], e["shape"])
    man["slabs"]["talker_resident"] = {"file": "talker_resident.bin", "nbytes": off, "tensors": entries}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"talker_resident: {n8} of {len(quantized)} quantized tensors at {a.bits} bits, {off / 2**20:.1f} MiB "
          f"(was {slab['nbytes'] / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
