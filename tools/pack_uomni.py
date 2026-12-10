#!/usr/bin/env python3
"""
pack_uomni.py - Bit-exact streaming bundle packer for Qwen3-Omni-30B-A3B (MLX 4-bit source) -> .uomni format.

Layout of <out_dir>/:
  manifest.json            - Architecture config + byte offsets/shapes/dtypes for every slab
  code2wav.bin             - 64B-aligned Code2Wav vocoder weights (~194 MiB, BF16 decoder + Q4 pre_transformer)
  aut.bin                  - 64B-aligned AuT Audio Encoder weights (~1.21 GiB, BF16; 351 visual tensors DROPPED)
  thinker_embed.bin        - Row-interleaved Q4 token embeddings (~163 MiB, 1 pread/token on NVMe)
  thinker_resident.bin     - 64B-aligned Thinker 48L dense attn/norms/routers + lm_head (~0.64 GiB)
  thinker_experts.bin      - 48 x 128 = 6,144 exact 4KB-aligned DMA blobs (each 648 x 4 KiB = 2.531 MiB -> 15.19 GiB)
  talker_resident.bin      - 64B-aligned Talker 20L dense/shared + 5L CodePredictor + projections (~0.35 GiB)
  talker_experts.bin       - 20 x 128 = 2,560 exact 4KB-aligned DMA blobs (each 162 x 4 KiB = 0.633 MiB -> 1.58 GiB)
  tokenizer.json / vocab.json / config.json copied alongside.

Supports partial packing (--only code2wav | aut | all) so individual phases can be built & verified immediately!
"""
import argparse, json, os, shutil, struct, time
from pathlib import Path

ALIGN_64 = 64
ALIGN_4K = 4096


def align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


class SafetensorsReader:
    """Zero-copy raw byte reader for multi-shard safetensors (no torch/mlx required!)."""
    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        self.weight_map = json.loads(idx_path.read_text())["weight_map"]
        self._headers = {}
        self._files = {}

    def _open_shard(self, shard: str):
        if shard not in self._headers:
            p = self.src_dir / shard
            f = open(p, "rb")
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            self._headers[shard] = (8 + hdr_len, hdr)
            self._files[shard] = f
        return self._files[shard], self._headers[shard]

    def has_shard_for(self, key: str) -> bool:
        sh = self.weight_map.get(key)
        return sh is not None and (self.src_dir / sh).exists()

    def meta(self, key: str):
        sh = self.weight_map[key]
        _, (data_start, hdr) = self._open_shard(sh)
        info = hdr[key]
        return info["dtype"], info["shape"], info["data_offsets"][1] - info["data_offsets"][0]

    def read_bytes(self, key: str) -> bytes:
        sh = self.weight_map[key]
        f, (data_start, hdr) = self._open_shard(sh)
        info = hdr[key]
        s, e = info["data_offsets"]
        f.seek(data_start + s)
        buf = f.read(e - s)
        assert len(buf) == e - s
        return buf

    def read_slice_bytes(self, key: str, row_idx: int) -> bytes:
        """Read single slice [row_idx, ...] from stacked [num_experts, ...] tensor without loading whole shard."""
        sh = self.weight_map[key]
        f, (data_start, hdr) = self._open_shard(sh)
        info = hdr[key]
        s, e = info["data_offsets"]
        shape = info["shape"]
        total_bytes = e - s
        slice_bytes = total_bytes // shape[0]
        assert slice_bytes * shape[0] == total_bytes
        f.seek(data_start + s + row_idx * slice_bytes)
        buf = f.read(slice_bytes)
        assert len(buf) == slice_bytes
        return buf

    def close(self):
        for f in self._files.values():
            f.close()


def write_slab(reader: SafetensorsReader, keys: list, out_path: Path, strip_prefix: str = ""):
    entries = {}
    t0 = time.time()
    with open(out_path, "wb") as wf:
        off = 0
        for k in sorted(keys):
            dt, shape, nbytes = reader.meta(k)
            pad = align_up(off, ALIGN_64) - off
            if pad:
                wf.write(b"\x00" * pad)
                off += pad
            raw = reader.read_bytes(k)
            assert len(raw) == nbytes
            wf.write(raw)
            short_k = k[len(strip_prefix):] if strip_prefix and k.startswith(strip_prefix) else k
            entries[short_k] = {"offset": off, "nbytes": nbytes, "dtype": dt, "shape": shape}
            off += nbytes
    dt_s = time.time() - t0
    print(f"[PACK] {out_path.name:22s}: {len(entries):4d} tensors | {off/1024**2:8.2f} MiB in {dt_s:.2f}s")
    return entries, off


def pack_moe_experts(reader: SafetensorsReader, prefix_tpl: str, num_layers: int, num_experts: int, out_path: Path):
    """
    Pack stacked switch_mlp experts into contiguous 4KB-aligned per-expert DMA blobs:
      [gate_proj.weight | gate_proj.scales | gate_proj.biases |
       up_proj.weight   | up_proj.scales   | up_proj.biases   |
       down_proj.weight | down_proj.scales | down_proj.biases]
    """
    t0 = time.time()
    parts = [
        ("gate_proj.weight",), ("gate_proj.scales",), ("gate_proj.biases",),
        ("up_proj.weight",),   ("up_proj.scales",),   ("up_proj.biases",),
        ("down_proj.weight",), ("down_proj.scales",), ("down_proj.biases",),
    ]
    # Compute exact intra-blob layout from layer 0
    sub_layout = {}
    blob_off = 0
    for (p,) in parts:
        k0 = f"{prefix_tpl.format(0)}.{p}"
        dt, shape, nbytes = reader.meta(k0)
        assert shape[0] == num_experts
        sl_bytes = nbytes // num_experts
        sub_layout[p] = {"offset": blob_off, "nbytes": sl_bytes, "dtype": dt, "shape": shape[1:]}
        blob_off += sl_bytes
    blob_stride = align_up(blob_off, ALIGN_4K)
    pad_bytes = blob_stride - blob_off
    print(f"[EXPERTS] {out_path.name}: {num_layers}L x {num_experts}E | raw={blob_off:,} B -> stride={blob_stride:,} B (pad={pad_bytes} B)")

    with open(out_path, "wb") as wf:
        for l in range(num_layers):
            # Read full layer tensors once (much faster sequential shard IO!)
            layer_bufs = []
            for (p,) in parts:
                k = f"{prefix_tpl.format(l)}.{p}"
                raw = reader.read_bytes(k)
                sl = sub_layout[p]["nbytes"]
                layer_bufs.append((memoryview(raw), sl))
            for e in range(num_experts):
                for mv, sl in layer_bufs:
                    wf.write(mv[e * sl : (e + 1) * sl])
                if pad_bytes:
                    wf.write(b"\x00" * pad_bytes)
    total_bytes = num_layers * num_experts * blob_stride
    print(f"[PACK] {out_path.name:22s}: {num_layers*num_experts:5d} blobs | {total_bytes/1024**3:7.3f} GiB in {time.time()-t0:.2f}s")
    return {"num_layers": num_layers, "num_experts": num_experts, "blob_stride": blob_stride, "blob_raw": blob_off, "layout": sub_layout}


def pack_interleaved_embed(reader: SafetensorsReader, key_base: str, out_path: Path):
    """Interleave [weight_row | scales_row | biases_row] per vocab row -> 1 single pread() per token!"""
    t0 = time.time()
    w = memoryview(reader.read_bytes(f"{key_base}.weight"))
    s = memoryview(reader.read_bytes(f"{key_base}.scales"))
    b = memoryview(reader.read_bytes(f"{key_base}.biases"))
    _, w_shape, w_nb = reader.meta(f"{key_base}.weight")
    _, s_shape, s_nb = reader.meta(f"{key_base}.scales")
    _, b_shape, b_nb = reader.meta(f"{key_base}.biases")
    vocab = w_shape[0]
    wr, sr, br = w_nb // vocab, s_nb // vocab, b_nb // vocab
    row_stride = wr + sr + br
    with open(out_path, "wb") as wf:
        for i in range(vocab):
            wf.write(w[i * wr : (i + 1) * wr])
            wf.write(s[i * sr : (i + 1) * sr])
            wf.write(b[i * br : (i + 1) * br])
    print(f"[PACK] {out_path.name:22s}: {vocab} rows x {row_stride} B | {(vocab*row_stride)/1024**2:.2f} MiB in {time.time()-t0:.2f}s")
    return {"vocab_size": vocab, "row_stride": row_stride, "w_bytes": wr, "s_bytes": sr, "b_bytes": br, "w_shape": w_shape, "s_shape": s_shape}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", choices=["all", "code2wav", "aut", "thinker", "talker"], default="all")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.src_dir / "config.json").read_text())
    reader = SafetensorsReader(args.src_dir)
    all_keys = list(reader.weight_map.keys())

    manifest_path = args.out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"format": "uomni-v1", "config": cfg, "slabs": {}}

    # Copy tokenizer/config files
    for fname in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "chat_template.json"):
        sp = args.src_dir / fname
        if sp.exists() and not (args.out_dir / fname).exists():
            shutil.copy2(sp, args.out_dir / fname)

    if args.only in ("all", "code2wav"):
        c2w_keys = [k for k in all_keys if k.startswith("code2wav.")]
        entries, nbytes = write_slab(reader, c2w_keys, args.out_dir / "code2wav.bin", strip_prefix="code2wav.")
        manifest["slabs"]["code2wav"] = {"file": "code2wav.bin", "nbytes": nbytes, "tensors": entries}

    if args.only in ("all", "aut"):
        aut_keys = [k for k in all_keys if k.startswith("thinker.audio_tower.")]
        entries, nbytes = write_slab(reader, aut_keys, args.out_dir / "aut.bin", strip_prefix="thinker.audio_tower.")
        manifest["slabs"]["aut"] = {"file": "aut.bin", "nbytes": nbytes, "tensors": entries}

    if args.only in ("all", "thinker"):
        # Embed interleaved on NVMe
        emb_meta = pack_interleaved_embed(reader, "thinker.language_model.model.embed_tokens", args.out_dir / "thinker_embed.bin")
        manifest["slabs"]["thinker_embed"] = {"file": "thinker_embed.bin", **emb_meta}
        # Experts 4KB DMA blobs
        tcfg = cfg["thinker_config"]["text_config"]
        exp_meta = pack_moe_experts(
            reader, "thinker.language_model.model.layers.{}.mlp.switch_mlp",
            tcfg["num_hidden_layers"], tcfg["num_experts"], args.out_dir / "thinker_experts.bin"
        )
        manifest["slabs"]["thinker_experts"] = {"file": "thinker_experts.bin", **exp_meta}
        # Resident dense + lm_head
        res_keys = [
            k for k in all_keys
            if k.startswith("thinker.language_model.")
            and ".mlp.switch_mlp." not in k
            and not k.startswith("thinker.language_model.model.embed_tokens.")
        ]
        entries, nbytes = write_slab(reader, res_keys, args.out_dir / "thinker_resident.bin", strip_prefix="thinker.language_model.")
        manifest["slabs"]["thinker_resident"] = {"file": "thinker_resident.bin", "nbytes": nbytes, "tensors": entries}

    if args.only in ("all", "talker"):
        tkcfg = cfg["talker_config"]["text_config"]
        exp_meta = pack_moe_experts(
            reader, "talker.model.layers.{}.mlp.switch_mlp",
            tkcfg["num_hidden_layers"], tkcfg["num_experts"], args.out_dir / "talker_experts.bin"
        )
        manifest["slabs"]["talker_experts"] = {"file": "talker_experts.bin", **exp_meta}
        res_keys = [
            k for k in all_keys
            if k.startswith("talker.") and ".mlp.switch_mlp." not in k
        ]
        entries, nbytes = write_slab(reader, res_keys, args.out_dir / "talker_resident.bin", strip_prefix="talker.")
        manifest["slabs"]["talker_resident"] = {"file": "talker_resident.bin", "nbytes": nbytes, "tensors": entries}

    manifest_path.write_text(json.dumps(manifest, indent=2))
    reader.close()
    print(f"Manifest written: {manifest_path}")


if __name__ == "__main__":
    main()
