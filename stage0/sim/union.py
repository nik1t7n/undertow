"""Stage 0: how many distinct experts a batch of consecutive tokens touches per layer.
Drives two decisions: speculative batch verify (T=2..4) and long-prompt prefill chunk size.
usage: python3 union.py SSD_GBPS trace.bin:prompt_len [...]
"""
import json, sys
import numpy as np

L, E, K, EXPERT_BYTES = 40, 256, 8, 1769472
REC = np.dtype([("layer", "u1"), ("T", "u1"), ("ids", "u1", 8), ("w", "<f4", 8)])


def load(path):
    r = np.fromfile(path, dtype=REC)
    n = len(r) // L
    return r["ids"][: n * L].reshape(n, L, K)


def union_per_layer(ids, T):
    n = ids.shape[0] // T
    if n == 0:
        return None
    x = ids[: n * T].reshape(n, T, L, K).transpose(0, 2, 1, 3).reshape(n, L, T * K)
    onehot = np.zeros((n, L, E), bool)
    np.put_along_axis(onehot, x.astype(np.int64), True, axis=2)
    return onehot.sum(2).mean()


ssd = float(sys.argv[1])
print(f"{'trace':12} {'T':>6} {'uniq/layer':>11} {'per tok':>8} {'GB/chunk':>9} {'IO tok/s':>9}")
for arg in sys.argv[2:]:
    path, plen = arg.split(":")
    ids = load(path)[: int(plen)]
    name = path.split("/")[-1].replace(".bin", "")
    for T in (1, 2, 4, 8, 64, 512, 1024, 2048, 4096, 8192):
        u = union_per_layer(ids, T)
        if u is None:
            continue
        gb = u * L * EXPERT_BYTES / 1e9
        print(f"{name:12} {T:6d} {u:11.1f} {u / T:8.2f} {gb:9.2f} {T / (gb / ssd):9.0f}")
