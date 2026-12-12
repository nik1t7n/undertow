#!/usr/bin/env python3
"""D33: replay a routing trace (UNDERTOW_TRACE) through expert-cache policies under a fixed RAM budget.

Trace records: u8 layer, u8 T, T*top_k u8 expert ids, T*top_k f32 weights (one record per layer per forward).
Each expert has a size class from the bundle's expert_index.bin (fmt 0 = hot size, else cold size), so the
simulator reports hit rate and SSD MB per forward for a byte budget, not a slot count.

Policies:
  lfu      engine-like: frequency with periodic halving; a miss is admitted only if it beats the coldest resident
  quota    per-layer partition of the budget proportional to each layer's measured distinct-expert demand
           (entropy-style quota), LFU inside each layer
  static   the globally most frequent experts of the whole trace, frozen (clairvoyant static bound)
  belady   evict the expert whose next use is farthest (clairvoyant dynamic bound, with bypass)
"""
import argparse
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_trace(path, top_k=8):
    raw = Path(path).read_bytes()
    i, steps, cur, last_layer = 0, [], [], -1
    while i + 2 <= len(raw):
        layer, T = raw[i], raw[i + 1]
        i += 2
        ids = raw[i:i + T * top_k]
        i += T * top_k + 4 * T * top_k
        if layer <= last_layer and cur:
            steps.append(cur)
            cur = []
        last_layer = layer
        cur.append((layer, sorted(set(ids))))
    if cur:
        steps.append(cur)
    return steps


def sizes_from_index(index_path, n_keys, hot_b, cold_b):
    if not index_path:
        return np.full(n_keys, hot_b, dtype=np.int64)
    rec = np.frombuffer(Path(index_path).read_bytes(), dtype=np.dtype([("off", "<u8"), ("nb", "<u4"), ("fmt", "<u4")]))
    return np.asarray(rec["nb"][:n_keys], dtype=np.int64)


def run(steps, E, size, budget, policy, warm=0.25):
    keys_seq = [[l * E + e for (l, ids) in st for e in ids] for st in steps]
    flat = [k for st in keys_seq for k in st]
    nwarm = int(len(steps) * warm)
    resident = set()
    used = 0
    freq = defaultdict(float)
    hits = n = 0
    miss_bytes = 0
    if policy == "static":
        cnt = defaultdict(int)
        for k in flat:
            cnt[k] += 1
        for k, _ in sorted(cnt.items(), key=lambda kv: -kv[1]):
            if used + size[k] <= budget:
                resident.add(k)
                used += size[k]
    nxt_use = None
    if policy == "belady":
        pos = defaultdict(list)
        for i, k in enumerate(flat):
            pos[k].append(i)
        ptr = defaultdict(int)
    quota = None
    if policy == "quota":
        L = max(l for st in steps for (l, _) in st) + 1
        demand = np.zeros(L)
        for st in steps[:max(1, nwarm)]:
            for (l, ids) in st:
                demand[l] += len(ids)
        distinct = np.zeros(L)
        seen = [set() for _ in range(L)]
        for st in steps[:max(1, nwarm)]:
            for (l, ids) in st:
                seen[l].update(ids)
        distinct = np.array([len(s) for s in seen], dtype=float)
        w = distinct / distinct.sum()
        quota = (w * budget).astype(np.int64)
        used_l = defaultdict(int)
        res_l = defaultdict(set)
    gi = 0
    for si, st in enumerate(keys_seq):
        if si % 64 == 0 and policy in ("lfu", "quota"):
            for k in list(freq):
                freq[k] *= 0.5
        for k in st:
            freq[k] += 1
            if policy == "belady":
                ptr[k] += 1
            hit = k in resident
            if si >= nwarm:
                n += 1
                hits += hit
                if not hit:
                    miss_bytes += size[k]
            if hit or policy == "static":
                gi += 1
                continue
            if policy == "lfu":
                while used + size[k] > budget:
                    victim = min(resident, key=lambda r: freq[r])
                    if freq[victim] >= freq[k]:
                        break
                    resident.remove(victim)
                    used -= size[victim]
                if used + size[k] <= budget:
                    resident.add(k)
                    used += size[k]
            elif policy == "quota":
                l = k // E
                while used_l[l] + size[k] > quota[l] and res_l[l]:
                    victim = min(res_l[l], key=lambda r: freq[r])
                    if freq[victim] >= freq[k]:
                        break
                    res_l[l].remove(victim)
                    resident.remove(victim)
                    used_l[l] -= size[victim]
                if used_l[l] + size[k] <= quota[l]:
                    res_l[l].add(k)
                    resident.add(k)
                    used_l[l] += size[k]
            elif policy == "belady":
                def nu(r):
                    p = pos[r]
                    j = ptr[r]
                    return p[j] if j < len(p) else 1 << 60
                mynext = nu(k)
                while used + size[k] > budget:
                    victim = max(resident, key=nu)
                    if nu(victim) <= mynext:
                        break
                    resident.remove(victim)
                    used -= size[victim]
                if used + size[k] <= budget:
                    resident.add(k)
                    used += size[k]
            gi += 1
    nsteps = len(steps) - nwarm
    return 100.0 * hits / max(1, n), miss_bytes / max(1, nsteps) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="+")
    ap.add_argument("--index", default="", help="expert_index.bin for per-expert sizes")
    ap.add_argument("--budget-gib", type=float, default=1.476)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--policies", default="lfu,quota,static,belady")
    ap.add_argument("--profile", default="", help="expert_profile.bin: define the hot set as the top --hot-frac per layer")
    ap.add_argument("--hot-frac", type=float, default=-1.0)
    ap.add_argument("--cold-bytes", type=int, default=0, help="size of a compressed expert (overrides the index)")
    ap.add_argument("--hot-bytes", type=int, default=1769472)
    a = ap.parse_args()
    steps = []
    for t in a.trace:
        steps += load_trace(t)
    nk = 41 * a.experts
    size = sizes_from_index(a.index, nk, a.hot_bytes, 1114112)
    if a.profile and a.hot_frac >= 0:
        raw = Path(a.profile).read_bytes()
        sc = np.frombuffer(raw[16:16 + nk * 4], dtype=np.float32)
        kh = int(round(a.experts * a.hot_frac))
        size = np.full(nk, a.cold_bytes or 1114112, dtype=np.int64)
        for l in range(41):
            b = l * a.experts
            if l == 40:
                size[b:b + a.experts] = a.hot_bytes
                continue
            top = np.argsort(-sc[b:b + a.experts])[:kh]
            size[b + top] = a.hot_bytes
    elif a.cold_bytes:
        size = np.where(size == a.hot_bytes, size, a.cold_bytes)
    budget = int(a.budget_gib * 2**30)
    print(f"steps={len(steps)} budget={a.budget_gib} GiB")
    for p in a.policies.split(","):
        h, mb = run(steps, a.experts, size, budget, p)
        print(f"  {p:7s} hit={h:5.1f}%  miss={mb:7.1f} MB/forward")


if __name__ == "__main__":
    main()
