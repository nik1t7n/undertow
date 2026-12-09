#!/usr/bin/env python3
"""Fetch only selected tensors of a remote safetensors shard with HTTP range requests into a sparse local file of
the shard's full size, so tools that read the shard by offset work unchanged. Used to patch a bundle with a few
updated tensors (e.g. a new MTP head) without downloading 15 GB of unchanged shards.
usage: fetch_tensors.py URL OUT_FILE PREFIX"""
import json, struct, sys, urllib.request
url, out, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
def get(a, b):
    r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(r) as f:
        d = f.read()
    assert len(d) == b - a, (a, b, len(d))
    return d
head8 = get(0, 8); hlen = struct.unpack("<Q", head8)[0]
hdr = json.loads(get(8, 8 + hlen)); base = 8 + hlen
end = max(v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__")
n = tot = 0
with open(out, "wb") as f:
    f.truncate(base + end); f.write(head8); f.write(get(8, 8 + hlen))
    for k, v in hdr.items():
        if k == "__metadata__" or not k.startswith(prefix): continue
        a, b = v["data_offsets"]; f.seek(base + a); f.write(get(base + a, base + b)); n += 1; tot += b - a
print(f"{out}: {n} tensors, {tot / 2**20:.1f} MiB")
