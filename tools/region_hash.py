#!/usr/bin/env python3
"""Hash the bundle regions that are fully packed (per .packed.json) so a partial bundle can be checked
byte-for-byte against a reference bundle on another machine.
usage: region_hash.py regions BUNDLE > regions.json ;  region_hash.py hash BUNDLE regions.json"""
import hashlib, json, sys
from pathlib import Path
EF=("weight","scales","biases"); EP=("gate_proj","up_proj","down_proj")
def regions(b):
    m=json.loads((b/"manifest.json").read_text()); done=set(json.loads((b/".packed.json").read_text()))
    out=[]
    for k,r in m["resident"]["tensors"].items():
        if k in done: out.append(["resident.bin",r["offset"],r["nbytes"]])
    E=m["experts"]; L=[f"language_model.model.layers.{l}.mlp.switch_mlp" for l in range(E["num_layers"])]+(["mtp.layers.0.mlp.switch_mlp"] if E["has_mtp"] else [])
    span=E["num_experts"]*E["expert_bytes"]
    for i,p in enumerate(L):
        if all(f"{p}.{a}.{b}" in done for a in EP for b in EF): out.append(["experts.bin",i*span,span])
    P=m["ple"]; rps=P["rows"]//P["shards"]; pre="language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards."
    for sid in range(P["shards"]):
        if all(f"{pre}{sid}.{b}" in done for b in EF): out.append(["ple.bin",sid*rps*P["row_bytes"],rps*P["row_bytes"]])
    if all(f"language_model.model.embed_tokens.{b}" in done for b in EF): out.append(["embed.bin",0,m["embed"]["total_bytes"]])
    return out
def h(b,regs):
    acc={}
    for f,o,n in regs:
        with open(b/f,"rb") as fh:
            fh.seek(o); d=hashlib.sha1()
            left=n
            while left>0:
                c=fh.read(min(left,64<<20)); d.update(c); left-=len(c)
        acc.setdefault(f,hashlib.sha1()).update(d.digest())
    return {f:x.hexdigest() for f,x in acc.items()}
if sys.argv[1]=="regions": print(json.dumps(regions(Path(sys.argv[2]))))
else: print(json.dumps(h(Path(sys.argv[2]),json.loads(Path(sys.argv[3]).read_text())),sort_keys=True))
