#!/bin/zsh
# Pack HF shards as they finish downloading (size reaches the expected size), deleting each after packing.
O=$HOME/spillway-data/qwen4-35b-a3b.q4mob
H=$HOME/spillway-data/hf/Qwen4-35B-A3B-oQ4e-mtp
typeset -A SZ
SZ=(2 5000135846 3 5014005763 4 5101663561 5 5133842457 6 5133842480 7 4831851600)
for i in 2 3 4 5 6 7; do
  f=$H/model-0000$i-of-00007.safetensors
  while [ "$(stat -f %z $f 2>/dev/null || echo 0)" != "${SZ[$i]}" ]; do sleep 10; done
  sleep 2
  uv run --no-project -q --with numpy python $HOME/Projects/spillway/tools/pack_incremental.py shard $O $f --delete
done
uv run --no-project -q --with numpy python $HOME/Projects/spillway/tools/pack_incremental.py status $O
