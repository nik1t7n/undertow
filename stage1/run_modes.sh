#!/bin/zsh
# Stage 1 acceptance on the real Qwen4 bundle on this Mac: three memory modes x {T=1, MTP} x three prompts.
# Modes: fixed 512 slots, fixed 1024 slots, live governor (cap 2048). Every run prints GEN_IDS for parity checks
# against the Studio reference (same engine, same mode) and a RESULT line with speed, IO, GPU, cache, swap, thermal.
cd ${0:A:h}/..
B=${BUNDLE:-$HOME/undertow-data/qwen4-35b-a3b.q4mob}
OUT=out/stage1
mkdir -p $OUT
N=${MAX_NEW:-128}
for mode in c512 c1024 gov; do
  for kind in t1 mtp; do
    for p in chat_en chat_ru chat_code; do
      args=(--prompt-file stage0/prompts/$p.txt --max-new $N)
      [ $kind = mtp ] && args+=(--mtp)
      case $mode in
        c512) args+=(--cache 512) ; env_gov=() ;;
        c1024) args+=(--cache 1024) ; env_gov=() ;;
        gov) args+=(--cache 2048) ; env_gov=(UNDERTOW_RAM_GOVERNOR=1) ;;
      esac
      env $env_gov ./out/undertow_cli $B $args > $OUT/${mode}_${kind}_${p}.txt 2>&1
      echo "$mode $kind $p $(grep -o 'decode=[0-9.]* tok/s.*' $OUT/${mode}_${kind}_${p}.txt | cut -c1-200)"
      echo "  pressure=$(sysctl -n kern.memorystatus_vm_pressure_level) $(sysctl -n vm.swapusage | grep -o "used = [0-9.]*M")"; sleep 5
    done
  done
done
