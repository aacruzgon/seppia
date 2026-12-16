#!/usr/bin/env bash
# Night queue 2: drafting (MTP, DFlash2) with and without the CPU path, same core sweep.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=~/models/Qwen4-35B-A3B-DFlash2-radixark
bash $N bench nd-base-r2 decode,prefill,agent --drafter none --kv-host-budget 6gb
for dr in mtp df2; do
  if [[ $dr == mtp ]]; then F=(--drafter mtp); else F=(--drafter dflash2 --drafter-path $D); fi
  bash $N bench $dr-base decode,prefill,agent "${F[@]}" --kv-host-budget 6gb
  for c in 1-5 1-6 1-7 1-5,9-13; do
    bash $N bench $dr-c${c//[,-]/_} decode,prefill,agent "${F[@]}" --kv-host-budget 6gb --cpu-experts $c
  done
done
echo "queue2 done $(date +%T)"
