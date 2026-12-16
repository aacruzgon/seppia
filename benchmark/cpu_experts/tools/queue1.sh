#!/usr/bin/env bash
# Night queue 1: drafter smokes with the CPU path, then no-draft bench sweep and ppl.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=~/models/Qwen4-35B-A3B-DFlash2-radixark
SMOKE_LABEL=smoke-mtp-c15 bash $N smoke --drafter mtp --kv-host-budget 6gb --cpu-experts 1-5
SMOKE_LABEL=smoke-df2-c15 bash $N smoke --drafter dflash2 --drafter-path $D --kv-host-budget 6gb --cpu-experts 1-5
bash $N bench nd-base decode,prefill,agent --drafter none --kv-host-budget 6gb
for c in 1-5 1-6 1-7 1-5,9-13; do
  bash $N bench nd-c${c//[,-]/_} decode,prefill,agent --drafter none --kv-host-budget 6gb --cpu-experts $c
done
bash $N ppl ppl-base
bash $N ppl ppl-c1_5 --cpu-experts 1-5
echo "queue1 done $(date +%T)"
