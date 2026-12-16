#!/usr/bin/env bash
# Night queue 3: CPU path plus synchronous PCIe fills of missed experts (--cpu-expert-fills N), cores 1-5.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=~/models/Qwen4-35B-A3B-DFlash2-radixark
for f in ${FILLS:-1 2 3}; do
  bash $N bench nd-c1_5-f$f decode,prefill,agent --drafter none --kv-host-budget 6gb --cpu-experts 1-5 --cpu-expert-fills $f
  bash $N bench mtp-c1_5-f$f decode,prefill,agent --drafter mtp --kv-host-budget 6gb --cpu-experts 1-5 --cpu-expert-fills $f
  bash $N bench df2-c1_5-f$f decode,prefill,agent --drafter dflash2 --drafter-path $D --kv-host-budget 6gb --cpu-experts 1-5 --cpu-expert-fills $f
done
echo "queue3 done $(date +%T)"
