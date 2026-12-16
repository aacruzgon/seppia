#!/usr/bin/env bash
# Night queue 7 (commit 741fb8a, default 2 PCIe fills): confirmation rounds of the defaults, labels dN-*.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=(--drafter dflash2 --drafter-path ~/models/Qwen4-35B-A3B-DFlash2-radixark)
T=decode,prefill,agent
K=(--kv-host-budget 6gb)
for r in 1 2 3; do
  bash $N bench d$r-nd-c1_5 $T --drafter none "${K[@]}" --cpu-experts 1-5
  bash $N bench d$r-mtp-c1_5 $T --drafter mtp "${K[@]}" --cpu-experts 1-5
  bash $N bench d$r-df2-c1_5 $T "${D[@]}" "${K[@]}" --cpu-experts 1-5
  bash $N bench d$r-df2-c1_7-f3 $T "${D[@]}" "${K[@]}" --cpu-experts 1-7 --cpu-expert-fills 3
done
echo "queue7 done $(date +%T)"
