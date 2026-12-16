#!/usr/bin/env bash
# Night queue 5: PCIe fills that always leave one missed expert to the CPU (keep-1), two rounds.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=(--drafter dflash2 --drafter-path ~/models/Qwen4-35B-A3B-DFlash2-radixark)
T=decode,prefill,agent
K=(--kv-host-budget 6gb)
for r in 1 2; do
  bash $N bench k$r-nd-c1_5 $T --drafter none "${K[@]}" --cpu-experts 1-5
  bash $N bench k$r-nd-c1_5-f1 $T --drafter none "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 1
  bash $N bench k$r-nd-c1_5-f2 $T --drafter none "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 2
  bash $N bench k$r-mtp-c1_5-f2 $T --drafter mtp "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 2
  bash $N bench k$r-df2-c1_7-f3 $T "${D[@]}" "${K[@]}" --cpu-experts 1-7 --cpu-expert-fills 3
  bash $N bench k$r-df2-c1_7-f4 $T "${D[@]}" "${K[@]}" --cpu-experts 1-7 --cpu-expert-fills 4
done
echo "queue5 done $(date +%T)"
