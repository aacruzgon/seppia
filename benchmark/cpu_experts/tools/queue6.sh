#!/usr/bin/env bash
# Night queue 6 (keep-1 build): fill counts 2-4 for every drafter, cores 1-5 and 1-7, two rounds.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=(--drafter dflash2 --drafter-path ~/models/Qwen4-35B-A3B-DFlash2-radixark)
T=decode,prefill,agent
K=(--kv-host-budget 6gb)
for r in 3 4; do
  for f in 3 4; do bash $N bench k$r-nd-c1_5-f$f $T --drafter none "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills $f; done
  bash $N bench k$r-nd-c1_7-f2 $T --drafter none "${K[@]}" --cpu-experts 1-7 --cpu-expert-fills 2
  for f in 3 4; do bash $N bench k$r-mtp-c1_5-f$f $T --drafter mtp "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills $f; done
  bash $N bench k$r-mtp-c1_7-f2 $T --drafter mtp "${K[@]}" --cpu-experts 1-7 --cpu-expert-fills 2
  for f in 2 3 4; do bash $N bench k$r-df2-c1_5-f$f $T "${D[@]}" "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills $f; done
done
echo "queue6 done $(date +%T)"
