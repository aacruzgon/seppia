#!/usr/bin/env bash
# Night queue 4: repeated rounds (r1..r3) of the key configs for confidence, plus the drafting core sweep with PCIe fills.
N=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/tools/night.sh
D=(--drafter dflash2 --drafter-path ~/models/Qwen4-35B-A3B-DFlash2-radixark)
T=decode,prefill,agent
K=(--kv-host-budget 6gb)
for r in 1 2 3; do
  bash $N bench r$r-nd-base $T --drafter none "${K[@]}"
  bash $N bench r$r-nd-c1_5 $T --drafter none "${K[@]}" --cpu-experts 1-5
  bash $N bench r$r-nd-c1_5-f1 $T --drafter none "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 1
  bash $N bench r$r-mtp-base $T --drafter mtp "${K[@]}"
  bash $N bench r$r-mtp-c1_5-f2 $T --drafter mtp "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 2
  bash $N bench r$r-df2-base $T "${D[@]}" "${K[@]}"
  bash $N bench r$r-df2-c1_5-f3 $T "${D[@]}" "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 3
  bash $N bench r$r-df2-c1_5-f4 $T "${D[@]}" "${K[@]}" --cpu-experts 1-5 --cpu-expert-fills 4
  for c in 1-6 1-7 1-5,9-13; do
    bash $N bench r$r-mtp-c${c//[,-]/_}-f2 $T --drafter mtp "${K[@]}" --cpu-experts $c --cpu-expert-fills 2
    bash $N bench r$r-df2-c${c//[,-]/_}-f3 $T "${D[@]}" "${K[@]}" --cpu-experts $c --cpu-expert-fills 3
  done
  [[ $r == 1 ]] && bash $N ppl ppl-c1_5-f2 --cpu-experts 1-5 --cpu-expert-fills 2
done
echo "queue4 done $(date +%T)"
