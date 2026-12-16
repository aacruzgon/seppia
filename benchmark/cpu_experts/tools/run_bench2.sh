#!/usr/bin/env bash
# v2 kernels (SIMD scale unpack, vector mins) vs v1 (KV1=1); avoid cpu 0; L3 prefetch by touching lines (hint 3).
set -u
cd "$(dirname "$0")"
B=./cpu_expert_bench
echo "# $(date) | load $(cut -d' ' -f1-3 /proc/loadavg) | CI jobs $(pgrep -c -f Runner.Worker) | strata engine running: $(pgrep -c -f q4_lite/engine)"
for v in v1 v2; do
  if [[ $v == v1 ]]; then export KV1=1; else unset KV1; fi
  for set in A C; do for nt in 1 2 4 8; do for mode in cold hot; do echo -n "$v "; $B layer 1-5 $set 2 $nt $mode 300 150 1.5; done; done; done
done
unset KV1
for cpus in 1-5 1-7 1-3; do for set in A C; do for m in 1 2 3; do
  for mode in cold hot; do echo -n "v2 "; $B layer $cpus $set $m 1 $mode 400 150 1.5; done
  echo -n "v2 touch-pf "; $B layer $cpus $set $m 1 pf 400 150 1.5 3
done; done; done
for gap in 60 100 200; do echo -n "v2 touch-pf "; $B layer 1-5 C 3 1 pf 400 $gap 1.5 3; done
