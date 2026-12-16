#!/usr/bin/env bash
# CPU-only microbenchmarks for the Seppia CPU expert path (Ryzen 7 5800X). Run under nice 10; no GPU.
set -u
cd "$(dirname "$0")"
B=./cpu_expert_bench
echo "# $(date) | $(uname -r) | load $(cut -d' ' -f1-3 /proc/loadavg) | CI jobs $(pgrep -c -f Runner.Worker) | governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) | strata engine running: $(pgrep -c -f q4_lite/engine)"
$B check | tail -1
if [[ ${SKIP_DS:-0} == 0 ]]; then
for c in 1 1-3 1-5 0-5 0-7; do $B dram $c 2048; done
$B sync 1,2,3,4,5
$B sync 1,9
fi
for set in A C; do
  for cpus in 1-5 0-5 0-7; do
    for m in 1 2 3; do
      for mode in cold hot pf; do $B layer $cpus $set $m 1 $mode 400 150 1.5; done
    done
  done
  for nt in 2 4 8; do for mode in cold hot; do $B layer 0-5 $set 2 $nt $mode 300 150 1.5; done; done
done
for h in 0 1 2 3; do $B layer 0-5 A 2 1 pf 400 150 1.5 $h; done
for gap in 0 50 400; do $B layer 0-5 A 2 1 cold 400 $gap 1.5; $B layer 0-5 A 2 1 pf 400 $gap 1.5; done
