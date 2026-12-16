#!/usr/bin/env bash
# Production kernels::cpu::Pool core scaling on cold experts: plain decode (window 1) and verify windows (4, 8 tokens).
cd "$(dirname "$0")"
echo "# $(date) | load $(cut -d' ' -f1-3 /proc/loadavg) | CI jobs $(pgrep -c -f Runner.Worker) | gpu lock: $(cat /tmp/debian-gpu.lock/owner 2>/dev/null)"
for cpus in 1-5 1-6 1-7 1-5,9-13; do
  for set in A C; do
    for m in 1 2 3; do ./pool_bench $cpus $set $m 1 1 300 150 1.5; done
    for cfg in "3 1 4" "6 1 4" "4 2 4" "4 1 8" "8 1 8" "6 2 8" "6 3 8" "10 2 8"; do set -- $cfg; ./pool_bench $cpus $set $1 $2 $3 200 150 1.5; done
  done
done
