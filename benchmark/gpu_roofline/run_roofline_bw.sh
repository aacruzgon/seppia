#!/usr/bin/env bash
# Build and run the RTX 3070 achievable bandwidth roofline & CUDA device property query.
# Takes /tmp/debian-gpu.lock, enforces disk/time/empty-GPU guards, bounds runtime to 23:40,
# samples P2 clocks during the run, and writes timestamped artifacts under
# /home/acruzgon/.claude/rex-agent/share/gpu-roofline/runs/roofline_bw/.
set -euo pipefail

ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/roofline_bw.cu"
NVCC="${NVCC:-/usr/local/cuda-13.1/bin/nvcc}"
OUT_DIR="${OUT_DIR:-/home/acruzgon/.claude/rex-agent/share/gpu-roofline/runs/roofline_bw}"
LOCK_DIR="/tmp/debian-gpu.lock"
TAG="${TAG:-roofline-bw}"
TRIALS="${TRIALS:-9}"

# Cutoff check: refuse to start past 23:35 local time (rule: never run past 23:40)
NOW_HHMM="$(date +%H%M)"
if (( 10#${NOW_HHMM} >= 2335 )); then
  echo "error: refusing to start at ${NOW_HHMM} (past 23:35 cutoff for 23:40 hard stop)" >&2
  exit 1
fi

left() {
  local cap="$1"
  local now target l
  now="$(date +%s)"
  target="$(date -d 'today 23:40' +%s)"
  l=$(( target - now ))
  (( l > cap )) && l="${cap}"
  (( l < 30 )) && l=30
  echo "${l}"
}

gpu_apps() {
  local o
  o="$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>&1)" || {
    echo "nvidia-smi-failed"
    return 0
  }
  tr -d '[:space:]' <<< "${o}"
}

release_lock_if_ours() {
  local owner
  owner="$(cat "${LOCK_DIR}/owner" 2>/dev/null || true)"
  if [[ "${owner}" == "gpu-roofline $$ "* ]]; then
    rm -rf "${LOCK_DIR}"
    LOCK_HELD=0
  else
    echo "warning: ${LOCK_DIR}/owner is no longer ours (${owner:-missing}); leaving lock untouched" >&2
    LOCK_HELD=0
  fi
}

# Disk floor check: keep / above 50 GB free
AVAIL_GB="$(df -BG --output=avail / | tail -1 | tr -dc '0-9')"
if [[ -z "${AVAIL_GB}" ]] || (( AVAIL_GB < 50 )); then
  echo "error: only ${AVAIL_GB:-?} GB free on / (need >= 50 GB)" >&2
  exit 1
fi

[[ -f "${SRC}" ]] || { echo "error: source not found: ${SRC}" >&2; exit 1; }
[[ -x "${NVCC}" ]] || { echo "error: nvcc not found at ${NVCC}" >&2; exit 1; }

LOCK_HELD=0
SMON_PID=""
BENCH_PID=""

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "${SMON_PID}" ]] && kill -0 "${SMON_PID}" 2>/dev/null; then
    kill -TERM "${SMON_PID}" 2>/dev/null || true
    wait "${SMON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${BENCH_PID}" ]] && kill -0 "${BENCH_PID}" 2>/dev/null; then
    kill -TERM -- -"${BENCH_PID}" 2>/dev/null || kill -TERM "${BENCH_PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${BENCH_PID}" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "${BENCH_PID}" 2>/dev/null; then
      kill -KILL -- -"${BENCH_PID}" 2>/dev/null || kill -KILL "${BENCH_PID}" 2>/dev/null || true
    fi
    wait "${BENCH_PID}" 2>/dev/null || true
  fi
  if (( LOCK_HELD == 1 )); then
    local apps=""
    for _ in $(seq 1 30); do
      apps="$(gpu_apps)"
      [[ -z "${apps}" ]] && break
      sleep 1
    done
    apps="$(gpu_apps)"
    if [[ -z "${apps}" ]]; then
      release_lock_if_ours
    else
      echo "warning: GPU compute apps still present or nvidia-smi failed (${apps}); keeping ${LOCK_DIR}" >&2
      LOCK_HELD=0
    fi
  fi
  exit "${rc}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Acquire GPU lock atomically; never touch someone else's lock
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "error: GPU lock busy: $(cat "${LOCK_DIR}/owner" 2>/dev/null || echo 'unknown')" >&2
  exit 1
fi
LOCK_HELD=1
printf 'gpu-roofline %s %s %s\n' "$$" "$(date)" "${TAG}" > "${LOCK_DIR}/owner"

# Verify GPU is empty before building or running
APPS="$(gpu_apps)"
if [[ -n "${APPS}" ]]; then
  echo "error: GPU already has compute apps or nvidia-smi failed (${APPS}); aborting" >&2
  release_lock_if_ours
  exit 1
fi

mkdir -p "${OUT_DIR}"
STAMP="$(date +%Y%m%d-%H%M%S)"
BIN="${OUT_DIR}/roofline_bw-${STAMP}.bin"

echo "==> Capturing baseline nvidia-smi -q"
timeout 30 nvidia-smi -q > "${OUT_DIR}/nvidia-smi-q-${STAMP}.before.txt"

echo "==> Building ${SRC} -> ${BIN}"
timeout "$(left 300)" "${NVCC}" -O3 -arch=sm_86 -std=c++20 -o "${BIN}" "${SRC}"

echo "==> Starting 1 Hz clock/power monitor"
nvidia-smi --query-gpu=timestamp,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv -l 1 > "${OUT_DIR}/clocks-${STAMP}.csv" 2>&1 &
SMON_PID=$!

echo "==> Running roofline_bw (trials=${TRIALS}, timeout=$(left 900)s)"
setsid timeout -k 15 "$(left 900)" "${BIN}" --trials "${TRIALS}" --json "${OUT_DIR}/roofline_bw-${STAMP}.json" \
  > "${OUT_DIR}/roofline_bw-${STAMP}.txt" 2>&1 &
BENCH_PID=$!
wait "${BENCH_PID}"
BENCH_PID=""

kill -TERM "${SMON_PID}" 2>/dev/null || true
wait "${SMON_PID}" 2>/dev/null || true
SMON_PID=""

# Update latest symlinks without deleting any prior results
ln -sfn "roofline_bw-${STAMP}.json" "${OUT_DIR}/roofline_bw.latest.json"
ln -sfn "roofline_bw-${STAMP}.txt" "${OUT_DIR}/roofline_bw.latest.txt"
ln -sfn "clocks-${STAMP}.csv" "${OUT_DIR}/clocks.latest.csv"

echo "==> Done. Results in ${OUT_DIR}:"
tail -n 30 "${OUT_DIR}/roofline_bw-${STAMP}.txt"
