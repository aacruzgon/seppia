#!/usr/bin/env bash
# Capture Nsight Systems (nsys) steady-decode timeline of Seppia on the RTX 3070.
# Profiles seppia-tune-6beed1e.bin (gate18 candidate: no SEPPIA_* env overrides, deployed serve
# flags). Profiles ONLY the seppia server process (client runs outside nsys, reading API key from
# file in Python memory; key never appears in any argv or environment variable).
# Note: --trace=cuda,nvtx,osrt and --cuda-graph-trace=node add profiling overhead; treat timings
# as profiled kernel breakdowns, not production tok/s benchmarks.
#
# Usage: run_nsys_decode.sh <plain|dflash2> [label_suffix]
set -euo pipefail

ulimit -c 0

MODE="${1:-}"
SUFFIX="${2:-}"
if [[ "${MODE}" != "plain" && "${MODE}" != "dflash2" ]]; then
  echo "Usage: $0 <plain|dflash2> [label_suffix]" >&2
  exit 2
fi

NSYS="${NSYS:-/usr/local/bin/nsys}"
SEPPIA_BIN="${SEPPIA_BIN:-/home/acruzgon/.claude/rex-agent/share/seppia-cpu/r6/seppia-tune-6beed1e.bin}"
BUILD_TAG="${BUILD_TAG:-6beed1e-cand}"
MODEL="${MODEL:-${HOME}/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
DRAFTER="${DRAFTER:-${HOME}/models/Qwen4-35B-A3B-DFlash2-radixark}"
KEYF="${KEYF:-${HOME}/.config/qwen4/api-key}"
PORT="${PORT:-8094}"
OUT_BASE="${OUT_BASE:-/home/acruzgon/.claude/rex-agent/share/gpu-roofline/runs/nsys}"
LOCK_DIR="/tmp/debian-gpu.lock"

if [[ "${PORT}" == "8080" ]]; then
  echo "error: refusing to use production port 8080; set PORT to a dedicated port (e.g. 8094)" >&2
  exit 2
fi

# Cutoff check: refuse to start past 23:30 local time (hard stop 23:40)
NOW_HHMM="$(date +%H%M)"
if (( 10#${NOW_HHMM} >= 2330 )); then
  echo "error: refusing to start at ${NOW_HHMM} (past 23:30 cutoff for 23:40 hard stop)" >&2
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

# Disk space floor: >= 50 GB free on /
AVAIL_GB="$(df -BG --output=avail / | tail -1 | tr -dc '0-9')"
if [[ -z "${AVAIL_GB}" ]] || (( AVAIL_GB < 50 )); then
  echo "error: only ${AVAIL_GB:-?} GB free on / (need >= 50 GB)" >&2
  exit 1
fi

# Available RAM check: >= 40 GB
AVAIL_RAM_GB="$(free -g | awk '/^Mem:/{print $7}')"
if [[ -z "${AVAIL_RAM_GB}" ]] || (( AVAIL_RAM_GB < 40 )); then
  echo "error: only ${AVAIL_RAM_GB:-?} GB RAM available (need >= 40 GB)" >&2
  exit 1
fi

[[ -x "${NSYS}" ]] || { echo "error: nsys not found at ${NSYS}" >&2; exit 1; }
[[ -x "${SEPPIA_BIN}" ]] || { echo "error: seppia binary not found at ${SEPPIA_BIN}" >&2; exit 1; }
[[ -f "${MODEL}" ]] || { echo "error: model not found at ${MODEL}" >&2; exit 1; }
[[ -r "${KEYF}" ]] || { echo "error: api-key file not readable at ${KEYF}" >&2; exit 1; }
if [[ "${MODE}" == "dflash2" && ! -d "${DRAFTER}" ]]; then
  echo "error: DFlash2 drafter directory not found at ${DRAFTER}" >&2
  exit 1
fi

if ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then
  echo "error: port ${PORT} is already in use" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="nsys-${BUILD_TAG}-${MODE}${SUFFIX:+-${SUFFIX}}-${STAMP}"
OUT_DIR="${OUT_BASE}/${LABEL}"

LOCK_HELD=0
SMON_PID=""
NSYS_PID=""
SRV_PIDF=""

stop_pid() {
  local pid="$1"
  local sig="${2:-INT}"
  local wait_s="${3:-45}"
  [[ -n "${pid}" ]] || return 0
  kill -0 "${pid}" 2>/dev/null || return 0
  kill "-${sig}" "${pid}" 2>/dev/null || true
  for _ in $(seq 1 "${wait_s}"); do
    kill -0 "${pid}" 2>/dev/null || return 0
    sleep 1
  done
  if kill -0 "${pid}" 2>/dev/null; then
    kill -TERM "${pid}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || return 0
      sleep 1
    done
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    kill -KILL "${pid}" 2>/dev/null || true
    sleep 1
  fi
  return 0
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "${SMON_PID}" ]]; then
    stop_pid "${SMON_PID}" TERM 5
    wait "${SMON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SRV_PIDF}" && -s "${SRV_PIDF}" ]]; then
    local spid
    spid="$(tr -dc '0-9' < "${SRV_PIDF}")"
    if [[ -n "${spid}" ]] && kill -0 "${spid}" 2>/dev/null; then
      stop_pid "${spid}" INT 45
    fi
  fi
  if [[ -n "${NSYS_PID}" ]] && kill -0 "${NSYS_PID}" 2>/dev/null; then
    stop_pid "${NSYS_PID}" INT 30
    wait "${NSYS_PID}" 2>/dev/null || true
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

scan_secrets() {
  local stage="$1"
  echo "==> Secret scan (${stage}): checking all files in ${OUT_DIR}"
  python3 -I -B - "${KEYF}" "${OUT_DIR}" <<'PYEOF'
import os
import sys

key_path = sys.argv[1]
out_dir = sys.argv[2]
with open(key_path, "rb") as f:
    secret = f.read().strip()
if len(secret) < 8:
    sys.stderr.write("error: api key unexpectedly short; aborting secret scan\n")
    sys.exit(1)

leaks = []
scanned = 0
for root, _, files in os.walk(out_dir):
    for fn in sorted(files):
        p = os.path.join(root, fn)
        if not os.path.isfile(p):
            continue
        scanned += 1
        with open(p, "rb") as fh:
            overlap = b""
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf = overlap + chunk
                if secret in buf:
                    leaks.append(p)
                    break
                overlap = buf[-(len(secret) - 1):]

if leaks:
    sys.stderr.write("SECURITY ERROR: API key found in output artifact(s); removing leaked file(s):\n")
    for p in leaks:
        sys.stderr.write(f"  LEAKED: {p}\n")
        try:
            os.remove(p)
        except OSError:
            pass
    sys.exit(1)
print(f"  secret scan PASS: 0 occurrences across {scanned} artifact(s) (sqlite/csv/logs plaintext; .nsys-rep best-effort)")
PYEOF
}

# Acquire GPU lock atomically
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "error: GPU lock busy: $(cat "${LOCK_DIR}/owner" 2>/dev/null || echo 'unknown')" >&2
  exit 1
fi
LOCK_HELD=1
printf 'gpu-roofline %s %s %s\n' "$$" "$(date)" "${LABEL}" > "${LOCK_DIR}/owner"

# Verify GPU is empty before starting server
APPS="$(gpu_apps)"
if [[ -n "${APPS}" ]]; then
  echo "error: GPU already has compute apps or nvidia-smi failed (${APPS}); aborting" >&2
  release_lock_if_ours
  exit 1
fi

mkdir -p "${OUT_DIR}"
SRV_PIDF="${OUT_DIR}/seppia.pid"
SRV_LOG="${OUT_DIR}/server.log"
REP_PREFIX="${OUT_DIR}/${LABEL}"
REQ_JSON="${OUT_DIR}/requests.json"

# Record run provenance (profiled, gate18 candidate, no SEPPIA_* env knobs)
{
  printf 'label=%s\n' "${LABEL}"
  printf 'build_tag=%s\n' "${BUILD_TAG}"
  printf 'binary=%s\n' "${SEPPIA_BIN}"
  printf 'mode=%s\n' "${MODE}"
  printf 'seppia_env=none (empty SEPPIA_* knobs; matches gate18 candidate)\n'
  printf 'profiled_warning=nsys --trace=cuda,nvtx,osrt --cuda-graph-trace=node (profiled breakdown, not production tok/s)\n'
  printf 'started=%s\n' "$(date -Is)"
} > "${OUT_DIR}/RUN-META.txt"

DRAFT_ARGS=()
if [[ "${MODE}" == "dflash2" ]]; then
  DRAFT_ARGS=(--drafter dflash2 --drafter-path "${DRAFTER}")
else
  DRAFT_ARGS=(--drafter none)
fi

echo "==> Starting 1 Hz clock/power monitor (${OUT_DIR}/clocks.csv)"
nvidia-smi --query-gpu=timestamp,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv -l 1 > "${OUT_DIR}/clocks.csv" 2>&1 &
SMON_PID=$!

# Strip any inherited SEPPIA_* env vars so 6beed1e runs with exact gate18 candidate defaults.
UNSET_SEPPIA=()
while IFS='=' read -r k _; do
  [[ "${k}" == SEPPIA_* ]] && UNSET_SEPPIA+=(-u "${k}")
done < <(env)

echo "==> Launching seppia serve under nsys (${LABEL}, port ${PORT})"
# Record the exact server PID before exec so we never kill by pattern, and keep the API key
# strictly in --api-key-file (never in argv or env).
env ${UNSET_SEPPIA[@]+"${UNSET_SEPPIA[@]}"} \
  "${NSYS}" profile \
    -o "${REP_PREFIX}" \
    --force-overwrite=true \
    --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=node \
    --sample=none \
    --cpuctxsw=none \
    bash -c 'echo "$$" > "$1"; shift; exec "$@"' _ "${SRV_PIDF}" \
      "${SEPPIA_BIN}" serve "${MODEL}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --api-key-file "${KEYF}" \
      --model-id qwen4 \
      --cors-origin off \
      --ctx auto \
      --cpu-experts 1-7 \
      --cpu-expert-fills 3 \
      --kv-host-budget 6gb \
      --min-park-tokens 2048 \
      "${DRAFT_ARGS[@]}" \
  > "${SRV_LOG}" 2>&1 < /dev/null &
NSYS_PID=$!

WAIT_READY_LIMIT="$(left 600)"
CUTOFF_EPOCH="$(date -d 'today 23:37' +%s)"

echo "==> Waiting for server readiness on 127.0.0.1:${PORT} (limit ${WAIT_READY_LIMIT}s) and running workload (client outside nsys)"
python3 -I -B - "${PORT}" "${KEYF}" "${SRV_PIDF}" "${NSYS_PID}" "${REQ_JSON}" "${WAIT_READY_LIMIT}" "${CUTOFF_EPOCH}" <<'PYEOF'
import json
import os
import sys
import time
import urllib.request

port = int(sys.argv[1])
key_path = sys.argv[2]
srv_pid_path = sys.argv[3]
nsys_pid = int(sys.argv[4])
out_json = sys.argv[5]
wait_ready_limit = float(sys.argv[6])
cutoff_epoch = float(sys.argv[7])

with open(key_path, "r", encoding="utf-8") as f:
    api_key = f.read().strip()
if not api_key:
    sys.stderr.write("error: empty api key file\n")
    sys.exit(1)

base_url = f"http://127.0.0.1:{port}"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json",
}

def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

deadline = min(time.monotonic() + wait_ready_limit, time.monotonic() + max(5.0, cutoff_epoch - time.time()))
ready = False
while time.monotonic() < deadline:
    if not pid_alive(nsys_pid):
        sys.stderr.write("error: nsys/server exited before becoming ready\n")
        sys.exit(1)
    try:
        req = urllib.request.Request(f"{base_url}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                ready = True
                break
    except Exception:
        pass
    time.sleep(1.0)

if not ready:
    sys.stderr.write("error: timed out waiting for server /v1/models\n")
    sys.exit(1)

srv_pid = None
if os.path.exists(srv_pid_path):
    with open(srv_pid_path, "r", encoding="utf-8") as f:
        s = f.read().strip()
        if s.isdigit():
            srv_pid = int(s)

# Deterministic ~3500-token context paragraph (technical text, no GPQA, no private info)
ctx_block = (
    "In a modern graphics processor, each streaming multiprocessor partitions its active warps "
    "across four independent schedulers. Every cycle, each scheduler inspects its assigned warps "
    "and issues an instruction from an eligible warp whose operands are ready in the register file "
    "and whose target execution pipeline has an available slot. When global memory reads miss both "
    "the L1 texture cache and the unified L2 cache, the load travels over the GDDR6 memory bus in "
    "32-byte sectors grouped into 128-byte cache lines. Keeping active warps high enough to cover "
    "DRAM round-trip latency while avoiding register spills to local memory is the primary design "
    "trade-off in memory-bandwidth-bound matrix-vector kernels. "
)
long_prompt = (
    "Below are numbered technical notes on GPU memory hierarchy. Read them and then write a "
    "concise 3-bullet summary.\n\n"
    + "\n".join(f"Note {i}: {ctx_block}" for i in range(1, 31))
)

workloads = [
    ("warmup_64", 64, "Write a Python LRU cache class with docstrings and unit tests."),
    ("code_256", 256, "Write a Python LRU cache class with docstrings and unit tests."),
    ("prose_256", 256, "Explain in clear prose how modern CPU caches, TLBs, and memory controllers interact during a pointer-chasing workload."),
    ("ctx4k_64", 64, long_prompt),
]

records = []
stopped_early = False
for name, max_tok, content in workloads:
    rem = cutoff_epoch - time.time()
    if rem <= 15.0:
        print(f"  stopping client before {name}: past 23:37 cutoff", flush=True)
        stopped_early = True
        break
    payload = json.dumps({
        "model": "qwen4",
        "temperature": 0.0,
        "max_tokens": max_tok,
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    t0_wall = time.time()
    t0_mono = time.monotonic()
    req_timeout = min(300.0, max(15.0, rem))
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=req_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    t1_wall = time.time()
    t1_mono = time.monotonic()
    usage = body.get("usage", {})
    rec = {
        "name": name,
        "max_tokens": max_tok,
        "start_epoch_s": t0_wall,
        "end_epoch_s": t1_wall,
        "elapsed_s": t1_mono - t0_mono,
        "usage": usage,
        "finish_reason": body.get("choices", [{}])[0].get("finish_reason"),
    }
    records.append(rec)
    print(f"  completed {name}: {rec['elapsed_s']:.3f}s usage={usage}", flush=True)

with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"server_pid": srv_pid, "stopped_early": stopped_early, "requests": records}, f, indent=2)
PYEOF

echo "==> Stopping server gracefully (recorded PID only) so nsys flushes trace"
if [[ -s "${SRV_PIDF}" ]]; then
  SPID="$(tr -dc '0-9' < "${SRV_PIDF}")"
  stop_pid "${SPID}" INT 60
fi

# Bounded wait for nsys to finish flushing .nsys-rep
NSYS_WAIT_LIMIT="$(left 600)"
NSYS_WAITED=0
while kill -0 "${NSYS_PID}" 2>/dev/null; do
  if (( NSYS_WAITED >= NSYS_WAIT_LIMIT )); then
    echo "warning: nsys flush exceeded ${NSYS_WAIT_LIMIT}s; signalling recorded NSYS_PID=${NSYS_PID}" >&2
    stop_pid "${NSYS_PID}" INT 30
    break
  fi
  sleep 1
  NSYS_WAITED=$(( NSYS_WAITED + 1 ))
done
NSYS_RC=0
wait "${NSYS_PID}" || NSYS_RC=$?
NSYS_PID=""

stop_pid "${SMON_PID}" TERM 5
wait "${SMON_PID}" 2>/dev/null || true
SMON_PID=""

if (( NSYS_RC != 0 )); then
  echo "warning: nsys exited with code ${NSYS_RC}" >&2
fi
[[ -f "${REP_PREFIX}.nsys-rep" ]] || { echo "error: missing ${REP_PREFIX}.nsys-rep" >&2; exit 1; }

# Pre-stats scan guarantees logs/requests.json/.nsys-rep are checked even if nsys stats fails
scan_secrets "pre-stats"

echo "==> Exporting SQLite and summary CSVs via nsys stats (timeout=$(left 900)s)"
STATS_RC=0
timeout -k 30 "$(left 900)" "${NSYS}" stats \
  --force-export=true \
  --format=csv \
  --output="${REP_PREFIX}" \
  --report=cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum \
  "${REP_PREFIX}.nsys-rep" > "${OUT_DIR}/nsys-stats.log" 2>&1 || STATS_RC=$?

# Post-stats scan verifies plaintext .sqlite and .csv exports unconditionally
scan_secrets "post-stats (incl. plaintext .sqlite and .csv)"

if (( STATS_RC != 0 )); then
  echo "error: nsys stats failed with exit code ${STATS_RC} (see ${OUT_DIR}/nsys-stats.log)" >&2
  exit "${STATS_RC}"
fi

ln -sfn "${LABEL}" "${OUT_BASE}/latest-${BUILD_TAG}-${MODE}"
echo "==> Done. Artifacts in ${OUT_DIR}"
grep -E 'seppia:perf|moe-cache|CPU experts' "${SRV_LOG}" | tail -n 12 || true
