#!/usr/bin/env bash
# Capture Nsight Compute (ncu) hardware roofline, memory, occupancy, and warp-stall counters
# for Seppia steady-state decode kernels on the RTX 3070 (GA104, sm_86).
#
# Profiles seppia-tune-6beed1e.bin (gate18 candidate: no SEPPIA_* env overrides) via
# `seppia bench --suite smoke` using `--replay-mode application` (avoids the Dec 16 61 GB OOM
# caused by kernel-replay saving/restoring Seppia's ~20 GB pinned expert cache). Runs GPU-only
# (`--cpu-experts off`) for deterministic multi-pass application replay (kernel hardware counters
# do not depend on where misses are computed; nsys keeps the deployed `--cpu-experts 1-7` setup
# for true timings). Includes a live RAM watchdog that stops ncu's process group if host
# MemAvailable drops below 12 GiB.
#
# Usage: run_ncu_kernels.sh <plain|dflash2> [label_suffix]
set -euo pipefail

ulimit -c 0

MODE="${1:-}"
SUFFIX="${2:-}"
if [[ "${MODE}" != "plain" && "${MODE}" != "dflash2" ]]; then
  echo "Usage: $0 <plain|dflash2> [label_suffix]" >&2
  exit 2
fi

NCU="${NCU:-/usr/local/cuda-13.1/bin/ncu}"
SEPPIA_BIN="${SEPPIA_BIN:-/home/acruzgon/.claude/rex-agent/share/seppia-cpu/r6/seppia-tune-6beed1e.bin}"
BUILD_TAG="${BUILD_TAG:-6beed1e-cand}"
MODEL="${MODEL:-${HOME}/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
DRAFTER="${DRAFTER:-${HOME}/models/Qwen4-35B-A3B-DFlash2-radixark}"
OUT_BASE="${OUT_BASE:-/home/acruzgon/.claude/rex-agent/share/gpu-roofline/runs/ncu}"
LOCK_DIR="/tmp/debian-gpu.lock"
MIN_MEM_AVAIL_KB="${MIN_MEM_AVAIL_KB:-12582912}" # 12 GiB floor for live RAM watchdog

# Cutoff check: refuse to start past 23:25 local time (hard stop 23:40)
NOW_HHMM="$(date +%H%M)"
if (( 10#${NOW_HHMM} >= 2325 )); then
  echo "error: refusing to start at ${NOW_HHMM} (past 23:25 cutoff for 23:40 hard stop)" >&2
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

[[ -x "${NCU}" ]] || { echo "error: ncu not found at ${NCU}" >&2; exit 1; }
[[ -x "${SEPPIA_BIN}" ]] || { echo "error: seppia binary not found at ${SEPPIA_BIN}" >&2; exit 1; }
[[ -f "${MODEL}" ]] || { echo "error: model not found at ${MODEL}" >&2; exit 1; }
if [[ "${MODE}" == "dflash2" && ! -d "${DRAFTER}" ]]; then
  echo "error: DFlash2 drafter directory not found at ${DRAFTER}" >&2
  exit 1
fi

if [[ $(id -u) -ne 0 && -r /proc/driver/nvidia/params ]]; then
  RM_ADMIN="$(awk '/^RmProfilingAdminOnly:/ {print $2}' /proc/driver/nvidia/params)"
  if [[ -n "${RM_ADMIN}" && "${RM_ADMIN}" != "0" ]]; then
    echo "error: RmProfilingAdminOnly=${RM_ADMIN} (must be 0 for non-root ncu)" >&2
    exit 1
  fi
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
LABEL="ncu-${BUILD_TAG}-${MODE}${SUFFIX:+-${SUFFIX}}-${STAMP}"
OUT_DIR="${OUT_BASE}/${LABEL}"

LOCK_HELD=0
SMON_PID=""
RAMMON_PID=""
NCU_PGID=""
NCU_TMP=""

stop_ncu_group() {
  local pgid="$1"
  local grace="${2:-30}"
  [[ -n "${pgid}" ]] || return 0
  if ! kill -0 -- -"${pgid}" 2>/dev/null && ! kill -0 "${pgid}" 2>/dev/null; then
    return 0
  fi
  kill -TERM -- -"${pgid}" 2>/dev/null || kill -TERM "${pgid}" 2>/dev/null || true
  for _ in $(seq 1 "${grace}"); do
    kill -0 -- -"${pgid}" 2>/dev/null || kill -0 "${pgid}" 2>/dev/null || return 0
    sleep 1
  done
  if kill -0 -- -"${pgid}" 2>/dev/null || kill -0 "${pgid}" 2>/dev/null; then
    kill -KILL -- -"${pgid}" 2>/dev/null || kill -KILL "${pgid}" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 -- -"${pgid}" 2>/dev/null || kill -0 "${pgid}" 2>/dev/null || return 0
      sleep 1
    done
  fi
  return 0
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "${RAMMON_PID}" ]] && kill -0 "${RAMMON_PID}" 2>/dev/null; then
    kill -TERM "${RAMMON_PID}" 2>/dev/null || true
    wait "${RAMMON_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SMON_PID}" ]] && kill -0 "${SMON_PID}" 2>/dev/null; then
    kill -TERM "${SMON_PID}" 2>/dev/null || true
    wait "${SMON_PID}" 2>/dev/null || true
  fi
  # Ensure the entire process group led by setsid's recorded PID is gone so a killed ncu
  # never leaves a TERM-ignoring seppia child holding the GPU.
  if [[ -n "${NCU_PGID}" ]]; then
    stop_ncu_group "${NCU_PGID}" 30
    wait "${NCU_PGID}" 2>/dev/null || true
    NCU_PGID=""
  fi
  if [[ -n "${NCU_TMP}" && -d "${NCU_TMP}" ]]; then
    rmdir "${NCU_TMP}" 2>/dev/null || true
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

# Acquire GPU lock atomically
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "error: GPU lock busy: $(cat "${LOCK_DIR}/owner" 2>/dev/null || echo 'unknown')" >&2
  exit 1
fi
LOCK_HELD=1
printf 'gpu-roofline %s %s %s\n' "$$" "$(date)" "${LABEL}" > "${LOCK_DIR}/owner"

# Verify GPU is empty before starting
APPS="$(gpu_apps)"
if [[ -n "${APPS}" ]]; then
  echo "error: GPU already has compute apps or nvidia-smi failed (${APPS}); aborting" >&2
  release_lock_if_ours
  exit 1
fi

mkdir -p "${OUT_DIR}"
NCU_TMP="${OUT_DIR}/.ncu-tmp"
mkdir -p "${NCU_TMP}"
REP_PREFIX="${OUT_DIR}/${LABEL}"
WATCHDOG_LOG="${OUT_DIR}/ram-watchdog.log"

# Hardware PMU counters below are verified against host-info/tools/ncu-metrics-ga104.txt;
# launch__* software/occupancy metrics are verified against docs/nsight-compute_ProfilingGuide.txt.
FULL_METRICS=(
  "gpu__time_duration.sum"
  "dram__bytes_read.sum"
  "dram__bytes_write.sum"
  "dram__bytes.sum"
  "dram__bytes.sum.per_second"
  "dram__throughput.avg.pct_of_peak_sustained_elapsed"
  "lts__t_sectors.sum"
  "lts__t_sectors_aperture_sysmem.sum"
  "lts__t_sector_hit_rate.pct"
  "lts__throughput.avg.pct_of_peak_sustained_elapsed"
  "l1tex__t_sectors.sum"
  "l1tex__t_sector_hit_rate.pct"
  "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"
  "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio"
  "sm__throughput.avg.pct_of_peak_sustained_elapsed"
  "sm__warps_active.avg.pct_of_peak_sustained_active"
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active"
  "smsp__issue_active.avg.pct_of_peak_sustained_active"
  "gpc__cycles_elapsed.avg.per_second"
  "dram__cycles_elapsed.avg.per_second"
  "launch__registers_per_thread"
  "launch__shared_mem_per_block_static"
  "launch__shared_mem_per_block_dynamic"
  "launch__grid_size"
  "launch__block_size"
  "launch__waves_per_multiprocessor"
  "launch__occupancy_limit_registers"
  "launch__occupancy_limit_shared_mem"
  "launch__occupancy_limit_warps"
  "launch__occupancy_limit_blocks"
  "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
  "smsp__warp_issue_stalled_wait_per_warp_active.pct"
  "smsp__warp_issue_stalled_not_selected_per_warp_active.pct"
  "smsp__warp_issue_stalled_drain_per_warp_active.pct"
  "smsp__warp_issue_stalled_membar_per_warp_active.pct"
  "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct"
  "smsp__warp_issue_stalled_sleeping_per_warp_active.pct"
)

# Target every decode kernel family (publish_kernel/collect_kernel are absent under --cpu-experts
# off and intentionally excluded here; their timing/regs come from deployed nsys traces).
DECODE_REGEX='s8tc_gemv|s8tc_silu|s8tc_gated_mix|s8tc_swiglu|s8tc_q6k_topk|s8tc_build_worklist|s8tc_prep_|s8tc_down_reduce|gemv_vec_kernel|gemv_row_wide|hc_post_combine|grouped_rms_norm|broadcast_hc_init|moe_up|moe_down|router_softmax|recurrent_step|conv1d_silu|rms_norm_gated|gqa_decode|gqa_reduce|gqa_pack|gqa_seal_step|qsa_qkv_prep|qsa_index|pass1_plane|refine_plane|seed_exact|verify_finalize|filter_kernel|prep_query|ple_uva_gather|ple_dilated_conv|ple_gate_value|quantize_x_q8|quantize_q8_mma|fill_kernel|dflash2'

# Default to PER_CFG_COUNT=1 and compact token counts so application replay stays fast and bounded.
DRAFT_ARGS=(--drafter none)
TOKENS="${TOKENS:-16}"
SKIP_BEFORE_MATCH="${SKIP_BEFORE_MATCH:-4000}"
PER_CFG_SKIP="${PER_CFG_SKIP:-1}"
PER_CFG_COUNT="${PER_CFG_COUNT:-1}"
KERNEL_REGEX="${DECODE_REGEX}"
METRICS_STR="$(IFS=,; printf '%s' "${FULL_METRICS[*]}")"

if [[ "${MODE}" == "dflash2" ]]; then
  DRAFT_ARGS=(--drafter dflash2 --drafter-path "${DRAFTER}")
  TOKENS="${TOKENS_DFLASH2:-40}"
  SKIP_BEFORE_MATCH="${SKIP_BEFORE_MATCH_DF2:-4000}"
  PER_CFG_SKIP="${PER_CFG_SKIP_DF2:-0}"
  PER_CFG_COUNT="${PER_CFG_COUNT_DF2:-1}"
fi

# Record run provenance
{
  printf 'label=%s\n' "${LABEL}"
  printf 'build_tag=%s\n' "${BUILD_TAG}"
  printf 'binary=%s\n' "${SEPPIA_BIN}"
  printf 'mode=%s\n' "${MODE}"
  printf 'seppia_env=none (empty SEPPIA_* knobs; matches gate18 candidate)\n'
  printf 'replay_mode=application (--app-replay-buffer file --app-replay-match grid --app-replay-mode relaxed; note: relaxed drops any kernel unmatched across passes)\n'
  printf 'cpu_experts=off (GPU-only deterministic replay; avoids Dec 16 61 GB kernel-replay OOM; timings come from deployed nsys)\n'
  printf 'ram_watchdog_min_avail_kb=%s\n' "${MIN_MEM_AVAIL_KB}"
  printf 'disk_watchdog_min_avail_gb=50\n'
  printf 'tokens=%s\n' "${TOKENS}"
  printf 'skip_before_match=%s\n' "${SKIP_BEFORE_MATCH}"
  printf 'per_cfg_skip=%s\n' "${PER_CFG_SKIP}"
  printf 'per_cfg_count=%s\n' "${PER_CFG_COUNT}"
  printf 'started=%s\n' "$(date -Is)"
} > "${OUT_DIR}/RUN-META.txt"

# Strip any inherited SEPPIA_* env vars so 6beed1e runs with exact gate18 candidate defaults.
UNSET_SEPPIA=()
while IFS='=' read -r k _; do
  [[ "${k}" == SEPPIA_* ]] && UNSET_SEPPIA+=(-u "${k}")
done < <(env)

echo "==> Starting 1 Hz clock/power monitor (${OUT_DIR}/clocks.csv)"
nvidia-smi --query-gpu=timestamp,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv -l 1 > "${OUT_DIR}/clocks.csv" 2>&1 &
SMON_PID=$!

NCU_LIMIT="$(left 5400)"
echo "==> Running ncu application replay (${LABEL}, cpu_experts=off, tokens=${TOKENS}, skip_before=${SKIP_BEFORE_MATCH}, per_cfg=${PER_CFG_SKIP}/${PER_CFG_COUNT}, timeout=${NCU_LIMIT}s)"
T0_S="$(date +%s)"
setsid timeout -k 60 "${NCU_LIMIT}" \
  env ${UNSET_SEPPIA[@]+"${UNSET_SEPPIA[@]}"} TMPDIR="${NCU_TMP}" \
  "${NCU}" \
    --force-overwrite \
    --forward-signals \
    -o "${REP_PREFIX}" \
    --target-processes all \
    --graph-profiling node \
    --replay-mode application \
    --app-replay-buffer file \
    --app-replay-match grid \
    --app-replay-mode relaxed \
    --clock-control none \
    --rename-kernels 0 \
    --kernel-name-base demangled \
    --filter-mode per-launch-config \
    --launch-skip-before-match "${SKIP_BEFORE_MATCH}" \
    --launch-skip "${PER_CFG_SKIP}" \
    --launch-count "${PER_CFG_COUNT}" \
    --kernel-name "regex:${KERNEL_REGEX}" \
    --metrics "${METRICS_STR}" \
    "${SEPPIA_BIN}" bench "${MODEL}" \
      --suite smoke \
      --tokens "${TOKENS}" \
      --runs 1 \
      --temperature 0.0 \
      --ctx auto \
      --cpu-experts off \
      --kv-host-budget 6gb \
      --min-park-tokens 2048 \
      "${DRAFT_ARGS[@]}" \
  > "${OUT_DIR}/ncu-run.log" 2>&1 &
NCU_PGID=$!

# Live RAM & disk watchdog: loop on PID (not -PGID, which races setsid() startup) and stop
# ncu's full process group if MemAvailable < 12 GiB or / free space < 50 GB.
(
  while kill -0 "${NCU_PGID}" 2>/dev/null; do
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    avail_gb="$(df -BG --output=avail / 2>/dev/null | tail -1 | tr -dc '0-9')"
    trigger_reason=""
    if [[ "${avail_kb}" =~ ^[0-9]+$ ]] && (( avail_kb > 0 && avail_kb < MIN_MEM_AVAIL_KB )); then
      trigger_reason="MemAvailable=${avail_kb} kB (< ${MIN_MEM_AVAIL_KB} kB)"
    elif [[ "${avail_gb}" =~ ^[0-9]+$ ]] && (( avail_gb < 50 )); then
      trigger_reason="root_disk_avail=${avail_gb} GB (< 50 GB)"
    fi
    if [[ -n "${trigger_reason}" ]]; then
      printf '%s WATCHDOG: %s; stopping PGID %s\n' \
        "$(date -Is)" "${trigger_reason}" "${NCU_PGID}" | tee -a "${WATCHDOG_LOG}" >&2
      echo "watchdog_triggered=${trigger_reason}" >> "${OUT_DIR}/RUN-META.txt"
      stop_ncu_group "${NCU_PGID}" 15
      exit 0
    fi
    sleep 1
  done
) &
RAMMON_PID=$!

NCU_RC=0
wait "${NCU_PGID}" || NCU_RC=$?
# Ensure no orphaned grandchild (e.g. a TERM-ignoring seppia child) remains in NCU_PGID's
# process group before stopping the watchdog and clearing NCU_PGID.
stop_ncu_group "${NCU_PGID}" 30
NCU_PGID=""
T1_S="$(date +%s)"
echo "elapsed_s=$(( T1_S - T0_S ))" >> "${OUT_DIR}/RUN-META.txt"
echo "ncu_exit_code=${NCU_RC}" >> "${OUT_DIR}/RUN-META.txt"

kill -TERM "${RAMMON_PID}" 2>/dev/null || true
wait "${RAMMON_PID}" 2>/dev/null || true
RAMMON_PID=""

kill -TERM "${SMON_PID}" 2>/dev/null || true
wait "${SMON_PID}" 2>/dev/null || true
SMON_PID=""

rmdir "${NCU_TMP}" 2>/dev/null || true

if [[ -s "${WATCHDOG_LOG}" ]]; then
  echo "error: ncu stopped by RAM/disk watchdog; see ${WATCHDOG_LOG}" >&2
  exit 1
fi

if (( NCU_RC != 0 )); then
  echo "error: ncu exited with code ${NCU_RC} (see ${OUT_DIR}/ncu-run.log)" >&2
  tail -n 40 "${OUT_DIR}/ncu-run.log" >&2 || true
  exit "${NCU_RC}"
fi

REPORT=""
if [[ -f "${REP_PREFIX}.ncu-rep" ]]; then
  REPORT="${REP_PREFIX}.ncu-rep"
elif [[ -f "${REP_PREFIX}.ncu-repz" ]]; then
  REPORT="${REP_PREFIX}.ncu-repz"
else
  echo "error: expected report not found at ${REP_PREFIX}.ncu-rep[z]" >&2
  tail -n 40 "${OUT_DIR}/ncu-run.log" >&2 || true
  exit 1
fi

echo "==> Exporting raw CSV with base units: ${REP_PREFIX}.raw.csv"
timeout "$(left 600)" "${NCU}" --import "${REPORT}" --csv --page raw --print-units base > "${REP_PREFIX}.raw.csv"

ln -sfn "${LABEL}" "${OUT_BASE}/latest-${BUILD_TAG}-${MODE}"
echo "==> Done in $(( T1_S - T0_S ))s. Artifacts in ${OUT_DIR}"
wc -l "${REP_PREFIX}.raw.csv"
