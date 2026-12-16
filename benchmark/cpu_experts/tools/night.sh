#!/usr/bin/env bash
# Overnight runs of the Seppia CPU expert path on the RTX 3070 (caller holds /tmp/debian-gpu.lock).
# usage: night.sh smoke | night.sh bench LABEL TESTS [serve flags...] | night.sh ppl LABEL [flags...]
set -uo pipefail
B=/home/acruzgon/Github/seppia/.claude/worktrees/seppia-cpu/build/sm86/seppia
M=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/night
BENCH=~/models/qwen4-bench
PORT=8091
KEY=$(<~/.config/qwen4/api-key)
mkdir -p "$OUT"

start() {
  local label=$1; shift
  echo "-- start $label $(date +%T) | load $(cut -d' ' -f1-3 /proc/loadavg) | CI $(pgrep -c -f Runner.Worker) | free RAM $(free -g | awk '/Mem/{print $7}') GB | flags: $*"
  setsid "$B" serve "$M" --host 127.0.0.1 --port $PORT --api-key-file ~/.config/qwen4/api-key \
    --model-id qwen4 --cors-origin off "$@" > "$OUT/$label.serve.log" 2>&1 < /dev/null &
  echo $! > "$OUT/seppia.pid"
  for _ in $(seq 1 600); do
    curl -sf -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/v1/models >/dev/null && { echo "   ready"; rg 'moe-cache|moe-host|CPU experts|moe_cpu' "$OUT/$label.serve.log"; return 0; }
    kill -0 "$(<"$OUT/seppia.pid")" 2>/dev/null || { echo "   EXITED during start"; tail -20 "$OUT/$label.serve.log"; return 1; }
    sleep 1
  done
  echo "   start timeout"; return 1
}

stop() {
  [[ -s $OUT/seppia.pid ]] || return 0
  local pid; pid=$(<"$OUT/seppia.pid")
  kill "$pid" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null
  rm -f "$OUT/seppia.pid"
}

case "${1:-}" in
  smoke)
    shift
    sl=${SMOKE_LABEL:-smoke}; start "$sl" "$@" || { stop; exit 1; }
    for p in "Write a Python function that returns the n-th Fibonacci number." "Explain in two sentences why the sky is blue."; do
      curl -s -m 120 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' http://127.0.0.1:$PORT/v1/chat/completions \
        -d "{\"model\":\"qwen4\",\"temperature\":0,\"max_tokens\":160,\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["choices"][0]["message"]["content"][:600]); print(d.get("usage"))'
    done
    stop; rg 'seppia:perf|CPU experts|hit rate|moe_cpu|error' "$OUT/$sl.serve.log" | tail -8
    ;;
  bench)
    label=$2; tests=$3; shift 3
    start "$label" "$@" || { stop; exit 1; }
    (cd "$BENCH" && python3 -I bench.py --url http://127.0.0.1:$PORT --label "seppiacpu-$label" --tests "$tests" --prefill-sizes 16k --repeats 2 2>&1 | tail -12) | tee "$OUT/$label.bench.txt"
    stop; rg 'CPU experts served|hit rate|moe_cpu|timeout' "$OUT/$label.serve.log" | tail -4
    ;;
  ppl)
    label=$2; shift 2
    echo "-- ppl $label $(date +%T) flags: $*"
    "$B" ppl "$M" --drafter none --vision off --ctx 8192 --corpus "$BENCH/seppia/ppl-corpus.json" --window 4096 \
      --max-tokens 24000 --out "$OUT/$label.ppl.json" "$@" > "$OUT/$label.ppl.log" 2>&1; echo "rc=$?"
    tail -6 "$OUT/$label.ppl.log"
    ;;
  *) echo "usage"; exit 2;;
esac
