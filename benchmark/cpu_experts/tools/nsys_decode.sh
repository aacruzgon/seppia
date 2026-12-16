#!/usr/bin/env bash
# nsys trace (graph nodes) of one 256-token decode request through seppia serve. usage: nsys_decode.sh LABEL [serve flags...]
set -uo pipefail
label=$1; shift
B=/home/acruzgon/Github/seppia/.claude/worktrees/seppia-cpu/build/sm86/seppia
M=~/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL-trunk5/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=/home/acruzgon/.claude/rex-agent/share/seppia-cpu/night/nsys; mkdir -p "$OUT"
KEY=$(<~/.config/qwen4/api-key); PORT=8091
setsid nsys profile -o "$OUT/$label" --force-overwrite true --trace cuda,nvtx,osrt --cuda-graph-trace node --sample none --cpuctxsw none \
  "$B" serve "$M" --host 127.0.0.1 --port $PORT --api-key-file ~/.config/qwen4/api-key --model-id qwen4 --cors-origin off "$@" > "$OUT/$label.log" 2>&1 < /dev/null &
pid=$!
for _ in $(seq 1 300); do curl -sf -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 1; done
req() { curl -s -m 300 -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' http://127.0.0.1:$PORT/v1/chat/completions \
  -d "{\"model\":\"qwen4\",\"temperature\":0,\"max_tokens\":$1,\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python LRU cache class with docstrings and unit tests.\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}" > /dev/null; }
req 64; req 256
srv=$(pgrep -f "seppia serve .*--port $PORT" | head -1); kill -INT "$srv" 2>/dev/null
wait $pid; echo "nsys rc=$?"; ls -la "$OUT/$label.nsys-rep"
