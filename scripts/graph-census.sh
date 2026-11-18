#!/usr/bin/env bash
# Histogram the ops in one decode graph.
#
# The fixed per-token cost is spread across thousands of small nodes, so the
# question that matters is *which* ops those are. GGML_SCHED_DEBUG=2 dumps every
# node with its op name; counting them says where a fusion pass would pay.
set -uo pipefail

if [[ -z "${YSR_LLAMA_DIR:-}" ]]; then
  YSR_LLAMA_DIR="$(ls -d "$HOME"/.lmstudio/extensions/backends/llama.cpp-linux-*-nvidia-cuda* 2>/dev/null | sort -V | tail -1 || true)"
fi
B="${YSR_LLAMA_DIR:?Set YSR_LLAMA_DIR to a llama.cpp backend directory containing llama-server}"
MODEL="${1:?usage: graph-census.sh <model.gguf> [out]}"
OUT="${2:-/tmp/graph-census.log}"
PORT="${PORT:-18995}"

pkill -f '[l]lama-server' 2>/dev/null
sleep 2

LD_LIBRARY_PATH="$B:${LD_LIBRARY_PATH:-}" \
GGML_SCHED_DEBUG=2 LLAMA_ARG_LOG_VERBOSITY=99 \
  "$B/llama-server" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
  -c 4096 -ngl 999 -np 1 -v > "$OUT" 2>&1 &
SRV=$!

for _ in $(seq 1 180); do
  sleep 1
  grep -qi 'listening on' "$OUT" && break
  kill -0 "$SRV" 2>/dev/null || break
done

# One short decode so a token-generation graph (n_tokens=1) is emitted.
curl -s -m 60 "http://127.0.0.1:$PORT/completion" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"hi","n_predict":2,"temperature":0,"cache_prompt":false}' > /dev/null 2>&1

sleep 2
kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null
echo "log: $OUT ($(wc -l < "$OUT") lines)"
