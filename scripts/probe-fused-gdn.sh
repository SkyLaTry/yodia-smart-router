#!/usr/bin/env bash
# Does the running llama.cpp build enable its fused gated-DeltaNet kernel?
#
# The fused path collapses ~20 ops per recurrent layer into one. Whether it is
# active is resolved at load time by a backend support probe, and the answer is
# only visible in the loader log — not in any status endpoint.
set -uo pipefail

if [[ -z "${YSR_LLAMA_DIR:-}" ]]; then
  YSR_LLAMA_DIR="$(ls -d "$HOME"/.lmstudio/extensions/backends/llama.cpp-linux-*-nvidia-cuda* 2>/dev/null | sort -V | tail -1 || true)"
fi
B="${YSR_LLAMA_DIR:?Set YSR_LLAMA_DIR to a llama.cpp backend directory containing llama-server}"
MODEL="${1:?usage: probe-fused-gdn.sh <model.gguf>}"
OUT="${2:-/tmp/fused-gdn.log}"
PORT="${PORT:-18996}"

pkill -f '[l]lama-server' 2>/dev/null
sleep 2

LD_LIBRARY_PATH="$B:${LD_LIBRARY_PATH:-}" \
LLAMA_ARG_LOG_VERBOSITY=99 \
GGML_SCHED_DEBUG="${GGML_SCHED_DEBUG:-0}" \
  "$B/llama-server" \
  -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
  -c 8192 -ngl 999 -np 1 -v > "$OUT" 2>&1 &
SRV=$!

for _ in $(seq 1 120); do
  sleep 1
  grep -qi 'listening on' "$OUT" && break
  kill -0 "$SRV" 2>/dev/null || break
done

kill "$SRV" 2>/dev/null
wait "$SRV" 2>/dev/null
echo "log: $OUT ($(wc -l < "$OUT") lines)"
