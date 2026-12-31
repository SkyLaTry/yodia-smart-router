#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
sleep 1
export YSR_DISABLE_THINKING=1
# Best context like Yodia LMS (do not force speculative — it fights VRAM at high -c)
unset YSR_SPECULATIVE || true
export YSR_ENGINE_CTX=best
MODEL_ID="${1:-}"
if [[ -n "$MODEL_ID" ]]; then
  node dist/router/src/cli.js engine test "$MODEL_ID"
else
  node dist/router/src/cli.js engine test
fi
echo EXIT:$?
