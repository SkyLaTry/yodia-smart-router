#!/usr/bin/env bash
set -euo pipefail
cd /home/sky/Desktop/YodiaV2/publish-staging/yodia-smart-router
pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
sleep 1
export YSR_DISABLE_THINKING=1
# Best context like Yodia LMS (do not force speculative — it fights VRAM at high -c)
unset YSR_SPECULATIVE || true
export YSR_ENGINE_CTX=best
node dist/router/src/cli.js engine test Bonsai-27B-Q1_0
echo EXIT:$?
