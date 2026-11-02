#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/sky/Desktop/YodiaV2/publish-staging/yodia-smart-router
OUT=$HOME/.yodia-smart-router/bin
BUILD=$ROOT/engine/build-ye-llama
LIB=$OUT/ye-llama-lib
mkdir -p "$LIB" "$HOME/.yodia-smart-router/logs"
cp -a "$BUILD/bin"/*.so* "$LIB/"
cp -f "$BUILD/bin/llama-server" "$LIB/ye-llama-server.bin"
chmod +x "$LIB/ye-llama-server.bin"
pkill -f 'ye-llama-server.bin' 2>/dev/null || true
sleep 1
rm -f "$HOME/.yodia-smart-router/hook_stats.json"
PORT=18769
YSR_HOME=$HOME/.yodia-smart-router \
GGML_YE_ESTIMATE=1 \
YSR_QUALITY_MODE=verified \
GGML_YE_MODE=verified \
  "$OUT/ye-llama-server" \
  -m "$HOME/.yodia-smart-router/models/tinyllama-1.1b-chat-q2k.gguf" \
  --host 127.0.0.1 --port "$PORT" -c 512 -ngl 0 \
  >"$HOME/.yodia-smart-router/logs/ye-smoke2.log" 2>&1 &
echo $! > "$ROOT/.ye-smoke.pid"
python3 - <<'PY'
import json, urllib.request, time, os
port = 18769
for _ in range(60):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
        break
    except Exception:
        time.sleep(0.5)
else:
    raise SystemExit("server never ready")
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(
        {
            "messages": [{"role": "user", "content": "Say OK"}],
            "max_tokens": 8,
            "temperature": 0,
        }
    ).encode(),
    headers={"content-type": "application/json"},
    method="POST",
)
t0 = time.time()
with urllib.request.urlopen(req, timeout=180) as r:
    body = json.load(r)
print("content=", repr(body["choices"][0]["message"].get("content")))
print("tok/s=", body.get("timings", {}).get("predicted_per_second"))
print("elapsed", round(time.time() - t0, 2))
hp = os.path.expanduser("~/.yodia-smart-router/hook_stats.json")
print("hook=", open(hp).read().strip() if os.path.exists(hp) else "NONE")
PY
kill "$(cat "$ROOT/.ye-smoke.pid")" 2>/dev/null || true
