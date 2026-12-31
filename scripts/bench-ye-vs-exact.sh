#!/usr/bin/env bash
# Compare ExactPath vs EstimatePath calibrated on TinyLlama CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HOME/.yodia-smart-router/bin"
MODEL="$HOME/.yodia-smart-router/models/tinyllama-1.1b-chat-q2k.gguf"
PORT=18769
LIB="$OUT/ye-llama-lib"
mkdir -p "$LIB"
cp -a "$ROOT/engine/build-ye-llama/bin"/*.so* "$LIB/" 2>/dev/null || true
cp -f "$ROOT/engine/build-ye-llama/bin/llama-server" "$LIB/ye-llama-server.bin"
pkill -f 'ye-llama-server.bin' 2>/dev/null || true
sleep 1

run_one() {
  local mode="$1" ye="$2" label="$3"
  rm -f "$HOME/.yodia-smart-router/hook_stats.json"
  YSR_HOME=$HOME/.yodia-smart-router \
  GGML_YE_ESTIMATE="$ye" \
  YSR_QUALITY_MODE="$mode" \
  GGML_YE_MODE="$mode" \
    "$OUT/ye-llama-server" -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c 512 -ngl 0 \
    >"$HOME/.yodia-smart-router/logs/ye-bench-$label.log" 2>&1 &
  local pid=$!
  python3 - <<PY
import json, urllib.request, time, os
port=$PORT
for _ in range(60):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
        break
    except Exception:
        time.sleep(0.5)
req=urllib.request.Request(
  f"http://127.0.0.1:{port}/v1/chat/completions",
  data=json.dumps({"messages":[{"role":"user","content":"Say the word OK and nothing else."}],"max_tokens":16,"temperature":0}).encode(),
  headers={"content-type":"application/json"}, method="POST")
t0=time.time()
with urllib.request.urlopen(req, timeout=180) as r:
  body=json.load(r)
hp=os.path.expanduser("~/.yodia-smart-router/hook_stats.json")
hook=open(hp).read().strip() if os.path.exists(hp) else "{}"
print(json.dumps({
  "label": "$label",
  "content": body["choices"][0]["message"].get("content"),
  "tok_s": body.get("timings",{}).get("predicted_per_second"),
  "elapsed": round(time.time()-t0,2),
  "hook": json.loads(hook) if hook.startswith("{") else {},
}))
PY
  kill $pid 2>/dev/null || true
  sleep 1
}

run_one verified 0 exact_off
run_one calibrated 1 calibrated_on
