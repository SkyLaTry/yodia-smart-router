#!/usr/bin/env bash
# A/B ExactPath theories: compute modes + KV quant on Bonsai.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${YSR_HOME:-$HOME/.yodia-smart-router}/benches"
mkdir -p "$OUT"
MODEL="${1:-Bonsai-27B-Q1_0}"

kill_engine() {
  pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
  sleep 2
}

run_one() {
  local label="$1"
  shift
  echo ""
  echo "======== $label ========"
  kill_engine
  set +e
  env "$@" node dist/router/src/cli.js engine test "$MODEL" | tee "/tmp/ysr-mode-$label.txt"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "exit=$rc"
  if [[ -f "$OUT/engine-self-test.json" ]]; then
    cp -f "$OUT/engine-self-test.json" "$OUT/mode-$label.json"
  fi
  python3 - <<PY
import json
from pathlib import Path
p=Path("$OUT/mode-$label.json")
if not p.exists():
  print(json.dumps({"label":"$label","missing":True}))
else:
  r=json.loads(p.read_text())
  chat=r.get("chat") or {}
  off=(r.get("metrics") or {}).get("offload") or {}
  eng=(r.get("metrics") or {}).get("engine") or {}
  print(json.dumps({
    "label": "$label",
    "ok": r.get("ok"),
    "tok_s": chat.get("tok_per_s_completion") or chat.get("tok_per_s"),
    "ctx": off.get("context_size"),
    "ngl": off.get("layers_gpu_flag") or off.get("layers_gpu"),
    "accel": off.get("binary_accel"),
    "hybrid": off.get("hybrid"),
    "mode": off.get("compute_mode"),
  }, indent=2))
PY
}

# A: auto GPU (production)
run_one auto-gpu \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=auto \
  YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0

# B: theory — q4 KV for more context / same quality weights
run_one kv-q4 \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=auto \
  YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0 \
  YSR_CTK=q4_0 YSR_CTV=q4_0

# C: forced hybrid under fake 6 GiB VRAM (LMS-style spill)
run_one hybrid-6g \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=hybrid \
  YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=0 YSR_SPECULATIVE=0 \
  YSR_VRAM_GB=6

# D: CPU-only mode (correctness / baseline)
run_one cpu-only \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=min YSR_JOB_FLOOR_CTX=2048 \
  YSR_COMPUTE_MODE=cpu YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=0 \
  YSR_SPECULATIVE=0 YSR_WARMUP=0

kill_engine

python3 - <<'PY'
import json
from pathlib import Path
home=Path.home()/".yodia-smart-router"/"benches"
rows=[]
for label in ["auto-gpu","kv-q4","hybrid-6g","cpu-only"]:
  p=home/f"mode-{label}.json"
  if not p.exists():
    rows.append({"label":label,"missing":True}); continue
  r=json.loads(p.read_text())
  chat=r.get("chat") or {}
  off=(r.get("metrics") or {}).get("offload") or {}
  rows.append({
    "label": label,
    "ok": r.get("ok"),
    "tok_s": chat.get("tok_per_s_completion") or chat.get("tok_per_s"),
    "ctx": off.get("context_size"),
    "ngl": off.get("layers_gpu_flag") or off.get("layers_gpu"),
    "accel": off.get("binary_accel"),
  })
out={"runs":rows,"prior_cuda_tok_s":55.1}
Path(home/"compute-mode-compare.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out, indent=2))
PY
