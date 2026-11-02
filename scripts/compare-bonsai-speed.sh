#!/usr/bin/env bash
# A/B Bonsai Engine compare: ExactPath CUDA vs ngram vs YE-CPU hook.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${YSR_HOME:-$HOME/.yodia-smart-router}/benches"
mkdir -p "$OUT"
# Do not pkill by loose "ye-llama-server" — that can match this script's argv.
pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
sleep 1

run_one() {
  local label="$1"
  shift
  echo ""
  echo "======== $label ========"
  set +e
  env "$@" node dist/router/src/cli.js engine test Bonsai-27B-Q1_0 | tee "/tmp/ysr-$label.txt"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "exit=$rc"
  if [[ -f "$OUT/engine-self-test.json" ]]; then
    cp -f "$OUT/engine-self-test.json" "$OUT/bonsai-$label.json"
  else
    echo "WARN: no engine-self-test.json for $label"
    return 0
  fi
  python3 - <<PY
import json
from pathlib import Path
r=json.loads(Path("$OUT/bonsai-$label.json").read_text())
chat=r.get("chat") or {}
off=r.get("metrics",{}).get("offload",{})
eng=r.get("metrics",{}).get("engine",{})
print(json.dumps({
  "label": "$label",
  "ok": r.get("ok"),
  "tok_s": chat.get("tok_per_s_completion"),
  "ctx": off.get("context_size"),
  "accel": off.get("binary_accel"),
  "binary": eng.get("binary"),
  "spec": off.get("speculative"),
  "draft": off.get("draft"),
  "vram_delta": r.get("metrics",{}).get("vram_delta_mib"),
}, indent=2))
PY
}

# A: production ExactPath CUDA, no YE, no ngram
run_one exact-cuda \
  YSR_DISABLE_THINKING=1 \
  YSR_ENGINE_CTX=best \
  YSR_YE_ENABLE=0 \
  GGML_YE_ESTIMATE=0 \
  YSR_AUTO_NGRAM=0 \
  YSR_SPECULATIVE=0 \
  YSR_FORCE_YE=0

pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
sleep 2

# B: CUDA + auto ngram (token EstimatePath)
run_one cuda-ngram \
  YSR_DISABLE_THINKING=1 \
  YSR_ENGINE_CTX=best \
  YSR_YE_ENABLE=0 \
  GGML_YE_ESTIMATE=0 \
  YSR_AUTO_NGRAM=1 \
  YSR_FORCE_YE=0

pkill -f '/ye-llama-server|/llama-server .*-m ' 2>/dev/null || true
sleep 2

# C: YE CPU hook on Bonsai (small ctx — full 174k CPU is not practical)
run_one ye-cpu-min \
  YSR_DISABLE_THINKING=1 \
  YSR_ENGINE_CTX=min \
  YSR_JOB_FLOOR_CTX=2048 \
  YSR_FORCE_YE=1 \
  YSR_YE_ENABLE=1 \
  GGML_YE_ESTIMATE=1 \
  YSR_QUALITY_MODE=calibrated \
  YSR_LLAMA_SERVER="$HOME/.yodia-smart-router/bin/ye-llama-server" \
  YSR_AUTO_NGRAM=0 \
  YSR_SPECULATIVE=0 \
  YSR_WARMUP=0

echo ""
echo "======== SUMMARY ========"
python3 - <<'PY'
import json
from pathlib import Path
home=Path.home()/".yodia-smart-router"/"benches"
rows=[]
for label in ["exact-cuda","cuda-ngram","ye-cpu-min"]:
  p=home/f"bonsai-{label}.json"
  if not p.exists():
    rows.append({"label":label,"missing":True})
    continue
  r=json.loads(p.read_text())
  chat=r.get("chat") or {}
  off=r.get("metrics",{}).get("offload",{})
  eng=r.get("metrics",{}).get("engine",{})
  rows.append({
    "label": label,
    "ok": r.get("ok"),
    "tok_s": chat.get("tok_per_s_completion"),
    "ctx": off.get("context_size"),
    "accel": off.get("binary_accel") or eng.get("binaryAccel"),
    "binary": (eng.get("binary") or "")[-60:],
    "spec": off.get("speculative"),
  })
hook=Path.home()/".yodia-smart-router"/"hook_stats.json"
hook_j=json.loads(hook.read_text()) if hook.exists() else None
out={"runs":rows,"hook_stats":hook_j,"baseline_prior_cuda_tok_s":54.0,"baseline_prior_vulkan_tok_s":48.0}
Path(home/"bonsai-compare.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out, indent=2))
PY
