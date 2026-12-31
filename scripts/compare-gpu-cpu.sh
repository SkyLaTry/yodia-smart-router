#!/usr/bin/env bash
# GPU vs CPU only — locked Yodia context (never shrunk). Bonsai + optional Qwen.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${YSR_HOME:-$HOME/.yodia-smart-router}/benches"
mkdir -p "$OUT"

bash scripts/kill-engine.sh 2>/dev/null || true

# Ensure LMS models registered
node dist/router/src/cli.js models import-lms >/tmp/ysr-import-lms.txt 2>&1 || true

run_one() {
  local label="$1"
  local model="$2"
  shift 2
  echo ""
  echo "======== $label ($model) ========"
  bash scripts/kill-engine.sh 2>/dev/null || true
  sleep 1
  set +e
  env "$@" node dist/router/src/cli.js engine test "$model" | tee "/tmp/ysr-$label.txt"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "exit=$rc"
  if [[ -f "$OUT/engine-self-test.json" ]]; then
    cp -f "$OUT/engine-self-test.json" "$OUT/gpu-cpu-$label.json"
  fi
  python3 - <<PY
import json
from pathlib import Path
p=Path("$OUT/gpu-cpu-$label.json")
if not p.exists():
  print("missing"); raise SystemExit
r=json.loads(p.read_text())
chat=r.get("chat") or {}
off=(r.get("metrics") or {}).get("offload") or {}
plan=(r.get("metrics") or {}).get("plan") or {}
print(json.dumps({
  "label": "$label",
  "ok": r.get("ok"),
  "tok_s": chat.get("tok_per_s_completion") or chat.get("tok_per_s"),
  "ctx": off.get("context_size"),
  "ngl": off.get("layers_gpu_flag") or off.get("layers_gpu"),
  "mode": off.get("compute_mode") or plan.get("computeMode"),
  "pack": off.get("pack_source") or plan.get("packSource"),
  "accel": off.get("binary_accel"),
}, indent=2))
PY
}

BONSAI="Bonsai-27B-Q1_0"
# Prefer short catalog id if import named it differently
QWEN=$(node -e '
const {readCatalog}=require("./dist/router/src/catalog.js");
const rows=readCatalog().models||[];
const q=rows.find(m=>/qwen3/i.test(m.id||"")||/qwen3/i.test(m.name||"")||/qwen3/i.test(m.path||""));
process.stdout.write(q?q.id:"");
' 2>/dev/null || true)

run_one bonsai-gpu "$BONSAI" \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=gpu \
  YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0

run_one bonsai-cpu "$BONSAI" \
  YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=cpu \
  YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0 YSR_WARMUP=0

if [[ -n "${QWEN}" ]]; then
  run_one qwen-gpu "$QWEN" \
    YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=gpu \
    YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0
  run_one qwen-cpu "$QWEN" \
    YSR_DISABLE_THINKING=1 YSR_ENGINE_CTX=best YSR_COMPUTE_MODE=cpu \
    YSR_YE_ENABLE=0 YSR_AUTO_NGRAM=1 YSR_SPECULATIVE=0 YSR_WARMUP=0
else
  echo "NOTE: no Qwen3 catalog entry — import-lms may need a filter"
fi

bash scripts/kill-engine.sh 2>/dev/null || true

python3 - <<'PY'
import json
from pathlib import Path
home=Path.home()/".yodia-smart-router"/"benches"
labels=["bonsai-gpu","bonsai-cpu","qwen-gpu","qwen-cpu"]
rows=[]
for label in labels:
  p=home/f"gpu-cpu-{label}.json"
  if not p.exists():
    continue
  r=json.loads(p.read_text())
  chat=r.get("chat") or {}
  off=(r.get("metrics") or {}).get("offload") or {}
  rows.append({
    "label": label,
    "ok": r.get("ok"),
    "tok_s": chat.get("tok_per_s_completion") or chat.get("tok_per_s"),
    "ctx": off.get("context_size"),
    "ngl": off.get("layers_gpu_flag") or off.get("layers_gpu"),
    "mode": off.get("compute_mode"),
    "accel": off.get("binary_accel"),
    "meets_50": (chat.get("tok_per_s_completion") or chat.get("tok_per_s") or 0) >= 50,
    "ctx_locked_ge_65k": (off.get("context_size") or 0) >= 65536,
  })
out={"goal":">=50 tok/s at Yodia ctx (>=65k) on GPU and CPU","runs":rows}
Path(home/"gpu-cpu-compare.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out, indent=2))
PY
