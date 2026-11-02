#!/usr/bin/env bash
# A/B Q1_0 MMVQ kernel variants (sm86 / RTX 3090).
# Never `pkill -f llama-server`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="$ROOT/engine/third_party/llama.cpp"
BIN="$LLAMA/build-cuda/bin"
DEST="${YSR_HOME:-$HOME/.yodia-smart-router}/bin"
BONSAI="${BONSAI:-$HOME/.lmstudio/models/lmstudio-community/Bonsai-27B-GGUF/Bonsai-27B-Q1_0.gguf}"
OUT=/tmp/ysr-bench-report/q1-kernel-ab.txt
mkdir -p /tmp/ysr-bench-report
: >"$OUT"

export LD_LIBRARY_PATH="$DEST:${LD_LIBRARY_PATH:-}"
export PATH="/opt/cuda/bin:${PATH:-}"

bench() {
  local label="$1"
  echo "=== $label ===" | tee -a "$OUT"
  "$DEST/llama-bench" -m "$BONSAI" -ngl 999 -fa on -b 2048 -ub 512 \
    -ctk q8_0 -ctv q8_0 --no-host 1 -p 0 -n 256 -r 3 -o md 2>&1 \
    | tee -a "$OUT" | grep -E 'tg256|qwen35|error|RESULT' || true
}

rebuild_install() {
  echo "rebuilding ggml-cuda..." | tee -a "$OUT"
  cmake --build "$LLAMA/build-cuda" -j"$(nproc)" --target ggml-cuda llama-bench 2>&1 | tail -8 | tee -a "$OUT"
  cp -a "$BIN"/libggml-cuda.so* "$DEST/"
  [ -x "$BIN/llama-bench" ] && cp -a "$BIN/llama-bench" "$DEST/"
}

restore() {
  git -C "$LLAMA" checkout -- \
    ggml/src/ggml-cuda/mmvq.cu \
    ggml/src/ggml-cuda/vecdotq.cuh
}

echo "BONSAI=$BONSAI" | tee -a "$OUT"
restore
rebuild_install
bench "A_baseline_rpb4"

# B: Ampere GENERIC Q1_0 nwarps 4→2
python3 - <<'PY'
from pathlib import Path
p = Path("/home/sky/Desktop/YodiaV2/publish-staging/yodia-smart-router/engine/third_party/llama.cpp/ggml/src/ggml-cuda/mmvq.cu")
t = p.read_text()
old = """    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
"""
new = """    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
                if (type == GGML_TYPE_Q1_0) return 2;
                return 4;
            case 2:
            case 3:
            case 4:
                return 4;
"""
assert old in t, "nwarps anchor missing"
p.write_text(t.replace(old, new, 1))
print("patched nwarps=2 for Q1_0")
PY
rebuild_install
bench "B_q1_nwarps2"

# C: force MMQ for Q1_0 tg (ne11<=1)
restore
python3 - <<'PY'
from pathlib import Path
p = Path("/home/sky/Desktop/YodiaV2/publish-staging/yodia-smart-router/engine/third_party/llama.cpp/ggml/src/ggml-cuda/mmvq.cu")
t = p.read_text()
old = """bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
"""
new = """bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    if (type == GGML_TYPE_Q1_0 && ne11 <= 1) {
        return false; // A/B: MMQ instead of MMVQ for single-token decode
    }
"""
assert old in t, "force-mmq anchor missing"
p.write_text(t.replace(old, new, 1))
print("patched force-mmq for Q1_0")
PY
rebuild_install
bench "C_force_mmq_q1"

# D: hoist y-loads across rows_per_block for Q1_0 (see patch file applied next)
restore
echo "D applied by companion python after this script stage" | tee -a "$OUT"

echo "Partial DONE (A-C). Apply y-hoist separately." | tee -a "$OUT"
cat "$OUT" | grep -E '^===|tg256'
