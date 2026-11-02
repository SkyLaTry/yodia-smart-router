#!/usr/bin/env bash
# Attribute per-token decode cost to individual CUDA kernels.
#
# --cuda-graph-trace=node is mandatory, not a refinement: llama.cpp captures the
# whole decode step into one CUDA graph, and at nsys's default `graph`
# granularity every replay collapses into a single entity, leaving only the
# handful of warmup tokens visible as individual kernels.
#
# llama-bench is the target rather than llama-server because it runs a fixed
# workload and exits.
#
# Usage: scripts/profile-decode.sh <model.gguf> [n_tokens]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/engine/third_party/llama.cpp/build-cuda/bin"
M="${1:?usage: profile-decode.sh <model.gguf> [n_tokens]}"
N="${2:-64}"
OUT=/tmp/decode-prof

if [ ! -x "$BIN/llama-bench" ]; then
  echo "missing $BIN/llama-bench - build with:" >&2
  echo "  cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \\" >&2
  echo "    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}"
rm -f "$OUT".nsys-rep "$OUT".sqlite

nsys profile \
  --output "$OUT" \
  --force-overwrite true \
  --trace=cuda \
  --cuda-graph-trace=node \
  --sample=none \
  --cpuctxsw=none \
  "$BIN/llama-bench" -m "$M" -ngl 99 -fa on -p 0 -n "$N" -r 1 \
  > /tmp/profile-decode-run.log 2>&1

grep -E 'tg[0-9]+|^build:' /tmp/profile-decode-run.log || true

echo ""
echo "=== kernels (divide Total Time by decode passes for per-token cost) ==="
echo "    passes = gated_delta_net instances / SSM layers, or flash_attn / KV layers"
nsys stats --report cuda_gpu_kern_sum --format csv "$OUT".nsys-rep 2>/dev/null | head -30

echo ""
echo "=== CUDA API (cudaGraphLaunch count should track token count) ==="
nsys stats --report cuda_api_sum --format csv "$OUT".nsys-rep 2>/dev/null | head -12
