#!/usr/bin/env bash
# Install the self-built CUDA llama.cpp as the router's managed engine.
#
# The resolver probes $YSR_HOME/bin first and puts the binary's own directory on
# LD_LIBRARY_PATH, so the shared objects must sit beside the binary.
#
# Build first (apply ExactPath CUDA patches, then compile):
#   cd engine/third_party/llama.cpp
#   git apply ../../patches/q1_0-mmvq-rpb4-yhoist-ldg.patch   # if clean tree
#   cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm> \
#     -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
#   # After editing mmvq.cu / vecdotq.cuh, force: rm -f build-cuda/.../mmvq.cu.o
#   cmake --build build-cuda -j --target llama-server llama-bench
#   ../../scripts/install-engine-cuda.sh
#
# Never `git checkout -- mmvq.cu` without re-applying patches — the Q1_0
# rows_per_block=4 + y-hoist work lives as a working-tree patch.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/engine/third_party/llama.cpp/build-cuda/bin"
DEST="${YSR_HOME:-$HOME/.yodia-smart-router}/bin"

[ -x "$SRC/llama-server" ] || { echo "no build at $SRC - see header" >&2; exit 1; }

mkdir -p "$DEST"
cp -a "$SRC/llama-server" "$DEST/"
cp -a "$SRC"/*.so* "$DEST/"
[ -x "$SRC/llama-bench" ] && cp -a "$SRC/llama-bench" "$DEST/"

echo "installed to $DEST"
LD_LIBRARY_PATH="$DEST" "$DEST/llama-server" --version 2>&1 | head -3
