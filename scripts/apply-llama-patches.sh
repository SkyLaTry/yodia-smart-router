#!/usr/bin/env bash
# Idempotently apply the ExactPath CUDA patches in engine/patches/ to the
# vendored llama.cpp tree (engine/third_party/llama.cpp, gitignored).
#
#   scripts/fetch-llama-cpp.sh            # clone the baseline first
#   scripts/apply-llama-patches.sh        # apply every patch that fits
#
# A patch that is already applied is skipped; a patch that no longer applies is
# reported and leaves the tree untouched. Build with the cmake lines in
# engine/patches/README.md, then scripts/install-engine-cuda.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="$ROOT/engine/third_party/llama.cpp"
PATCHES="$ROOT/engine/patches"

[ -f "$LLAMA/CMakeLists.txt" ] || { echo "no llama.cpp tree at $LLAMA - run scripts/fetch-llama-cpp.sh" >&2; exit 1; }

cd "$LLAMA"
for p in "$PATCHES"/*.patch; do
  name="$(basename "$p")"
  if git apply --reverse --check "$p" 2>/dev/null; then
    echo "skip  $name (already applied)"
  elif git apply --check "$p" 2>/dev/null; then
    git apply "$p"
    echo "apply $name"
  else
    echo "CONFLICT $name - resolve manually" >&2
    exit 1
  fi
done
echo "done. Force-rebuild the CUDA objects after changing mmvq.cu / fattn*:"
echo "  rm -f build-cuda/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/{mmvq,fattn}.cu.o"
