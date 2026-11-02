#!/usr/bin/env bash
# Fetch ggml-org/llama.cpp as ExactPath baseline (optional submodule / shallow clone).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/engine/third_party/llama.cpp"
MODE="${1:-shallow}"

if [[ -d "$DEST/.git" || -f "$DEST/CMakeLists.txt" ]]; then
  echo "llama.cpp already present at $DEST"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
case "$MODE" in
  submodule)
    git -C "$ROOT" submodule add https://github.com/ggml-org/llama.cpp.git engine/third_party/llama.cpp || \
      git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$DEST"
    ;;
  shallow|*)
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$DEST"
    ;;
esac

echo "Cloned ExactPath baseline → $DEST"
echo "See engine/docs/ESTIMATE_HOOK.md for EstimatePath integration points."
