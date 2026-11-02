#!/usr/bin/env bash
# Build ye-llama-server = llama.cpp ExactPath + in-kernel EstimatePath hook.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="$ROOT/engine/third_party/llama.cpp"
OUT="${YSR_HOME:-$HOME/.yodia-smart-router}/bin"
BUILD="$ROOT/engine/build-ye-llama"

if [[ ! -f "$LLAMA/CMakeLists.txt" ]]; then
  echo "Fetching llama.cpp…"
  bash "$ROOT/scripts/fetch-llama-cpp.sh" shallow
fi

# Ensure YE hook patch markers exist (idempotent apply helper)
if ! grep -q 'GGML_YE_ESTIMATE' "$LLAMA/ggml/src/ggml-cpu/ggml-cpu.c"; then
  echo "ERROR: YE hook missing from ggml-cpu.c — re-apply patches from engine/patches/"
  exit 1
fi

mkdir -p "$OUT" "$BUILD"
# CPU-only by default (Vulkan needs SPIRV-Headers). Set YE_VULKAN=ON to try.
VK="${YE_VULKAN:-OFF}"

echo "Configuring ye-llama (GGML_YE_ESTIMATE=ON, GGML_VULKAN=$VK)…"
cmake -S "$LLAMA" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_YE_ESTIMATE=ON \
  -DYE_ENGINE_ROOT="$ROOT/engine" \
  -DGGML_NATIVE=ON \
  -DGGML_VULKAN="$VK" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DGGML_BACKEND_DL=OFF

echo "Building llama-server…"
cmake --build "$BUILD" --target llama-server -j"$(nproc)"

BIN="$BUILD/bin/llama-server"
if [[ ! -x "$BIN" ]]; then
  BIN="$(find "$BUILD" -name llama-server -type f -executable | head -1)"
fi

# Install binary + shared libs (llama.cpp builds a thin driver + .so set)
LIBDIR="$OUT/ye-llama-lib"
mkdir -p "$LIBDIR"
cp -a "$BUILD/bin"/*.so* "$LIBDIR/" 2>/dev/null || true
cp -f "$BIN" "$LIBDIR/ye-llama-server.bin"
chmod +x "$LIBDIR/ye-llama-server.bin"

# Thin launcher with RPATH / LD_LIBRARY_PATH so it survives without build/
cat > "$OUT/ye-llama-server" <<'EOF'
#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
LIB="$ROOT/ye-llama-lib"
export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$LIB/ye-llama-server.bin" "$@"
EOF
chmod +x "$OUT/ye-llama-server"
cp -f "$OUT/ye-llama-server" "$OUT/llama-server"

echo "Installed:"
echo "  $OUT/ye-llama-server  (launcher)"
echo "  $LIBDIR/  (libs + binary)"
echo "Set YSR_LLAMA_SERVER=$OUT/ye-llama-server (auto-preferred by router)."
echo "Runtime: GGML_YE_ESTIMATE=1 YSR_QUALITY_MODE=calibrated|verified|turbo"
