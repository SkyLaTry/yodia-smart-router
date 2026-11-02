#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
npm install
npm run build
if command -v cmake >/dev/null 2>&1; then
  cmake -S engine -B engine/build && cmake --build engine/build
  ./engine/build/ye_bench_skeleton || true
fi
echo "Dev setup OK. Run: npm run serve"
