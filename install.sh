#!/usr/bin/env bash
# Plugin-style installer: build router + sync provider into any supported harness.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
HARNESS=""
PORT="${YSR_PORT:-18765}"
HOME_DIR=""

usage() {
  cat <<EOF
Usage: ./install.sh --harness <evo|pi|prime|hermes|openclaw|opencode|claude> [--home DIR] [--port N]

Installs / refreshes the Yodia Smart Router provider so Engine models appear
in the harness model picker. Then start the router:

  YSR_DISABLE_THINKING=1 npm run serve

EVO example:
  ./install.sh --harness evo
  # In EVO: /model → yodia-smart-router → engine/Bonsai-27B-Q1_0

Windows PATH install (CMD / PowerShell, no Git Bash required):
  powershell -NoProfile -ExecutionPolicy Bypass -File .\\install.ps1
  # Shims: %LOCALAPPDATA%\\yodia-smart-router\\bin\\{ysr,yodia-smart-router}.cmd
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --harness) HARNESS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --home) HOME_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

[[ -n "$HARNESS" ]] || { usage; exit 1; }

cd "$ROOT"
npm install --silent
npm run build

export YSR_PORT="$PORT"
node dist/router/src/cli.js models import-lms >/dev/null 2>&1 || true

SYNC_ARGS=(harness sync "$HARNESS")
if [[ -n "$HOME_DIR" ]]; then
  SYNC_ARGS+=(--home "$HOME_DIR")
fi
node dist/router/src/cli.js "${SYNC_ARGS[@]}"

echo ""
echo "Installed provider yodia-smart-router for harness=$HARNESS"
echo "Start router:  YSR_DISABLE_THINKING=1 YSR_PORT=$PORT node $ROOT/dist/router/src/cli.js serve"
echo "Re-sync later: node $ROOT/dist/router/src/cli.js harness sync $HARNESS"
