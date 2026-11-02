#!/usr/bin/env bash
# Install / refresh Smart Router provider + all Engine models into EVO (or Pi/Prime).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${YSR_PORT:-18765}"
HOME_DIR="${EVO_CODING_AGENT_DIR:-$HOME/.evo/agent}"
HARNESS="evo"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --home) HOME_DIR="$2"; shift 2 ;;
    --harness) HARNESS="$2"; shift 2 ;;
    --root) ROOT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: install-into-evo.sh [--home DIR] [--port N] [--harness evo|pi|prime]"
      exit 0
      ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

cd "$ROOT"
if [[ ! -f dist/router/src/cli.js ]]; then
  npm install
  npm run build
fi

export YSR_PORT="$PORT"
node dist/router/src/cli.js models import-lms >/dev/null 2>&1 || true
node dist/router/src/cli.js harness sync "$HARNESS" --home "$HOME_DIR"

echo ""
echo "Next:"
echo "  1. YSR_DISABLE_THINKING=1 node $ROOT/dist/router/src/cli.js serve --port $PORT"
echo "  2. In $HARNESS: /model → provider yodia-smart-router → pick Engine model (e.g. Bonsai)"
echo "  3. Models load on demand; idle unload after YSR_IDLE_UNLOAD_SEC (default 180)"
echo "  Agent home: $HOME_DIR"
