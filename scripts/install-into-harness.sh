#!/usr/bin/env bash
# Install Yodia Smart Router into a harness home (OpenAI provider + MCP when applicable).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${YSR_PORT:-18765}"
HARNESS=""
HOME_DIR=""

usage() {
  cat <<EOF
Usage: install-into-harness.sh --harness <evo|pi|prime|hermes|openclaw|opencode|claude> [--home DIR] [--port N]

Profiles live in harness/profiles/*.json. EVO/Pi/Prime patch models.json + mcp.json.
Hermes/OpenClaw/OpenCode/Claude write a drop-in snippet under the home dir.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --harness) HARNESS="$2"; shift 2 ;;
    --home) HOME_DIR="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown: $1"; usage; exit 1 ;;
  esac
done

[[ -n "$HARNESS" ]] || { usage; exit 1; }

case "$HARNESS" in
  evo)
    HOME_DIR="${HOME_DIR:-$HOME/.evo/agent}"
    exec "$ROOT/scripts/install-into-evo.sh" --home "$HOME_DIR" --port "$PORT" --root "$ROOT"
    ;;
  pi)
    HOME_DIR="${HOME_DIR:-$HOME/.pi/agent}"
    exec "$ROOT/scripts/install-into-evo.sh" --home "$HOME_DIR" --port "$PORT" --root "$ROOT"
    ;;
  prime)
    HOME_DIR="${HOME_DIR:-$HOME/.prime/agent}"
    exec "$ROOT/scripts/install-into-evo.sh" --home "$HOME_DIR" --port "$PORT" --root "$ROOT"
    ;;
  hermes|openclaw|opencode|claude)
    ;;
  *)
    echo "Unsupported harness: $HARNESS"; exit 1
    ;;
esac

PROFILE="$ROOT/harness/profiles/${HARNESS}.json"
[[ -f "$PROFILE" ]] || { echo "Missing profile $PROFILE"; exit 1; }

# Defaults from profile
if [[ -z "$HOME_DIR" ]]; then
  HOME_DIR="$(python3 -c "import json,os;print(json.load(open('$PROFILE'))['home'].replace('~', os.path.expanduser('~')))")"
fi

mkdir -p "$HOME_DIR"
SNIP="$HOME_DIR/yodia-smart-router.provider.json"
BASE="http://127.0.0.1:${PORT}/v1"
MCP_JS="$ROOT/dist/mcp/src/server.js"

python3 <<PY
import json, os
from pathlib import Path

harness = "$HARNESS"
home = Path("$HOME_DIR")
base = "$BASE"
mcp = "$MCP_JS"
port = "$PORT"
snip = {
    "name": "yodia-smart-router",
    "base_url": base,
    "api": "openai",
    "api_key": "local",
    "default_model": "ysr/auto",
    "mcp": {
        "command": "node",
        "args": [mcp],
        "env": {"YSR_PORT": port},
    },
}
path = home / "yodia-smart-router.provider.json"
path.write_text(json.dumps(snip, indent=2) + "\n")
print(f"Wrote {path}")

# Hermes: merge into config.yaml hint file
if harness == "hermes":
    hint = home / "yodia-smart-router.hermes.yaml"
    hint.write_text(f"""# Merge into Hermes model config
model:
  provider: custom
  base_url: {base}
  default: ysr/auto
  api_key: local
# MCP: hermes mcp add yodia-smart-router --command node --args {mcp}
""")
    print(f"Wrote {hint}")

if harness == "openclaw":
    hint = home / "yodia-smart-router.openclaw.json"
    hint.write_text(json.dumps({
        "providers": {"yodia-smart-router": {"baseUrl": base, "apiKey": "local"}},
        "mcpServers": {"yodia-smart-router": {"command": "node", "args": [mcp]}},
    }, indent=2) + "\n")
    print(f"Wrote {hint}")

if harness == "opencode":
    hint = home / "yodia-smart-router.opencode.json"
    hint.write_text(json.dumps({
        "provider": {"yodia-smart-router": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": base, "apiKey": "local"}}},
    }, indent=2) + "\n")
    print(f"Wrote {hint}")

if harness == "claude":
    hint = home / "yodia-smart-router.claude.md"
    hint.write_text(f"""# Claude Code — Yodia Smart Router

Add an OpenAI-compatible provider pointing at {base}
Model: ysr/auto
API key: local

MCP (claude mcp add):
  node {mcp}
""")
    print(f"Wrote {hint}")
PY

echo "Done. Start router: node $ROOT/dist/router/src/cli.js serve --port $PORT"
