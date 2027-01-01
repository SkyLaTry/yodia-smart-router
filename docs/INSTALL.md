# Install (harness plugin)

Yodia Smart Router is a **portable provider plugin**: OpenAI-compatible HTTP
(`:18765`) + stdio MCP. The Yodia desktop also seeds it as a first-class local
AI provider (`yodia_smart_router`) beside LM Studio / Ollama — see
[DESKTOP-INTEGRATION.md](./DESKTOP-INTEGRATION.md).

## One-shot install (harness plugin)

From this repository root (Linux / macOS / Git Bash):

```bash
./install.sh --harness evo          # also: pi|prime|hermes|openclaw|opencode|claude
```

This builds the router and writes the provider + Engine catalog models into
the harness home (legacy EVO: `~/.evo/agent/models.json` + MCP; the current
EVO discovers the router automatically — see [EVO usage](#evo-usage)).

### Windows PATH install (standalone CMD)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
# Optional harness sync:
#   .\install.ps1 -Harness evo
```

Layout (Hermes-style):

- Tree: `%LOCALAPPDATA%\yodia-smart-router\app`
- Shims on User PATH: `%LOCALAPPDATA%\yodia-smart-router\bin\ysr.cmd` (+ `yodia-smart-router.cmd`)
- Data home: `%USERPROFILE%\.yodia-smart-router`

Open a new terminal, then `ysr engine update` (fetches the matching engine
binary from the release CDN — CUDA > Vulkan > CPU by GPU), `ysr serve` and
optionally `ysr models pull-smoke`. `ysr update --check` checks the router
itself. EVO detects a running router at `127.0.0.1:18765` automatically —
no EVO-side setup.

`package.json` also exposes npm bins `ysr` and `yodia-smart-router` after
`npm link` / global install.

## Run the router (required while using the provider)

```bash
npm install && npm run build
npm run serve
# or: node dist/router/src/cli.js serve
# or (after install.ps1 / PATH shim): ysr serve
# Optional: YSR_DISABLE_THINKING=1 to force thinking off for all GGUFs
```

Models **load on demand** into ExactPath (LMS-like: chat/`engine load` warms;
no default tinyllama preload). Idle unload defaults to **10 minutes**
(`YSR_IDLE_UNLOAD_SEC=600`, or `~/.yodia-smart-router/router.env`).

## EVO usage

Current EVO (OpenCode-lineage, config in `~/.config/evo`) discovers YSR
automatically — no sync step:

1. Start the router (above) — it listens on `:18765`
2. In EVO: `/model` → provider **yodia-smart-router** → e.g. `engine/<your-gguf-id>`

`harness sync evo` / `install-into-evo.sh` write the legacy Prime-lineage
home (`~/.evo/agent/models.json`) and apply only to older EVO installs. The
other harness targets (pi/prime/hermes/openclaw/opencode/claude) are
unchanged.

## Refresh after catalog changes

```bash
node dist/router/src/cli.js models import-lms
node dist/router/src/cli.js harness sync evo
```

## Optional online (OpenRouter example)

```bash
export YSR_ONLINE_ENABLED=1
export YSR_ONLINE_BASE_URL=https://openrouter.ai/api/v1
export YSR_ONLINE_API_KEY=…          # your key — never commit
export YSR_ONLINE_MODEL=recursive/flint-v1.0:free
```

## Prerequisites

- Node.js ≥ 20
- `llama-server` on PATH / `YSR_LLAMA_SERVER` / LM Studio backends on disk
- At least one GGUF (`models import-lms`, `models import`, or `models pull`)

## Context / ExactPath env

| Variable | Default | Meaning |
|----------|---------|---------|
| `YSR_ENGINE_CTX` | `power` | `power`/`max` = VRAM-fit; `min` = 65k agent preference |
| `YSR_JOB_FLOOR_CTX` | `65536` | Job/harness floor (clamped to GGUF max) |
| `YSR_CTX_CAP` | unset | Optional hard cap; stale &lt;65k healed when GGUF ≥65k |
| `YSR_CTX_STEP_DOWN` | on | Set `0` to disable health/OOM step-down |
| `YSR_CTX_STEP_DOWN_MAX` | `12` | Dense ladder rungs toward physical floor **8192** |
| `YSR_HEALTH_HUNG_MS` | `25000` | Mute `/health` → kill attempt |
| `YSR_ENSURE_WALL_MS` | `300000` | Total ensure wall clock |

Yodia soft-accepts settled host-max ≥8192 below 65k — see [DESKTOP-INTEGRATION.md](./DESKTOP-INTEGRATION.md).

