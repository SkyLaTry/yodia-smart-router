# Install (harness plugin)

Yodia Smart Router is a **portable provider plugin**: OpenAI-compatible HTTP
(`:18765`) + stdio MCP. The Yodia desktop also seeds it as a first-class local
AI provider (`yodia_smart_router`) beside LM Studio / Ollama — **Install** clones
`VITE_YODIA_SMART_ROUTER_REPO` (or builds this staging tree), then Start runs
`serve`. ExactPath reuses Yodia’s managed llama-server until an engine release
URL is configured. See `docs/YODIA-SMART-ROUTER.md`.

## One-shot install

```bash
cd publish-staging/yodia-smart-router
./install.sh --harness evo          # also: pi|prime|hermes|openclaw|opencode|claude
```

This builds the router and writes the provider + Engine catalog models into
the harness home (EVO: `~/.evo/agent/models.json` + MCP).

## Run the router (required while using the provider)

```bash
npm run serve
# or: node dist/router/src/cli.js serve
# Optional: YSR_DISABLE_THINKING=1 to force thinking off for all GGUFs
```

Models **load on demand** into ExactPath (LMS-like: chat/`engine load` warms;
no default tinyllama preload). Idle unload defaults to **10 minutes**
(`YSR_IDLE_UNLOAD_SEC=600`, or `~/.yodia-smart-router/router.env`).

## EVO usage

1. `./install.sh --harness evo`
2. Start router (above)
3. In EVO: `/model` → provider **yodia-smart-router** → e.g. `engine/Bonsai-27B-Q1_0`
4. After importing new GGUFs: `node dist/router/src/cli.js harness sync evo`

## Refresh after catalog changes

```bash
node dist/router/src/cli.js models import-lms
node dist/router/src/cli.js harness sync evo
```

## Prerequisites

- Node.js ≥ 20
- `llama-server` on PATH / `YSR_LLAMA_SERVER` / LM Studio backends on disk
- At least one GGUF (`models import-lms`, `models import`, or `models pull`)
