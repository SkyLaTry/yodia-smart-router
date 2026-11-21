# Yodia desktop integration

How the **Yodia** desktop installs and updates this Smart Router.
Standalone harness users can ignore this file — see [INSTALL.md](./INSTALL.md).

## Install paths

Yodia prefers a local staging checkout when present, otherwise:

```text
git clone https://github.com/SkyLaTry/yodia-smart-router
npm ci && npm run build
```

Managed app tree: `{app_data}/yodia-smart-router/app/`  
PATH shim: `~/.local/bin/yodia-smart-router` (+ `ysr`) → `dist/router/src/cli.js`

ExactPath uses Yodia’s managed `llama-server` until an optional engine Release
URL is configured (see below).

## Updates

| Surface | Check | Apply |
|---------|--------|--------|
| **Yodia** | IPC `yodia_smart_router_check_update` | Providers / onboarding **Update** |
| **Standalone** | `yodia-smart-router update --check` | `yodia-smart-router update` |

Only **origin-ahead** counts as an update for the standalone CLI.

## Context contract with Yodia

| Floor | Meaning |
|-------|---------|
| **65 536** (`HARNESS_CTX_FLOOR`) | Agent preference — ExactPath aims here first |
| **8 192** (`PHYSICAL_CTX_FLOOR`) | Absolute viable floor after health/OOM step-down |

- Live ExactPath ≥8 192 is **viable**. Yodia soft-accepts settled host-max below 65k (e.g. ~49k) with a sticky notice + **Try higher** (force-reload latch).
- Env: `YSR_CTX_STEP_DOWN` / `YSR_CTX_STEP_DOWN_MAX` (default **12**) / `YSR_HEALTH_HUNG_MS` / `YSR_ENSURE_WALL_MS` (default **300s**).
- Stale bench `YSR_CTX_CAP` &lt;65 536 is healed/ignored when the GGUF can do ≥65k (`heal_router_env_stale_ctx_cap`).

## Optional engine Release assets

Set in Yodia’s `.env` (not in this repo):

```bash
VITE_YODIA_SMART_ROUTER_REPO=SkyLaTry/yodia-smart-router
# Optional after uploading ysr-engine-*.tar.gz (+ .sha256) to a Release:
# VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE=https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download
```

Leave `ENGINE_RELEASE` unset to keep using managed llama-server under
`{app_data}/bin/` (symlinked into `~/.yodia-smart-router/bin/`).

## Runtime layout

```
node …/cli.js serve          → OpenAI-compat :18765
  └── llama-server (on demand) → ExactPath UDS (Linux/macOS) or TCP (Windows)
        (~/.yodia-smart-router/engine.sock; YSR_ENGINE_TCP=1 or win32 → :18766)
```

User home / owned GGUF cache: `~/.yodia-smart-router/`  
Peer LMS/Ollama paths stay path-registered until adopted (≥7 days + disk).

## Online (optional)

```bash
YSR_ONLINE_ENABLED=1
YSR_ONLINE_BASE_URL=https://openrouter.ai/api/v1
YSR_ONLINE_API_KEY=…
YSR_ONLINE_MODEL=recursive/flint-v1.0:free
# YSR_ONLINE_HTTP_REFERER / YSR_ONLINE_APP_TITLE for OpenRouter attribution
```

## Uninstall / factory reset (Yodia)

| Action | `{app_data}/yodia-smart-router/` | `~/.yodia-smart-router/` |
|--------|----------------------------------|---------------------------|
| Factory reset | Deleted | **Kept** |
| Uninstall Yodia | Deleted | **Deleted** |

Harness homes (`~/.hermes`, `~/.evo`, …) stay untouched.
