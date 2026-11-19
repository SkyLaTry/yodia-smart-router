# Yodia Smart Router + Yodia Engine

**Apache-2.0** — engine half of the Yodia license split (desktop is AGPL). Install into Hermes, OpenClaw,
OpenCode, Claude Code, Pi, Prime Agent, or **EVO-AGENT**.

Local-first OpenAI-compatible proxy that:

1. Discovers models already on disk via LM Studio (on-disk GGUF import),
   optional live Ollama/LMS/llama.cpp HTTP peers, and the Yodia Engine cache.
   TurboQuant is an optional OpenAI-compat peer probe only (not an Engine backend).
2. Scores and routes each job to the best local candidate (with optimal load plan).
   **`ysr/auto`** classifies intent (roleplay / coding / vision / tools / general) and
   picks per turn — local Engine preferred for chat/roleplay; coding-tagged GGUF
   or optional `YSR_ONLINE_*` for coding/tools. First online hop needs HITL once
   per serve session, then trusted. Clients must keep sending `ysr/auto` (not a
   pinned `engine/*`) for smart auto to run.
3. Escalates to online APIs only after a harness HITL tool confirm (session trust
   skips repeats after Accept for auto-routed online)
4. Hosts **Yodia Engine** — estimate-then-verify inference so oversize models can
   stream through GPU→RAM→SSD without silent quality loss (`verified` mode)

## Quick start (no LM Studio / Ollama required)

```bash
npm install && npm run build
npm run serve                              # http://127.0.0.1:18765/v1
node dist/router/src/cli.js models pull-smoke   # download TinyLlama into ~/.yodia-smart-router/models
# or: node dist/router/src/cli.js models pull 'https://…/model.gguf'
bash scripts/install-into-evo.sh
```

Yodia Engine loads GGUFs via `ye-llama-server` (preferred) or stock `llama-server`
ExactPath. Build the in-kernel binary with `./scripts/build-ye-llama.sh`.
EstimatePath inside ggml is **opt-in** (`YSR_YE_ENABLE=1`) — see
[engine/docs/ESTIMATE_HOOK.md](engine/docs/ESTIMATE_HOOK.md). Speculative `-md`
is the default production speedup.

Point your harness provider `base_url` at `http://127.0.0.1:18765/v1`.

### Prism PQ2 / Flint notes

- **PQ2_0 / PTQ1_0** (Prism-private ggml 142/143 — e.g. Ternary-Bonsai peer LMS packs)
  need a PrismML `llama-server`. Set `YSR_LLAMA_SERVER` to that binary (common local
  path: `~/.yodia-smart-router/bin/prism-llama-server`). Stock ExactPath / LMS backends
  refuse the type; YSR fails fast instead of stepping context.
- **Flint** + Jinja `\xHH` chat templates (LMS 0.4.28 / llama.cpp `#30928`/`#30929`):
  YSR probes binary caps, **fails closed** without `llama_model_flint` (override
  `YSR_FLINT_ALLOW_WEAK=1`), detects glm47-style XML tools, launches ExactPath
  with `--jinja` (+ `--reasoning-format deepseek` when thinking markers exist),
  and salvages leaked `<tool_call>` / think into OpenAI fields. Online OpenRouter:
  `YSR_ONLINE_*` with `recursive/flint-v1.0:free` — see [CHANGELOG.md](./CHANGELOG.md)
  and [docs/DESKTOP-INTEGRATION.md](./docs/DESKTOP-INTEGRATION.md).

  vLLM’s `--tool-call-parser glm47` / `--reasoning-parser glm47` map to that
  ExactPath stack (llama-server has no `glm47` CLI value).

## Engine self-test

```bash
npm run test:engine
# or: node dist/router/src/cli.js engine test <catalog-id>
```

Starts ExactPath, prefetches, warms first token, chats, then prints tok/s,
context, GPU/RAM layer offload, VRAM delta, speculative draft, and peer health.
Full JSON: `~/.yodia-smart-router/benches/engine-self-test.json`.

## Docs

- [INSTALL.md](docs/INSTALL.md) — harness install matrix
- [DESKTOP-INTEGRATION.md](docs/DESKTOP-INTEGRATION.md) — Yodia desktop clone / Update / engine Release
- [ENGINE-THESIS.md](docs/ENGINE-THESIS.md) — estimate / verify / exact quality law
- [ENGINE-RESEARCH.md](docs/ENGINE-RESEARCH.md) — competitive landscape
- [ENGINE-ROADMAP.md](docs/ENGINE-ROADMAP.md) — milestones
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — system layout

## Yodia desktop install

Set in Yodia’s `.env` (agents cannot edit it):

```bash
VITE_YODIA_SMART_ROUTER_REPO=SkyLaTry/yodia-smart-router
# Optional after engine Release assets exist:
# VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE=https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download
```

Leave `ENGINE_RELEASE` **unset** to reuse Yodia’s managed `llama-server`. When set,
Yodia prefers downloaded `ysr-engine-{os}-{arch}-{accel}.tar.gz` (+ `.sha256`) and
falls back to managed binaries if the download fails.

Yodia Providers / onboarding show **Update** when a managed tree is behind
staging or `origin` (IPC `yodia_smart_router_check_update` / `_update`).
Details: [docs/DESKTOP-INTEGRATION.md](docs/DESKTOP-INTEGRATION.md).

## Standalone update

From a git clone of this repo (after `npm run build`):

```bash
node dist/router/src/cli.js update --check   # exit 2 if origin is ahead
node dist/router/src/cli.js update           # git pull --ff-only + npm ci/build
```

Only **origin-ahead** counts as an update (local commits ahead of origin do not).
Ollama / LM Studio update themselves — Yodia never drives those.

## Security

See [SECURITY.md](SECURITY.md) for private vulnerability reporting.

## License

**Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

Engine half of the Yodia license split (desktop is **AGPL-3.0-or-later**).
llama.cpp / ExactPath baselines remain MIT when vendored under
`engine/third_party/` — see NOTICE.
