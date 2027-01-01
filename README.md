<div align="center">

# Yodia Smart Router

### Local-first OpenAI-compatible proxy + Yodia Engine

**Apache-2.0** — the engine half of the Yodia license split  
(desktop is **AGPL-3.0-or-later**). Not the Yodia desktop app.

[Quick start](#quick-start) · [Desktop](#yodia-desktop) · [Docs](#docs) · [Update](#standalone-update) · [License](#license)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Release](https://img.shields.io/github/v/release/SkyLaTry/yodia-smart-router?style=flat-square&label=release)](https://github.com/SkyLaTry/yodia-smart-router/releases/latest)

</div>

---

## What it does

YSR sits in front of your local (and optional online) models and:

1. **Discovers** models on disk via LM Studio / Magnitude (GGUF import), optional live Ollama / LMS / llama.cpp peers, and the Yodia Engine cache  
2. **Scores & routes** each job — `ysr/auto` classifies intent (roleplay / coding / vision / tools / general) and picks per turn  
3. **Escalates online** only after a harness HITL confirm (session trust skips repeats after Accept)  
4. **Hosts Yodia Engine** — estimate-then-verify inference so oversize models can stream GPU→RAM→SSD without silent quality loss (`verified` mode)

Install into Hermes, OpenClaw, OpenCode, Claude Code, Pi, Prime Agent, or **EVO-AGENT** — or use it from **Yodia** Providers / onboarding.

| Related | Role |
|---------|------|
| [Yodia](https://github.com/SkyLaTry/Yodia) | Desktop installers + auto-update |
| `yodia-dev` (private) | Desktop contributor source |
| [evo-agent](https://github.com/SkyLaTry/evo-agent) | Default Yodia harness (Apache-2.0) |

---

## Quick start

No LM Studio / Ollama required for a smoke path:

```bash
npm install && npm run build
npm run serve                              # http://127.0.0.1:18765/v1
node dist/router/src/cli.js models pull-smoke   # TinyLlama → ~/.yodia-smart-router/models
# or: node dist/router/src/cli.js models pull 'https://…/model.gguf'
bash scripts/install-into-evo.sh           # optional — syncs model pickers (current EVO auto-detects; sync writes the legacy ~/.evo home)
```

Point your harness provider `base_url` at `http://127.0.0.1:18765/v1`.  
Keep sending model id **`ysr/auto`** (not a pinned `engine/*`) for smart auto to run.

Yodia Engine loads GGUFs via `ye-llama-server` (preferred) or stock `llama-server` ExactPath. Build the in-kernel binary with `./scripts/build-ye-llama.sh`. EstimatePath inside ggml is **opt-in** (`YSR_YE_ENABLE=1`) — see [engine/docs/ESTIMATE_HOOK.md](engine/docs/ESTIMATE_HOOK.md). Speculative `-md` is the default production speedup.

### Windows

Needs Node.js ≥ 20 on PATH (the installer checks; `git` only for the
auto-clone fallback — or run it from an extracted `yodia-smart-router-*-src.tar.gz`).

```powershell
.\install.ps1                 # stages the tree, builds, writes ysr.cmd shims + user PATH
ysr engine update             # engine binary from the release CDN (CUDA > Vulkan > CPU)
ysr serve                     # http://127.0.0.1:18765/v1
ysr models pull-smoke         # optional smoke model
```

Shims: `%LOCALAPPDATA%\yodia-smart-router\bin` · data home:
`%USERPROFILE%\.yodia-smart-router`. EVO detects a running router at
`127.0.0.1:18765` automatically — no EVO-side setup.

### Standalone binaries (no Node.js needed)

Every release also ships prebuilt `ysr` binaries (`ysr-linux-x64`,
`ysr-windows-x64.exe`, `ysr-darwin-arm64`, … each with a `.sha256`) —
compiled with Bun, zero runtime dependencies. Download one directly
(Linux x64 shown):

```sh
curl -fsSL -O https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download/ysr-linux-x64
curl -fsSL -O https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download/ysr-linux-x64.sha256
sha256sum -c ysr-linux-x64.sha256
chmod +x ysr-linux-x64 && ./ysr-linux-x64 serve   # http://127.0.0.1:18765/v1
```

Windows: download `ysr-windows-x64.exe` and verify with
`Get-FileHash ysr-windows-x64.exe -Algorithm SHA256`. Or let the EVO
**full-stack installer** set up router + GPU-matched engine + autostart in
one command (from `SkyLaTry/evo-agent`):

```powershell
# Windows (PowerShell)
irm https://github.com/SkyLaTry/evo-agent/releases/latest/download/install-fullstack.ps1 | iex
```

```sh
# Linux / macOS (bash)
curl -fsSL https://github.com/SkyLaTry/evo-agent/releases/latest/download/install-fullstack.sh | bash
```

### Prism PQ2 / Flint notes

- **PQ2_0 / PTQ1_0** (Prism-private ggml) need a PrismML `llama-server` — set `YSR_LLAMA_SERVER` (common: `~/.yodia-smart-router/bin/prism-llama-server`). Stock ExactPath refuses the type.
- **Flint** + Jinja `\xHH` chat templates: YSR probes caps, fails closed without `llama_model_flint` (override `YSR_FLINT_ALLOW_WEAK=1`), and salvages leaked `<tool_call>` / think into OpenAI fields. Details: [CHANGELOG.md](./CHANGELOG.md) · [docs/DESKTOP-INTEGRATION.md](./docs/DESKTOP-INTEGRATION.md).

### Context / ExactPath load

- Prefer the agent floor **`HARNESS_CTX_FLOOR` = 65 536** when the GGUF and host can health it.
- On health hang or KV OOM, ExactPath steps down a **dense ladder** (61k→57k→53k→49k→…→**`PHYSICAL_CTX_FLOOR` = 8 192**).
- Defaults: `YSR_CTX_STEP_DOWN_MAX=12`, `YSR_ENSURE_WALL_MS=300000`, `YSR_HEALTH_HUNG_MS=25000`. Disable with `YSR_CTX_STEP_DOWN=0`.
- **Yodia** soft-accepts a settled host-max ≥8 192 below 65k (sticky notice + **Try higher**), instead of thrashing upgrade reloads.
- Stale bench `YSR_CTX_CAP` &lt;65 536 is healed/ignored when the GGUF can do ≥65k.

---

## Engine self-test

```bash
npm run test:engine
# or: node dist/router/src/cli.js engine test <catalog-id>
```

Starts ExactPath, prefetches, warms first token, chats, then prints tok/s, context, GPU/RAM layer offload, VRAM delta, speculative draft, and peer health.  
Full JSON: `~/.yodia-smart-router/benches/engine-self-test.json`.

---

## Yodia desktop

In Yodia’s `.env` (agents cannot edit it):

```bash
VITE_YODIA_SMART_ROUTER_REPO=SkyLaTry/yodia-smart-router
# Optional — after engine Release assets exist on this repo:
# VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE=https://github.com/SkyLaTry/yodia-smart-router/releases/latest/download
```

Leave `ENGINE_RELEASE` **unset** to reuse Yodia’s managed `llama-server`. When set, Yodia prefers downloaded `ysr-engine-{os}-{arch}-{accel}.tar.gz` (+ `.sha256`) and falls back to managed binaries if the download fails.

**Engine Release assets** (current: **`v0.1.11`**):

| OS | Artifacts |
|----|-----------|
| Linux | `ysr-engine-linux-x64-{cpu,vulkan}.tar.gz` (+ `.sha256`) |
| Windows | `ysr-engine-win-x64-{cpu,vulkan,cuda}.tar.gz` (+ `.sha256`) |

Yodia Providers / onboarding show **Update** when a managed tree is behind staging or `origin`.  
Details: [docs/DESKTOP-INTEGRATION.md](./docs/DESKTOP-INTEGRATION.md).

For those looking for the companion App: install **[Yodia](https://github.com/SkyLaTry/Yodia/releases/latest)** — YSR is optional infrastructure.

---

## Standalone update

From a git clone (after `npm run build`):

```bash
node dist/router/src/cli.js update --check   # exit 2 if origin is ahead
node dist/router/src/cli.js update           # git pull --ff-only + npm ci/build
```

Only **origin-ahead** counts as an update. Ollama / LM Studio update themselves — Yodia never drives those.

---

## Docs

| Doc | Purpose |
|-----|---------|
| [INSTALL.md](docs/INSTALL.md) | Harness install matrix |
| [DESKTOP-INTEGRATION.md](docs/DESKTOP-INTEGRATION.md) | Yodia clone / Update / engine Release |
| [ENGINE-THESIS.md](docs/ENGINE-THESIS.md) | Estimate / verify / exact quality law |
| [ENGINE-RESEARCH.md](docs/ENGINE-RESEARCH.md) | Competitive landscape |
| [ENGINE-ROADMAP.md](docs/ENGINE-ROADMAP.md) | Milestones |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System layout |

## Security

See [SECURITY.md](SECURITY.md) for private vulnerability reporting.

## License

**Apache-2.0** — [LICENSE](LICENSE) · [NOTICE.md](NOTICE.md)

Engine half of the Yodia license split (desktop is **AGPL-3.0-or-later**).  
llama.cpp / ExactPath baselines remain MIT when vendored under `engine/third_party/` — see NOTICE.

---

<div align="center">

**Yodia Smart Router** · Apache-2.0 · Optional local engine for [Yodia](https://github.com/SkyLaTry/Yodia)

[Releases](https://github.com/SkyLaTry/yodia-smart-router/releases/latest) · [Desktop integration](docs/DESKTOP-INTEGRATION.md) · [Security](SECURITY.md)

</div>
