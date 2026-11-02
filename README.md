# Yodia Smart Router + Yodia Engine

**Apache-2.0** — engine half of the Yodia license split (desktop is AGPL). Install into Hermes, OpenClaw,
OpenCode, Claude Code, Pi, Prime Agent, or **EVO-AGENT**.

Local-first OpenAI-compatible proxy that:

1. Discovers models already on disk via LM Studio (on-disk GGUF import),
   optional live Ollama/LMS/llama.cpp HTTP peers, and the Yodia Engine cache.
   TurboQuant is an optional OpenAI-compat peer probe only (not an Engine backend).
2. Scores and routes each job to the best local candidate (with optimal load plan)
3. Escalates to online APIs only after a harness HITL tool confirm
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

## Engine self-test (Bonsai + metrics)

```bash
npm run test:engine
# or: node dist/router/src/cli.js engine test Bonsai-27B-Q1_0
```

Starts ExactPath, prefetches, warms first token, chats, then prints tok/s,
context, GPU/RAM layer offload, VRAM delta, speculative draft, and peer health.
Full JSON: `~/.yodia-smart-router/benches/engine-self-test.json`.

## Docs

- [ENGINE-THESIS.md](docs/ENGINE-THESIS.md) — estimate / verify / exact quality law
- [ENGINE-RESEARCH.md](docs/ENGINE-RESEARCH.md) — competitive landscape
- [ENGINE-ROADMAP.md](docs/ENGINE-ROADMAP.md) — milestones
- [INSTALL.md](docs/INSTALL.md) — harness install matrix
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — system layout

## Yodia desktop install

Set `VITE_YODIA_SMART_ROUTER_REPO=SkyLaTry/yodia-smart-router` in Yodia’s `.env`
and rebuild. Leave `VITE_YODIA_SMART_ROUTER_ENGINE_RELEASE` **unset** — engine
tarball download is not implemented; Yodia symlinks its managed `llama-server`.

## License

**Proprietary free-to-install** — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

Not OSI open source. GitHub’s license detector will show **Other**
(`spdx_id: NOASSERTION`) because this is a custom license, not MIT/Apache/etc.
That is expected. SPDX id in-tree:
`LicenseRef-Yodia-Proprietary-Free-Use`.
