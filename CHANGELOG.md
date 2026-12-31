# Changelog

## [Unreleased]

### Added
- **Magnitude peer model store:** `~/.magnitude/models` is scanned by path like LM Studio (`models import-magnitude`; skip with `YSR_SCAN_MAGNITUDE=0`). No copy, and the Magnitude service is never spawned or touched.
- **Adaptive ngram speculation width:** the ngram draft width follows the measured acceptance ratio across launches (`adaptiveNgramWidth` in `router/src/engineLaunch.ts`, persisted in `~/.yodia-smart-router/spec-feedback.json`; `YSR_NGRAM_WIDTH` overrides). Runtime turn timings are captured in `router/src/forward.ts` so the loop closes without a self-test.
- **FA q8-dequant MMA kernel patch** (`engine/patches/fa-mma-q8-dequant.patch`): flash-attention MMA prefill on q8_0 K/V dequantizes per tile, removing the 1 GiB f16 K/V workspace that blocked 1M context on 24 GiB cards. Scoped default for sm_86 / D=128 / GQA 16:1; `scripts/apply-llama-patches.sh` applies it idempotently.

## [0.1.11] - 2026-12-13

### Fixed
- **Soft residency recurse:** model-max `jobFloor` (e.g. 262k) no longer lifts `nextCap` above the soft ceiling — that infinite-recursed in `planExactPath` and returned HTTP 500 `Maximum call stack size exceeded` on engine load. Clamp via `softJobFloor` + same-cap termination.

## [0.1.10] - 2026-12-12

### Fixed
- **Post-stop VRAM reclaim:** after `stopEngine()`, ExactPath waits for nvidia-smi free to recover and credits total VRAM when free stays poisoned (&lt;45%). Stops reload thrash that planned `-ngl 0` / all-RAM (~1 tok/s) against free≈3 GiB while the dying GPU resident still held the card. Override with `YSR_ALLOW_CPU_WEIGHT_DUMP=1`.
- **Soft mid-ladder context (not 65k/85k, not razor 262k):** power grow prefers ~131k–174k (`YSR_CTX_SOFT_TARGET`); pack max GPU layers under that window. Tighter margins: 512 MiB VRAM headroom + plan scratch at ubatch 64.
- **GPU probe never CPU-only on host inject / device nodes:** honor `YSR_VRAM_GB` + `YSR_GPU_NAME` as CUDA; detect `/dev/nvidia0` and DRM render/card when nvidia-smi/vulkaninfo miss; unknown discrete GPU gets an 8 GiB VRAM floor (`vramSource: device`) so ExactPath does not plan `-ngl 0`.

## [0.1.9] - 2026-11-28

### Fixed
- **`ysr/auto` advertised context:** use live ExactPath `n_ctx` (else harness floor 65k), never max(catalog) GGUF window — harness TUIs were showing ~25% while the engine correctly 400'd at the loaded window.
- Response headers now include `x-ysr-context-window` alongside `x-ysr-route` so agents can show accurate context %.
- **`/v1/models` peer twins:** when both `Foo` and `Foo-lms` (or `-ollama`) exist, advertise only the primary id. Catalog rows stay for path healing; harness UIs no longer list the same GGUF twice.

### Changed
- `ysr/auto` display name is `YSR auto` (tray clients show `YSR` + first 10 chars of the routed model).

## [0.1.8] - 2026-11-27

### Fixed
- **GPU residency under contended VRAM:** ExactPath no longer power-grows KV into an all-RAM `-ot` dump while keeping a fake `-ngl N` (~1 tok/s "timeouts" with `backend=cuda`). Prefer ≥`YSR_PREFER_GPU_WEIGHT_RATIO` (default **0.85**) on GPU and the mid ladder (**131k**) over clamping to 65k; all-RAM placement sets `ngl=0`.
- Honest placement when free VRAM is near zero (post-OOM / peer steal).

### Changed
- Docs: residency contract in AGENTS.md.



### Added
- **Flint / glm47-style ExactPath path:** `ggufLooksGlm47StyleTools` detection; fail-closed load without `llama_model_flint` (override `YSR_FLINT_ALLOW_WEAK=1`); launch log `chat-path: glm47-style tools…`; response salvage for leaked `<tool_call>` / `<think>` (`glm47Salvage`).
- **OpenRouter online:** attribution headers (`HTTP-Referer` / `X-OpenRouter-Title`) + passthrough of `x-generation-id` / rate-limit headers; docs example `YSR_ONLINE_MODEL=recursive/flint-v1.0:free`.
- In-repo [docs/DESKTOP-INTEGRATION.md](./docs/DESKTOP-INTEGRATION.md) for Yodia desktop clone / Update / optional engine Release.

### Fixed
- Prism-private **PQ2_0 / PTQ1_0** (ggml 142/143) GGUFs (e.g. Ternary-Bonsai peer LMS packs): preflight refuse on stock ExactPath, allow via Prism `YSR_LLAMA_SERVER`, no fake context step-down.
- LM Studio 0.4.28 parity for **Flint** + Jinja **`\xHH`**: probe `llama_model_flint` / hex-escape support (follows shell wrappers), needs-aware binary selection, sanitize + `--chat-template-file` when the binary lacks hex escapes.
- Capability scoring uses path-based Prism detection (does not treat `YSR_ALLOW_PRISM_PACKING=1` as “every peer is Prism”).
- Publish hygiene: remove accidental `docs/_t.md` test dump; portable script roots (`$HOME` / repo-relative); no owner machine absolute paths.

### Changed
- ExactPath load resolves llama-server **per GGUF needs** before launch; peer LMS backends can be scanned when managed binary cannot meet hard needs (`YSR_FORCE_LLAMA_SERVER=1` keeps the env pin).
- README / INSTALL point at in-repo docs only (no broken monorepo `../../docs/…` links).
- `package.json` `license` field set to `Apache-2.0` (still `"private": true` — GitHub source, not npm publish).
- **Soft-accept context ladder:** denser buckets below 65k; health/OOM step-down lands at `PHYSICAL_CTX_FLOOR` **8192** (not a hard 65k lock). Defaults `YSR_CTX_STEP_DOWN_MAX` **2→12**, `YSR_ENSURE_WALL_MS` **180→300s**. KV OOM log slices are not treated as fatal weight rejects so step-down can run. Yodia soft-accepts settled host-max with Try higher.
