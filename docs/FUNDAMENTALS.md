# Engine fundamentals — status

Honest checklist against the thesis (`docs/ENGINE-THESIS.md`).
**None of this is Qwen-specific** — ExactPath / EstimatePath / VerifyGate apply
to any GGUF architecture.

| Goal | Status | Notes |
|------|--------|-------|
| ExactPath via llama-server (CUDA/Vulkan/CPU) | **Done** | Model-agnostic load planner + speed knobs |
| **Yodia context preference** (≥65 536 plan; health/OOM may settle ≥8 192) | **Done** | `planBestContext` → pack `-ngl`; dense step-down to `PHYSICAL_CTX_FLOOR` |
| CPU / GPU compute modes | **Done** | `YSR_COMPUTE_MODE=cpu\|gpu\|auto` — same locked ctx |
| Auto q4 KV when layer spill | **Done** | Reclaim full `-ngl` at locked ctx (`YSR_AUTO_KV_QUANT=0` to disable) |
| Fitless hierarchy + prefetch | **Partial** | Prefetch + telemetry; paging stub |
| Speculative (`-md` / ngram) | **Done** | Same-arch draft; else auto ngram |
| EstimatePath matmul hook | **Shipped, not faster** | Residual → Exact |
| **Exact KV geometry** | **Done** | Hybrid-aware, tensor-derived; validated to ~1 KiB/token |
| **Roofline attribution** | **Done** | `engine roofline`; `roofline` check in `engine test` |
| MoE expert placement | **Done** | `--n-cpu-moe` from GGUF expert census (`router/src/moePlan.ts`) |
| **≥50 tok/s @ Yodia ctx (GPU Bonsai)** | **Met** | 58.2 tok/s @ 174763 |
| **≥50 tok/s @ Yodia ctx (GPU Qwen3.6 Q4)** | **Open** | 35.2 tok/s @ 65536 (was 24.2) — ceiling is 48 |
| **≥50 tok/s @ Yodia ctx (CPU)** | **Open** | ~1 tok/s ExactPath @ 174763 — needs EstimatePath/spec |
| **>200 tok/s single stream** | **Blocked on kernels** | Architecture floor ~14 ms/token; see RESEARCH.md |

## Quality law (always)

Accept estimate only when VerifyGate passes; else ExactPath.
Never market “no quality loss” for `turbo_research`.

## Context law (always)

1. Context = Yodia production path (`planBestContext`): prefer ≥65 536 when the model allows. Power/max grow to the largest VRAM-fit bucket after full GPU weights + headroom + scratch, then spare **10% of the unused window** (planned − floor; `YSR_CTX_FIT_HEADROOM_RATIO`, absolute `YSR_CTX_FIT_HEADROOM_TOKENS` override, 0 disables). `YSR_ENGINE_CTX=min` locks the agent preference. Health hang / KV OOM may step down to `PHYSICAL_CTX_FLOOR` **8192**; Yodia soft-accepts settled host-max.
2. **Modes never shrink context** to fit layers — spill layers to CPU/RAM (`-ngl`).
3. CPU and GPU share the same locked context size.

## Compute modes

| Mode | Behavior |
|------|----------|
| `auto`/`gpu` | Max `-ngl` under locked KV; CUDA binary |
| `cpu` | `-ngl 0`, all threads, mlock when safe; same ctx; auto q4 KV |

## Live GPU / CPU (2026-08-21)

Self-test (`engine test`) after exact KV sizing. Both models now reach full
offload at far larger context; `tok/s` here is the self-test's short reply, so it
reads low — see the steady-state column from `scripts/measure-one.ts`.

| Run | ctx before | ctx now | ngl | self-test tok/s | steady-state tok/s |
|-----|-----------:|--------:|----:|----------------:|-------------------:|
| Bonsai GPU | 174 763 | **262 144** (model max) | 64/64 | 54.4 | **68.8** |
| Qwen3.6 Q4 GPU | 65 536 | **174 763** | 64/64 | 23.7 | **35.2** |
| Bonsai CPU | 174 763 | 174 763 | 0/64 | ~1.0 | — |

Qwen previously needed auto-q4 KV to fit 64 layers at 65 536; with exact KV it
holds `q8_0` at 2.7x the context. Neither gained speed — decode is context-
independent — but both gained usable context for free.

## KV sizing

KV is charged only to layers that actually hold a growing cache. On the
Qwen3.5-Next-class hybrids shipped here that is 16 of 64 blocks; the other 48 are
recurrent with constant state. The old flat 96 KiB/token estimate was 2.8x high at
`q8_0`, which reserved VRAM that could have held GPU layers. Derivation is in
`router/src/roofline.ts`, threaded through `planBestContext` / `planOffloadPack`;
`YSR_BYTES_PER_TOKEN` still overrides everything.

## Next

1. Fuse the recurrent (gated-DeltaNet) blocks into fewer CUDA kernels — this is
   the only lever left for single-stream speed on hybrid models
2. Fuse DecDEC into ggml CUDA / SSD residual column `pread`
3. Qwen → 50 tok/s: needs speculation with a real accept rate (n-gram gives ~2%)
4. CPU → 50: verified EstimatePath only if ≥ Exact at locked ctx

Paper-prep: [RESEARCH.md](./RESEARCH.md)
