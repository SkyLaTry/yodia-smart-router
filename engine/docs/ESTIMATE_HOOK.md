# EstimatePath hooks into llama.cpp / ggml (ExactPath baseline)

Yodia Engine keeps llama.cpp as **ExactPath**. Superiority comes from wrapping
expensive ops with Estimate → Verify → Exact, not from forking every line.

## Build in-kernel binary

```bash
./scripts/fetch-llama-cpp.sh   # if needed
./scripts/build-ye-llama.sh    # → ~/.yodia-smart-router/bin/ye-llama-server
```

Router prefers `ye-llama-server` when YE is enabled; otherwise newest CUDA ExactPath.

## Enable the hook (opt-in)

| Env | Meaning |
|-----|---------|
| `YSR_YE_ENABLE=1` or `GGML_YE_ESTIMATE=1` | Turn on ggml-cpu mul_mat EstimatePath |
| `YSR_QUALITY_MODE=verified\|calibrated\|turbo_research` | Residual gate policy |
| `YSR_YE_ACCEPT_RATE` / `GGML_YE_ACCEPT_RATE` | Profile gate (0..1) — widens Exact-audit period |
| `YSR_YE_CPU_LAYERS=N` | Keep N layers on CPU so the hook can fire under GPU |
| `YSR_YE_CPU_ONLY=1` | Force `-ngl 0` |
| `GGML_YE_SKETCH_DIM` | CountSketch / WΩ width (default from profile or 48) |

Live counters: `~/.yodia-smart-router/hook_stats.json` (`sketch_accepts`,
`rangefinder_accepts`, `lowrank_accepts`, `audit_period`).

## What the hook does now

1. Amortized **CountSketch** (`Ws`) + **rangefinder** (`WΩ`) caches per weight key
2. Learns **preferred method** on Exact audits
3. Cascade on reject: sketch → rangefinder → column-lowrank → Exact copy
4. **Profile gate** from `engineProfile` accept_rate (Engine start injects env)

## Honesty

Matmul EstimatePath does **not** yet beat ggml Exact GEMV on dense LLM weights
under `verified`. Production speed remains CUDA ExactPath + same-arch `-md` or
auto `ngram-cache`. Rebuild after hook edits: `./scripts/build-ye-llama.sh`.

See `docs/FUNDAMENTALS.md`.

## Integration points

1. **`ggml_mul_mat`** (ggml-cpu) — amortized estimators + VerifyGate
2. **Attention / tokens** — same-arch `-md` or auto `ngram-cache`
3. **mmap / prefetch** — `ye_prefetch` + hierarchy.json
