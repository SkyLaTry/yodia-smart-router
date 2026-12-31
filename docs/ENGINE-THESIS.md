# Yodia Engine Thesis

## Quality law (non-negotiable)

User-visible outputs must be **distributionally equivalent to ExactPath**
whenever VerifyGate accepts. On reject, fall back to ExactPath.

“No quality loss” means **verified equivalence**, not “hope the estimate was close.”

## Three-lane pipeline

Every expensive op (matmul / attention / KV step):

1. **EstimatePath** — cheap geometry / algebra / sketch / sparsity surrogate
2. **VerifyGate** — token / logit / residual check vs ExactPath intent
3. **ExactPath** — full or higher-fidelity reference (llama.cpp / ggml baseline)

Speculative decoding is the **token-level** special case of this law.
The research goal is to lift the same pattern to linear algebra itself.

## Fitless memory hierarchy

Never refuse a model solely because `weight_bytes > VRAM` or `> RAM`.
Stream across GPU → RAM → SSD/NVMe with prefetch. Refuse only when
latency SLO or quality mode cannot be met.

## Quality modes

| Mode | Behavior |
|------|----------|
| `verified` (default) | Estimate+Verify; ExactPath on reject |
| `calibrated` | + periodic ExactPath audits |
| `turbo_research` | Aggressive estimates; may warn — not default for harness install |

Marketing may claim “no quality loss” only for `verified` / `calibrated`.

## Headers

See `engine/include/yodia_engine/`:

- `exact.h` — ExactPath API (real GEMM for tensors)
- `estimate.h` — EstimatePath API (**CountSketch matmul** implemented)
- `verify.h` — VerifyGate API (token + residual)
- `pipeline.h` — Estimate→Verify→Exact helper
- `hierarchy.h` — GPU/RAM/disk paging
- `quality.h` — QualityBound / modes

Chat still serves via ExactPath (`llama-server`). Sketch / rangefinder / lowrank
cascade is live in benches + C `ye_pipeline_matmul`; ggml-cpu hook remains
opt-in until it beats Exact under verified residual.
