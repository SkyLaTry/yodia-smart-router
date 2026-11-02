# Engine roadmap

## Working product (ship now)

- ExactPath inference via managed `ye-llama-server` / `llama-server` + GGUF cache
  (**any** GGUF arch — llama / qwen / mistral / gemma / …)
- Smart Router OpenAI + MCP HITL; EVO + multi-harness installers
- **Compute modes** + LMS-style joint `ngl`/`ctx` VRAM pack (`offloadPlan.ts`)
- EstimatePath research: CountSketch / factorized / lowrank / **rangefinder** + VerifyGate + calibrate
- Multi-estimator **cascade** in TS + C `ye_pipeline_matmul`
- GGUF metadata + on-load dim profile (`engineProfile`)
- Geometric + linear attention research paths
- Native `ye_prefetch` + hierarchy telemetry
- Speculative `-md` only when **same `general.architecture`** (model-agnostic)
- **In-kernel ggml-cpu hook** (`./scripts/build-ye-llama.sh`, opt-in `YSR_YE_ENABLE=1`)
  with amortized sketch cache + `hook_stats.json` telemetry
- Status matrix: [FUNDAMENTALS.md](./FUNDAMENTALS.md)

## NEXT

- Publish mode + KV-quant A/B benches (tok/s + max ctx)
- MoE CPU-expert offload (`--n-cpu-moe`)
- Prove calibrated YE tok/s ≥ Exact on CPU before GPU Estimate kernels
- In-kernel attention EstimatePath (beyond token ngram / `-md`)

## Medium / Long

- Learned sparsity; Windows Vulkan parity; paper proofs
