# Engine research notes

## Competitive stance

Credible wedge: **desktop / agent harness** workloads — long tool prompts,
stable large context, Stop=cancel, CPU+GPU hybrid, fitless streaming —
not datacenter multi-tenant MoE (vLLM / TensorRT-LLM crown) first.

| System | Wins at | Our beat-them-on |
|--------|---------|------------------|
| llama.cpp | Portable GGUF | Fitless + VerifyGate + planner |
| TurboQuant | Aggressive KV | Same + Windows parity + verify |
| Ollama / LMS | DX / load UX | Unified discovery + routing |
| vLLM / TRT | Datacenter throughput | Later; steal ideas where useful |

## Planner ideas (ported into this repo — no Yodia IPC)

- Context floors for agent tool loops (~65k class)
- Weight-aware `n_gpu_layers` / GPU ratio ladder
- CPU-only: ngl=0, RAM budget
- Exclusive single heavy resident
- Slot cancel for Stop

## Math research backlog

See `engine/src/math/` modules: sketch, lowrank, geometric, sparse, poly,
verify/{token,logit,residual}, hierarchy, quality.

## Speculative decoding

Enable only when measured TTFT/tok/s improves for that GGUF+device profile.
Fast small GPU models can regress under draft overhead.
