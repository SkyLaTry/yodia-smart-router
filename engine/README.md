# Yodia Engine

Apache-2.0 inference control plane + math library (ExactPath + EstimatePath).

## What works today

- ExactPath: auto-spawn `llama-server` on Engine GGUFs
- EstimatePath / VerifyGate / pipeline / calibrate / hook API (C + TS)
- GGUF reader + on-load accept-rate profiles
- `ye_prefetch` for fitless SSD→RAM warm
- Live `bench` tok/s tables under `~/.yodia-smart-router/benches/`

## Build

```bash
cmake -S . -B build && cmake --build build
./build/ye_bench_pipeline
./build/ye_prefetch /path/to/model.gguf 67108864
```

## llama.cpp baseline

```bash
../scripts/fetch-llama-cpp.sh   # optional ExactPath source tree
```

See `docs/ESTIMATE_HOOK.md` for ggml integration points.
