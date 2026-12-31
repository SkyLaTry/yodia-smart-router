# Architecture

## Processes

1. **`yodia-smart-router serve`** — OpenAI-compatible HTTP (`:18765`)
2. **`yodia-smart-router-mcp`** — stdio MCP (status, pull, engine, HITL, research)
3. **Yodia Engine ExactPath** — managed `llama-server` (`:18766`)
4. **`ye_prefetch`** — native page-cache warm (posix_fadvise)
5. **Profiles / benches** — `~/.yodia-smart-router/profiles|benches`

## Request path

```
Harness → /v1/chat/completions
  → score (Engine bias + EstimatePath accept_rate from profile)
  → discover LMS/Magnitude/Ollama/llama.cpp/TQ/engine
  → ensureEngineModel (GGUF meta → plan → prefetch → profile → spawn)
  → forward ExactPath SSE
  → OR MCP confirm_online_route
```

## Quality law

Estimate → Verify → Exact. Chat completions use ExactPath until ggml is hooked
(`engine/docs/ESTIMATE_HOOK.md`). Profiles measure when estimates would accept
on layer-shaped tensors so the control plane can prioritize Engine.
