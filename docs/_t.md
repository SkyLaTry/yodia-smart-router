npm notice run yodia-smart-router@0.1.0 build
npm notice run tsc -p tsconfig.json
BUILD:0
npm notice run yodia-smart-router@0.1.0 test
npm notice run node --test dist/router/src/*.test.js dist/router/src/math/*.test.js dist/mcp/src/*.test.js
✔ HITL pending + reply roundtrip (1.988167ms)
✔ catalog registers and discovers engine models (2.483365ms)
✔ resolveLlamaServerBinary finds something on this machine (1023.711823ms)
✔ DRAFT_PROFILES non-empty (0.868135ms)
✔ resolveDraftModel source is env|catalog|auto|none (128.353495ms)
✔ defaultEngineLaunch uses large batch on 24GiB (3.640588ms)
✔ draftFamilyCompatible rejects TinyLlama for Bonsai/Qwen (0.817969ms)
✔ resolveSpeculativeMode skips mismatched draft by default (2.221589ms)
✔ resolveSpeculativeMode ngram when forced (1.921221ms)
✔ coalesceReasoningContent fills empty content (0.942326ms)
✔ normalizeChatCompletionJson maps reasoning (0.258009ms)
✔ readGgufMeta parses TinyLlama smoke if present (139.533607ms)
✔ planLoad cpu-only zeros gpu layers (1.834325ms)
✔ planLoad GPU best context grows past 8k toward model max (0.278167ms)
✔ planLoad marks fitless when weights exceed RAM (0.259962ms)
✔ scoreCandidates prefers engine then lm_studio (37.328564ms)
✔ exactAttention shapes (1.200875ms)
✔ pipelineAttention returns finite residual (0.883134ms)
✔ relativeResidual is 0 for identical (5.152582ms)
✔ calibrate accepts on planted low-rank under verified (6.14864ms)
✔ calibrateSketchDim finds accepting k under loose budget (1.732653ms)
✔ verified mode uses tighter default than turbo (6.616215ms)
✔ geometric attention returns finite residual (7.058514ms)
✔ sketch matmul produces finite output (5.388409ms)
✔ verifyResidual accepts identical tensors (0.288787ms)
✔ pipelineMatmul can accept with loose residual budget (0.526768ms)
✔ pipelineMatmul relBudget path (1.665155ms)
✔ normalizeArchFamily collapses qwen* and llama* (0.977092ms)
✔ draftCompatible rejects cross-family by filename fallback (0.52814ms)
ℹ tests 29
ℹ suites 0
ℹ pass 29
ℹ fail 0
ℹ cancelled 0
ℹ skipped 0
ℹ todo 0
ℹ duration_ms 1115.154986
