# Yodia Engine — Research paper preparation

Concise notes for a paper on **verified fitless inference**: models ≫ VRAM and ≫ RAM at ExactPath-equivalent quality.

## Claim

An Estimate→Verify→Exact stack plus a GPU→RAM→DISK hierarchy can serve GGUF models larger than local memory while preserving distributional equivalence whenever VerifyGate accepts.

## Core concepts (implemented)

| Concept | Idea | Code |
|---------|------|------|
| Quality law | Accept estimate only under residual/token verify; else Exact | `docs/ENGINE-THESIS.md` |
| DecDEC Residual ExactPath | \(y = Q_b(W)x + R_{\mathcal{S}}x_{\mathcal{S}}\); Top‑K \(|x|\) fetches residual cols | `engine/include/yodia_engine/decdec.h`, `engine/src/math/residual/decdec.c`, `router/src/math/decdec.ts` |
| CountSketch / rangefinder EstimatePath | Amortized sketch gate in ggml-cpu hook | `engine/src/runtime/ye_hook.c` |
| Byte-accurate hierarchy | Pack layers by bytes: GPU→RAM→DISK; never refuse for size alone | `engine/src/math/hierarchy/hierarchy_stub.c`, `router/src/hierarchyPlan.ts` |
| Context preference | Prefer ≥65 536; modes don’t shrink the *plan*; health/OOM ladder may settle ≥8 192 (`PHYSICAL_CTX_FLOOR`) | `router/src/contextPlan.ts`, `router/src/offloadPlan.ts`, `engineRuntime.ts` |
| Speculative token Verify | Same-arch draft / ngram; Exact target distribution | `router/src/engineLaunch.ts` |
| Read-amplification placement | Rank tensors by the fraction a token reads; fill VRAM in that order | `router/src/tensorCensus.ts`, `router/src/placement.ts` |

## Placement: which bytes deserve VRAM

Every engine that offloads does it by layer index (`-ngl N`). That encodes an
assumption which is simply false: that all bytes are read equally often. A
decode step reads

| tensor | read per token |
|---|---|
| token embeddings | one row — a gather |
| routed MoE experts | `expert_used / expert_count` |
| everything else | all of it |

Call that fraction a tensor's **read amplification** `a_t`. Per-token decode time
for a placement is `sum_t a_t * b_t / BW(tier(t))`. Moving tensor `t` from host
to GPU saves `a_t * b_t * (1/BW_ram - 1/BW_gpu)` and costs `b_t` of VRAM, so its
value density is `a_t * (1/BW_ram - 1/BW_gpu)`. The bandwidth factor is identical
for every tensor, so **the optimal residency order is amplification, descending**
— a knapsack that collapses to a sort. Filling GPU, then RAM, then disk in that
order is optimal for the linear cost model.

Implemented in `router/src/placement.ts`; inspect with
`engine placement <gguf> [vramGiB] [ramGiB]`. Tensors are placed in atomic
(amplification, layer) groups so no layer is split mid-way across devices, and
the result is emitted as llama.cpp `--override-tensor` patterns compressed by
leaf name (171 evicted tensors collapse to 21 patterns).

Sizes come from the **gaps between consecutive GGUF data offsets** rather than a
bits-per-type table (`exactTensorBytes`). Tensor data is contiguous, so the
deltas are exact including block padding, and stay exact for quantization formats
that did not exist when the code was written — the type table was 33% wrong on
Bonsai's `Q1_0` and would be silently wrong again on the next format.

### Validation (RTX 3090, Qwen3.6-27B Q4_K_M, ctx 65 536, `ignore_eos`)

| Configuration | VRAM (MiB) | tok/s | predicted |
|---|---|---|---|
| all on GPU | 19 839 | 34.35 | 33.4 |
| **planner output, 12 GiB weight budget** | **16 927** | **6.47** | **6.35** |
| `-ot` evict layers 32–63 | 12 848 | 3.22 | ~3.0 |
| `-ngl 32` (same layers) | 10 713 | 2.94 | — |

Two results worth separating.

**The cost model is accurate.** Handed a 12 GiB weight budget the planner emitted
21 `-ot` patterns unaided, predicted 6.35 tok/s, and measured **6.47** — a 2%
error, on a configuration no human chose. Across the table the model is within 7%
everywhere. Placement can therefore be decided analytically instead of by trial
launches, which is what makes it tractable to plan for hardware the developer
does not own.

**Tensor placement beats layer placement at the same split** — 3.22 vs 2.94
tok/s — and the reason generalizes. `-ngl` moves a layer's KV cache to the host
along with its weights; `-ot` moves only weights, so *the entire KV cache stays
on GPU*. For long context that is the more valuable resource: a model too big for
VRAM can still keep all of its cache resident. Layer offload cannot express that
split.

### What placement does not buy

Evicting `token_embd.weight` freed 4 MiB, not the 682 MiB the census predicted:
llama.cpp already keeps the embedding table off the GPU. The planner reaches the
same decision from first principles, so the override is a harmless no-op (34.35
→ 34.68 tok/s, within noise) — but it is not a win. The honest statement is that
on **dense** models that already fit, placement changes nothing.

Placement matters where amplification actually varies.

### MoE, measured (OLMoE-1B-7B Q4_K_M, 64 experts, 8 routed, 16 layers)

The census confirms the premise: experts are **3.63 of 3.92 GiB stored (93%) but
only 0.45 of 0.69 GiB read per token**. Storage and bandwidth are decoupled by
5.7x.

Given a 2 GiB weight budget the planner keeps attention, output and router
resident, then evicts `token_embd` and the expert tensors of layers 7–15.
Measured against layer packing at matched VRAM:

| Configuration | VRAM (MiB) | tok/s |
|---|---|---|
| full GPU (reference) | 4 830 | 463.7 |
| **planner `-ot`, 2 GiB budget** | **2 836** | **69.7** |
| `-ngl 10` | 3 032 | 71.9 |
| `-ngl 9` | 2 745 | 63.5 |
| `-ngl 8` | 2 499 | 55.7 |

Against `-ngl 8` the planner looks 25% faster, but that comparison is unfair — it
holds 337 MiB more. Interpolating the `-ngl` curve to the planner's own 2 836 MiB
gives 66.2 tok/s, so the honest figure is **+5.4%**.

The modest margin is itself the finding. Layer offload does *not* lose expert
sparsity: a host-resident layer still only computes its routed experts. So
evicting a whole layer and evicting just its experts differ only by that layer's
non-expert bytes — and on OLMoE attention is 0.15 GiB against 3.63 GiB of
experts. When experts dominate every layer uniformly, **amplification ordering
converges to layer packing**, and there is little left to win.

Placement's advantage scales with how much a layer's hot and cold parts differ.
It is largest for architectures with substantial dense weight beside the experts
(shared experts, wide attention, hybrid dense/MoE layer patterns) and for the
dense long-context case above, where keeping the whole KV cache on GPU was worth
9.5%. It is smallest for uniformly expert-dominated models.

- **Fitless.** When weights exceed GPU+RAM, the ordering decides which bytes page
  from NVMe, keeping the hottest bytes resident rather than the lowest-numbered
  layers. Not yet measured.

## Measuring the constants

A cost model is only as good as the numbers in it, and ours were assumed. Device
bandwidth came from a 13-row lookup keyed on GPU name, and the storage tier was
the literal `3.5 GiB/s`. Both were wrong in ways that matter, so they are now
measured on the host and cached (`router/src/hostCalibration.ts`, `engine
calibrate <gguf>`).

### Storage is far slower than its rating

| Measurement (Crucial P5 500 GB, btrfs, 96% full, rated 3.4 GB/s) | GiB/s |
|---|---|
| cold read, 1 reader | 1.01 |
| cold read, 2 / 4 / 8 readers | 1.36 / 1.35 / 1.42 |
| cold read, 16 readers | 1.51 |
| page-cached read | 9.1 – 10.0 |

Weight paging is a shallow-queue workload, so it never approaches the sequential
figure on the box — and concurrency barely helps, saturating by two readers. The
assumed 3.5 GiB/s was therefore **2.5-3.5x optimistic**, which flatters exactly
the fitless plans that most need honesty. The default is now 1.5 GiB/s.

Storage placement is itself a lever this exposes: the model store sits on the
nearly-full P5 while a WD_BLACK SN850X (4 TB, Gen4) is present in the same
machine and idle.

### O_DIRECT is not a cold-read guarantee

The principled way to force a cold read without root is `O_DIRECT`. It does not
work here: on btrfs the same region measured **10.0 GB/s twice** under
`iflag=direct` — page cache — while a different region of the same file measured
1.3 GB/s. A probe that trusts the flag records RAM bandwidth as disk bandwidth,
a ~7x error in the one constant governing every fitless decision.

So the probe samples regions spread across the file and takes the **slowest**.
Cached regions read fast and uncached regions read at device speed, so the
minimum estimates the device while the spread reveals whether any uncached
region was seen at all. A tight cluster means everything was cached, and the
result is discarded rather than stored. Classification is a pure function
(`classifyDiskSamples`) because reproducing a cold read in a test would require
evicting tens of gigabytes of page cache.

Chunk size is not free either: buffered throughput peaks near 1-8 MiB and
*falls* above it (8.7 GiB/s at 8 MiB, 5.5 at 64 MiB, 4.0 at 256 MiB) as the
destination buffer stops fitting in cache. The probe uses 4 MiB.

### Device bandwidth

An unlisted GPU previously yielded `gpuGiBs = 0`, silently turning every
predicted throughput into zero — which is every newer, AMD, Intel or Apple part.
Placement itself is unaffected (descending amplification is optimal regardless of
the constants), but all reporting was. The table remains a fast path, with a
conservative floor beneath it and a `gpuCalibrated` flag so callers can say when
a number is an estimate.

The real fix is that any full-residency decode is a bandwidth measurement, since
`seconds_per_token = T_fix + active_bytes / BW` inverts once `T_fix` is known
(`calibrateFixedCost`). `recordDecodeBandwidth` stores that, keyed to the GPU it
was taken on. This is the "fit the constants by profiling" step FlexGen's
ablation found worth 2.5x at the disk tier, and that no shipping local engine
performs.

## Roofline: what actually limits decode

Autoregressive decode streams every active weight byte once per token, so the
ceiling is `tok/s_max = effective_bandwidth / bytes_read_per_token`. Measuring
against that ceiling replaces knob-guessing with attribution. Implemented in
`router/src/roofline.ts`; report via `engine roofline <model.gguf> [target]`,
and every `engine test` now emits a `roofline` check.

`calibrateFixedCost` fits `T = T_fix + bytes / BW_eff` from two measurements of
the same architecture. Setting `YSR_FIXED_MS_PER_TOKEN=10.4` from the fit below
makes the tool predict **65.7 tok/s** for Bonsai against **68.8** measured — a 5%
model, accurate enough to rule targets in or out before spending a build on them.

### Host (RTX 3090, 62 GiB RAM, 24 cores)

Peak 936 GB/s = 872 GiB/s; ~85% streaming ⇒ **741 GiB/s** effective.

### Measured (llama.cpp CUDA12 2.28.2, full offload, single stream, `ignore_eos`)

| Model | Quant | Weights | tok/s | ms/token |
|---|---|---|---|---|
| Bonsai-27B | Q1_0 | 3.54 GiB | 68.8 | 14.53 |
| Qwen3.6-27B | Q4_K_M | 15.41 GiB | 35.2 | 28.40 |

Throughput samples must use `ignore_eos`; an early stop truncates the sample and
understates steady-state decode by ~15%.

### A fixed per-token cost, not bandwidth

Eight launch configurations of Bonsai (KV f16/q8_0, flash-attn on/off, mmproj
on/off, n-gram draft 0/8/16, ubatch 512/2048) all landed within a **5% spread**.
No knob moves the number, so the limit is not any of them.

Both models share an architecture, so `T = T_fix + bytes / BW_eff` is determined
by the two points:

```
BW_eff = 11.87 GiB / 13.87 ms = 856 GiB/s   (98% of the 872 GiB/s spec)
T_fix  = 14.53 ms − 3.54/856 s = 10.4 ms
```

Two conclusions, both sharp:

1. **Weight streaming is already essentially optimal** — 98% of the card's
   theoretical bandwidth. There is nothing to win there.
2. **A 10.4 ms fixed cost is paid per token regardless of model size**, which caps
   *any* model on this architecture at ~96 tok/s even as weights approach zero.

Both models are Qwen3.5-Next-class hybrids: 48 of 64 blocks are gated-DeltaNet
(recurrent, constant state) and only 16 carry a growing KV cache.

The obvious suspicion — that the recurrent blocks decompose into many small
kernels — is **wrong, and was measured to be wrong**. Running the loader at full
verbosity shows the build already resolves and enables its fused kernels:

```
resolve_fused_ops: Flash Attention enabled
resolve_fused_ops: fused Gated Delta Net (autoregressive) enabled
resolve_fused_ops: fused Gated Delta Net (chunked) enabled
```

The whole DeltaNet recurrence is one `GGML_OP_GATED_DELTA_NET` node per layer
(`ggml/src/ggml-cuda/gated_delta_net.cu`, specialized for head dims 16–128), not
the ~20-op expansion in `build_delta_net_autoregressive`. Reproduce with
`scripts/probe-fused-gdn.sh <model.gguf>` — LM Studio's server suppresses
llama.cpp's own log unless `-v` and `LLAMA_ARG_LOG_VERBOSITY` are set.

The real attribution is node count. A single-token decode graph is

```
graph nodes  = 3655
graph splits = 2
```

3655 nodes for 64 layers is ~57 per layer even *with* the recurrence fused, and
`10.4 ms / 3655 = 2.85 us per node`. CUDA graphs are active (`graphs reused =
284`), so that is per-node execution and dependency cost inside an already
instantiated graph, not launch overhead. The fixed cost is not concentrated in
one expensive kernel — it is spread thinly across thousands of tiny ones, each
too small to occupy the device at batch size 1.

That relocates the optimization target from the recurrence to the elementwise,
normalization and projection chain around it, and it changes what a fix looks
like: fewer, larger nodes across the whole block, not a better DeltaNet kernel.

### Op census of one decode token

`scripts/graph-census.sh` runs the server under `GGML_SCHED_DEBUG=2` and counts
the nodes of an `n_tokens = 1` graph. Bonsai-27B, 64 blocks (48 gated-DeltaNet +
16 full attention):

| op | per token | | op | per token |
|---|---:|---|---|---:|
| `MUL_MAT` | 497 | | `SWIGLU` | 64 |
| `MUL` | 321 | | `SIGMOID` | 64 |
| `RMS_NORM` | 209 | | `SSM_CONV` | 48 |
| `GET_ROWS` | 194 | | `SOFTPLUS` | 48 |
| `CPY` | 192 | | `GATED_DELTA_NET` | 48 |
| `ADD` | 176 | | `CONCAT` | 48 |
| `SILU` | 96 | | `SET_ROWS` | 32 |
| `SCALE` | 96 | | `ROPE` | 32 |
| `L2_NORM` | 96 | | `FLASH_ATTN` | 16 |
| | | | `CONT` | 16 |

**2293 nodes per token**, so `10.4 ms / 2293 = 4.5 us` per node. Three structural
anchors confirm the normalization independently: 48 `GATED_DELTA_NET` (one per
recurrent block), 16 `FLASH_ATTN` (one per attention block), 64 `SWIGLU` (one per
block). The 3655 figure reported by `sched_reserve` is the *reserved* worst-case
graph at full ubatch, not the decode graph.

Only 561 nodes do the arithmetic that the roofline charges for (`MUL_MAT` plus
the two attention ops). The other **1732 nodes — 76% — are glue**: normalization,
gating, elementwise products, residual adds, and the recurrent-state gather and
scatter (`GET_ROWS` + `CPY` + `SET_ROWS`, ~418 nodes, three each per layer).
Those move almost no bytes, yet at 4.5 us each they account for roughly **7.8 ms
of the 10.4 ms floor**.

llama.cpp already fuses the obvious pairs — `ggml_cuda_try_gdn_cache_fusion`
folds the state scatter into the DeltaNet kernel — so the remaining win is in the
long elementwise chains, not in another single-op rewrite. Halving node count to
reach the ~5 ms needed for 200 tok/s means fusing on the order of 1000 glue nodes
into their neighbours, which is a graph-rewrite pass over norm→scale→gate→mul
chains rather than one kernel.

Per-kernel attribution to rank those chains needs `nsys`, and any change needs
`nvcc`.

### Measured attribution — the node-count theory was wrong

With `nsys` available the graph was profiled directly, and it does **not**
support the glue-node story above. Profiling requires
`--cuda-graph-trace=node`: at the default `graph` granularity every replay
collapses into one entity and only the ~2 warmup tokens show individual kernels,
which by itself confirms **the whole decode step is captured in a single CUDA
graph** (63 `cudaGraphLaunch` calls for 64 tokens).

Per token, over 65 decode passes (`scripts/profile-decode.sh`):

| | Bonsai-27B Q1_0 | Qwen3.6-27B Q4_K_M |
|---|---|---|
| `mul_mat_vec_q` | 10.35 ms (74.5%) | 22.78 ms (85.7%) |
| all other kernels | 3.55 ms | 3.80 ms |
| GPU busy / wall | 87% | 89% |
| bytes read per token | 3.3655 GiB | 14.7347 GiB |
| **achieved bandwidth** | **325 GiB/s** | **647 GiB/s** |
| **% of 871 GiB/s peak** | **37.3%** | **74.2%** |

Matrix-vector multiplication is 75-86% of decode, elementwise and normalization
"glue" is 13-25%, and launch gaps are ~11%. Reducing node count was never the
lever it appeared to be.

The two rows differ only in quantization type — same GPU, same build, same
64-layer hybrid architecture. Mature K-quants reach **74% of peak** (Q4_K alone
635 GiB/s, Q6_K 677 GiB/s), so Qwen is genuinely near the physical limit and no
scheduling change will move it much. Q1_0 reaches **37%**, so Bonsai leaves a
factor of two on the floor inside `mul_mat_vec_q<GGML_TYPE_Q1_0>`.

That reframes the target. Bonsai reads 4.4x fewer bytes per token than Qwen but
runs only 1.9x faster, purely because its kernel is half as efficient. At
K-quant efficiency it would decode in ~5.2 ms of matmul instead of 10.35, or
roughly **115 tok/s against today's 62**.

### Q1_0 MMVQ kernel campaign (measured Aug 2026, RTX 3090)

Bottleneck confirmed by nsys (`--cuda-graph-trace=node`): `mul_mat_vec_q<Q1_0>`
is ~69% of GPU time. Ampere uses the GENERIC mmvq table (not Turing). Campaign:

| change | tg256 tok/s | keep? |
|---|---:|---|
| upstream (`rpb=1`) | ~71 | baseline |
| `rows_per_block=4` for Q1_0 only | ~77 | **yes** (+8%) |
| + hoist identical Q8 `y` across the 4 rows | ~82 | **yes** (+6%) |
| + `__ldg` on Q1 scale / qs | **~83** | **yes** (+1–2%) |
| `nwarps=2` with rpb4 | ~70 | no |
| `nwarps=8` / `VDR=4` / `rpb=8` (prior) | regress | no |
| force MMQ instead of MMVQ for tg | ~53 | no |

Shipped as working-tree patch
`engine/patches/q1_0-mmvq-rpb4-yhoist-ldg.patch`. Still ~40% of peak BW —
remaining gap is inside crumb unpack / dp4a intensity, not launch config.
Reaching ~115 raw (K-quant efficiency) needs a deeper vecdot rewrite or a
tensor-core path; ~200 still needs that **plus** high-accept speculation.

### Upstream is worth +7-10%, and the resolver was throwing it away

Bonsai Q1_0, ctx 32768, identical flags and VRAM (~8170 MiB), best of three:

| build | tok/s | ms/token |
|---|---|---|
| LM Studio 2.28.2 | 67.70 | 14.77 |
| self-built 873e5d8 | 72.6 - 74.6 | 13.4 - 13.8 |

The gain only ships if the router picks the binary. It did not:
`rankLlamaBinaries` awarded a version bonus solely to LM Studio's
`avx2-X.Y.Z` path naming plus a `cuda12` path bonus, scoring a shipped backend
~170 against ~140 for any self-built CUDA binary — unwinnable regardless of
age. `isManagedEngineBinary` now adds +60 for `$YSR_HOME/bin`, putting our
engine at 200. Installed via `scripts/install-engine-cuda.sh`.

### Consequence: only fewer bytes can beat physics

Once a kernel reaches ~74% of peak bandwidth, throughput is set by bytes read
per token, and the remaining levers are arithmetic:

- **Kernel efficiency**, but only where it is poor (new/exotic quants, not K-quants)
- **Fewer bytes**, which is a quantization question, not a coding one

### Check upstream before writing a fusion pass

Upstream has been attacking exactly this, and the published numbers say the graph
is the lever rather than any single kernel:

| Upstream change | Effect |
|---|---|
| [#19504](https://github.com/ggml-org/llama.cpp/pull/19504) fused `GATED_DELTA_NET` | qwen3next batch-1 graph **6242 → 534 nodes**; 5090 tg32 **83.9 → 105.9**, and **135.3 with CUDA graphs force-enabled** |
| [#19375](https://github.com/ggml-org/llama.cpp/pull/19375) graph restructuring only | Qwen3-Next-80B Q4_0 tg32 **38.0 → 50.4** (1.33x) |
| [#20391](https://github.com/ggml-org/llama.cpp/pull/20391) warp-per-column sharding | **1.11–1.67x** on kimi-linear / qwen35 / qwen3next prefill |

Note the split in #19504: fusing the op was worth +26%, and *force-enabling CUDA
graphs on top* was worth another +28%. The fragmented graph had been blocking
capture — dispatch overhead, not arithmetic.

Our runtime is LM Studio's llama.cpp **2.28.2**, while the vendored source at
`engine/third_party/llama.cpp` is current (Aug 2026) and already contains all
three. Our measured 2293 nodes against #19504's reported 534 is the gap to
explain. So the next experiment is **not** a fusion pass — it is to build the
vendored source with CUDA and A/B it against 2.28.2. That needs only `nvcc`, no
kernel authoring, and has a published expectation of +30–60%.

CUDA graphs are disabled only for `MUL_MAT_ID` nodes needing a stream sync
(`ggml_cuda_graph_check_compability`, [#18958](https://github.com/ggml-org/llama.cpp/pull/18958)).
Dense models are unaffected — our logs confirm capture is active — but **MoE
models route through `MUL_MAT_ID`**, so expert-heavy graphs may lose capture
entirely. Worth checking on OLMoE once a build exists.

### Context is free for decode speed

Bonsai at full offload, varying only allocated context:

| ctx | tok/s | VRAM (MiB) |
|---|---|---|
| 8 192 | 68.88 | 4 549 |
| 65 536 | 68.84 | 8 183 |
| 174 763 | 68.80 | 15 130 |

A 21x context increase costs **0.1%** of decode throughput. Context consumes VRAM,
not time — decode attends only over occupied positions. This is the empirical
justification for the Yodia context lock: holding 174 k context is free in speed,
so the only question is whether the KV fits, which is what exact KV sizing answers.

### The fixed cost is per forward pass, and partially amortizable

Concurrent decode on Bonsai (`-np 8`, shared weight streaming):

| Concurrency | Per-stream tok/s | Aggregate tok/s |
|---|---|---|
| 1 | 68.5 | 65.0 |
| 2 | 56.4 | 105.7 |
| 4 | 30.8 | 114.9 |
| 8 | 19.1 | 133.9 |

Aggregate throughput rises sub-linearly and saturates near **134 tok/s** (64% of
the roofline). Speculative decoding exploits the same mechanism — one weight pass
emitting several tokens — so this table bounds what speculation can recover on
this stack: roughly 2x, not 4x.

### Exact KV geometry (validated)

Charging KV to all 64 layers, or assuming a flat 96 KiB/token, overstates the
cache several-fold on hybrid models and costs GPU layers the planner could have
kept resident. `modelGeometry` derives the cache from tensor shapes over
KV-bearing layers only. Predicted 64 KiB/token at f16; measured VRAM growth
across five context sizes:

| ctx | VRAM (MiB) | Δ per token |
|---|---|---|
| 8 192 | 4 541 | — |
| 32 768 | 6 134 | 66.4 KiB |
| 65 536 | 8 195 | 64.4 KiB |
| 131 072 | 12 354 | 65.0 KiB |
| 174 763 | 15 131 | 65.1 KiB |

Prediction 64 KiB vs ~65 KiB measured. The previous 96 KiB assumption was 50%
high at f16 and 2.8x high at q8_0.

### Consequence for >200 tok/s (measured Aug 2026)

Bandwidth ceiling for Bonsai Q1_0 on this 3090 is ~207 tok/s. Honest raw decode:

| method | tok/s |
|---|---|
| `llama-bench` tg256 | **86.7** |
| `/completion` ignore_eos ×256 | **82.9** |
| same + `ngram-cache` (accept=0) | **73.7** (−11%) |
| prior self-test (short chat) | 58 (under-report) |

nsys (`--cuda-graph-trace=node`): `mul_mat_vec_q<Q1_0>` ≈ **69%** of GPU time;
CUDA graphs are already active. At K-quant efficiency (~74% of peak BW) raw would
be ~115 tok/s. Concurrent decode saturates near **134** aggregate (~1.5–2×),
which bounds speculation.

**Path to ~200:** raise Q1_0 mmvq toward BW (kernel work) **and** multiply with a
high-accept drafter. The product path is a colocated `*dspark*.gguf` → ExactPath
`--spec-type draft-dspark --spec-draft-n-max 4` (auto-wired when present). Auto
ngram on Q1_0 is now **off** — zero-accept drafts only burn verify cost.

HF was unreachable from this host during the session, so DSpark was not A/B’d live;
Prism/H100 numbers for the same recipe are ~1.3–2× on code/reasoning workloads.

### MoE and Kimi-K2-class models

Storage scales with all experts; decode bandwidth scales only with the routed
ones. `router/src/moePlan.ts` reads the expert census from GGUF, keeps the dense
trunk in VRAM, and hands cold expert layers to host RAM via `--n-cpu-moe`. That is
what makes a trillion-parameter checkpoint *loadable* on 24 GiB.

Speed is a separate question, and the roofline is unforgiving. A 1T MoE with 32B
active parameters reads ~9 GiB per token at Q2. Fully VRAM-resident that would cap
at `856 / 9 ≈ 95 tok/s`; served from host RAM at ~22 GiB/s it is `~2.4 tok/s`. The
active set changes every token, so it cannot be pinned in 24 GiB. **200 tok/s at
Kimi-K2 scale is not reachable on this host** — it would require ~1.8 TB/s of
delivered bandwidth to the active set. The achievable goal at that scale is
running at all, at single-digit tok/s, which the hierarchy and expert placement
now support.

## What the 8-bit era actually teaches us

Early game and demoscene programmers fit worlds into kilobytes, and the roofline
above says their trade is exactly ours: decode is bandwidth-starved while the
arithmetic units idle, so spending cycles to save bytes is free. The question is
which of their techniques survives contact with trained weights. We measured
rather than assumed.

### Entropy coding is dead on arrival (measured)

The classic move — replace fixed-width codes with Huffman/arithmetic/ANS codes
sized by frequency — needs the stored symbols to be non-uniform. Q4_K nibbles
are visibly bell-shaped (10.3% in the centre bucket, 2.6% in the tails), which
looks promising, but the entropy is not there:

| Q4_K field (of 144-byte superblock) | stored | entropy | ideal saving |
|---|---|---|---|
| 4-bit quants (128 B, 88.9%) | 4.000 bits | 3.863 | 3.4% |
| 6-bit packed scales (12 B, 8.3%) | 8 bits | 7.099 | 11.3% |
| `d`/`dmin` f16 (4 B, 2.8%) | 16 bits | 10.82 | 32.4% |
| `d`/`dmin` delta-coded | 16 bits | 9.60 | 40.0% |
| **whole block** | **144 B** | **137.0 B** | **4.9%** |

Context modelling does not help either. Over 51.2M weights de-interleaved into
true matrix order (Q4_K stores weights 0-31 as low nibbles and 32-63 as high
nibbles of the same 32 bytes, so a naive byte walk pairs weights 32 apart):

```
H(X)        = 3.8664 bits      H(pair)/2 = 3.8640
H(X|prev)   = 3.8618 bits      H(quad)/4 = 3.8585
mutual information = 0.0046 bits
```

Adjacent quantized weights are statistically independent. LZ, PPM, ANS and
friends have nothing to grip: **≤3.5% before paying any decode cost.**

The reason is structural, and it is the useful part. Quantization *is* an
entropy-extraction step — K-quants renormalize every 32 weights against their
own scale and min, which whitens the distribution. The demoscene's data
(textures, geometry, music) was drowning in redundancy: repeated patterns,
smooth gradients, self-similarity. Trained weights after quantization have
essentially none. They are already near maximum entropy for their alphabet.

### The technique that does transfer is bit *allocation*

The demoscene never compressed uniformly — they spent bits where perception
demanded and starved everything else. That is the transferable idea, and it maps
onto a measurable inefficiency. `llama.cpp`'s `Q4_K_M` promotes selected tensors
to Q6_K by a **fixed heuristic applied to every model**:

| Qwen3.6-27B Q4_K_M | tensors | stored | share | bits/weight |
|---|---|---|---|---|
| Q4_K | 433 | 11.25 GiB | 73.0% | 4.500 |
| Q6_K | 65 | 4.14 GiB | **26.9%** | 6.563 |
| F32 | 353 | 10 MiB | 0.06% | 32.0 |

Q6_K costs **27% of the file for 20% of the weights**, and by the roofline it is
27% of every token's bandwidth — 6.12 ms of the 22.78 ms matmul budget. Whether
those tensors need 6.5 bits is a per-model empirical question that no shipping
engine asks. Answering it is worth ~0.64 GiB/token at Q5_K and ~1.4 GiB/token at
Q4_K, in both VRAM *and* speed.

The other surviving lesson is **procedural generation**: `.kkrieger` fit a 3D
shooter in 96 KB by storing generators rather than data. Weights cannot be
generated, but the KV cache is literally cached computation — recomputable from
token ids at prefill speed. That is a real trade for rarely-attended regions,
though not the priority here (below).

### Orbit: tropical algebra on the decode cycle

Decode walks layers in a fixed order — a heartbeat, not a bag of bytes. The
linear placement model adds transfer to compute (`⊗` = plus). A pipelined
machine lives in the tropical semiring: `a ⊕ b = max(a,b)` for two jobs that
run at once, so a beat costs `compute ⊕ transfer_next`.

If every transfer hides, a model larger than VRAM costs the same as a resident
one. That is the TARDIS bound. It is **not** what a 3090 pays today: matvec of
a layer is faster than bringing that layer across PCIe, so `⊕` collapses to
the transfer and the hide is only the overlapped compute. The number we can
move now is the **warmed** bound — orbit prefetch promotes the evicted ranges
(in walk order) into the page cache, so disk 1.5 GiB/s becomes RAM ~22 GiB/s
for the path a token will actually fault. Prefetching the start of a GGUF
warms embeddings, the cheapest gather in the file.

`router/src/orbit.ts`, `prefetchRanges`, `engine placement`.

### The lossless VRAM lever that *is* free: scratch, not weights

Bonsai at ctx 32k uses ~8.0 GiB VRAM for 3.54 GiB of weights and 1.06 GiB of KV.
The remaining **~3.4 GiB is workspace** — CUDA context, graph capture, and a
compute buffer sized to `-ub`. That buffer is idle during single-token decode.
`fitScratch` (`router/src/engineLaunch.ts`) steps `-b/-ub` down so leftover
VRAM after weights+KV pays for workspace instead of evicting tensors. Quality
is bit-identical; only prefill changes. `--no-host` on a fully GPU-resident
load drops the pinned host staging copy of those same weights.

### Context is not KV-bound on hybrid models

Worth stating because it redirects effort. These 64-layer hybrids carry KV on
only **16 layers**, so KV costs 64 KiB/token at f16:

| ctx | f16 | q8_0 | q4_0 |
|---|---|---|---|
| 32768 | 2.00 | 1.06 | 0.56 GiB |
| 65536 | 4.00 | 2.12 | 1.12 GiB |
| 131072 | 8.00 | 4.24 | 2.24 GiB |

Against 15.41 GiB of Qwen weights, KV at 65k is 2.12 GiB — a 7:1 ratio, and it
only overtakes the weights at ~476k tokens. On a 24 GiB card **weights, not KV,
decide how much context fits.** Compressing the KV cache is the wrong lever
until the weights are dealt with.

## Survey (≥20 SOTA pointers)

See agent research log: layer-split hybrid, ATSInfer, FlexGen, ZeRO-Infinity, AirLLM, PowerInfer / PowerInfer-2, LLM-in-a-Flash, PIPO, TightLLM, HeadInfer, NEO, MoE expert offload (DALI), Petals, Llamafile mmap, MLX UMA, **DecDEC (OSDI’25)**, ResQ, AQLM/QuIP#/QTIP, GPTQ/Babai bounds, residual sketching, speculative decode (EAGLE/Mirror-SD), KIVI/TurboQuant KV, StreamingLLM.

**Top 5 for Yodia ExactPath:** DecDEC residuals · CountSketch gate · speculative Exact verify · sparsity-predict+exact fallback · tensor-tier scheduler.

## Quantum-inspired (classical)

Not a quantum computer. Useful metaphors mapped to classical algorithms:

- **Amplitude / Top‑K salience** — DecDEC channel selection ≈ concentrating residual mass (heavy-hitters).
- **Sketching as random projections** — CountSketch / rangefinder ≈ dimension reduction with concentration bounds.
- **Tensor networks** — future: low-rank TT/MPS EstimatePath with residual Exact (not yet shipped).

## Experiments to report

1. `ye_bench_decdec` — quant-only vs DecDEC vs Exact residual (`engine/benches/bench_decdec.c`)
2. `npm test` — TS DecDEC + hierarchy unit tests
3. `npm run test:engine` — Bonsai GPU locked Yodia ctx + tok/s

## Not claimed yet

DecDEC is not yet fused into ggml CUDA kernels; production chat still ExactPath `llama-server`. Paper contribution today: **verified residual ExactPath math + fitless hierarchy contract + measured path to wire**.

## Next paper increments

1. SSD-resident \(R\) with `pread` column bundles (LLM-in-a-Flash layout)
2. CUDA fused \(Q_b(W)x + R_S x_S\)
3. Publish accept_rate / tok/s / peak VRAM tables for 70B+ on 24 GB
