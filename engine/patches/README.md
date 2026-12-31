# ExactPath CUDA patches (vendored llama.cpp)

Patches against `engine/third_party/llama.cpp` for quant-type kernel wins.
Model-agnostic: keyed on `GGML_TYPE_*`, not catalog names.

## `q1_0-mmvq-rpb4-yhoist-ldg.patch` (keep)

Measured on RTX 3090 (sm86), Bonsai-27B Q1_0, `llama-bench` tg256:

| variant | tok/s |
|---|---:|
| upstream GENERIC `rpb=1` | ~71 |
| + `rows_per_block=4` for Q1_0 | ~77 |
| + hoist Q8 `y` across rows | ~82 |
| + `__ldg` on Q1 scales/qs | **~83** |
| `nwarps=2` on top of rpb4 | ~70 (reject) |
| force MMQ for Q1_0 tg | ~53 (reject) |

Apply on a clean tree:

```bash
cd engine/third_party/llama.cpp
git apply ../../patches/q1_0-mmvq-rpb4-yhoist-ldg.patch
# force recompile — incremental builds often skip mmvq.cu
rm -f build-cuda/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.o
cmake --build build-cuda -j --target ggml-cuda llama-server llama-bench
../../scripts/install-engine-cuda.sh
```

Do **not** `git checkout -- mmvq.cu` without re-applying — that wiped the
rpb=4 win once and silently dropped throughput ~15%.

## `fa-mma-q8-dequant.patch` (keep)

Flash-attention MMA prefill on q8_0 K/V. The stock sm_86 MMA kernel appends
f16 copies of the whole K and V cache to the prefill graph (1 GiB at 1M
context), which is what makes 1M context fail to allocate. This patch makes the
MMA kernel dequantize q8_0 K/V per tile into its shared memory while loading,
so the f16 workspace is never allocated. Scoped default dispatch: sm_86, head
dim 128, GQA 16:1, q8_0 K/V; every other shape keeps the f16 path.
`GGML_CUDA_FATTN_MMA_QUANT=0` forces f16, `=1` keeps the wide prototype.

Measured (RTX 3090, Muse Glimmer 30B Q4_K, base commit in
`llama.cpp-base-commit.txt`): 1M context loads 3/3 with the patch (compute
buffer 1562.75 -> 588.63 MiB) and fails 0/3 without it; 8k prefill is -0.2% vs
f16 MMA; task A/B 5/5 exact at 128 and 256 tokens; PPL identical (4.3200 at
8k, 3.9837 at 32k); 1M needle tasks 3/3 correct. See the lab's
`research/HYPOTHESES.md` H064 and `results/fa-mma-quant-scoped-default/`.

Apply on a clean tree:

```bash
cd engine/third_party/llama.cpp
git apply ../../engine/patches/fa-mma-q8-dequant.patch
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-cuda -j --target llama-server llama-bench
../../scripts/install-engine-cuda.sh
```
