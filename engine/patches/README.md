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
