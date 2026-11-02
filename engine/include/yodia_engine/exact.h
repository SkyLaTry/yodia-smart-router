#ifndef YODIA_ENGINE_EXACT_H
#define YODIA_ENGINE_EXACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** ExactPath — full / higher-fidelity reference (llama.cpp / ggml baseline). */

typedef struct YeTensor {
  float *data;
  size_t rows;
  size_t cols;
} YeTensor;

typedef struct YeExactContext {
  void *impl; /* opaque llama.cpp / runtime handle */
  int device; /* 0=cpu, 1=gpu */
} YeExactContext;

/** y = W x (reference GEMM). Returns 0 on success. */
int ye_exact_matmul(YeExactContext *ctx, const YeTensor *W, const YeTensor *x,
                    YeTensor *y);

/** Reference attention (Q,K,V → out). */
int ye_exact_attention(YeExactContext *ctx, const YeTensor *Q, const YeTensor *K,
                       const YeTensor *V, YeTensor *out);

/** Forward one decode step on ExactPath; writes logits. */
int ye_exact_decode_step(YeExactContext *ctx, const int32_t *tokens,
                         size_t n_tokens, float *logits, size_t vocab);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_EXACT_H */
