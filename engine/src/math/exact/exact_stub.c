#include "yodia_engine/exact.h"
#include <string.h>

int ye_exact_matmul(YeExactContext *ctx, const YeTensor *W, const YeTensor *x,
                    YeTensor *y) {
  (void)ctx;
  if (!W || !x || !y || !W->data || !x->data || !y->data) return -1;
  if (W->cols != x->rows || x->cols != 1 || y->rows != W->rows || y->cols != 1)
    return -2;
  for (size_t i = 0; i < W->rows; ++i) {
    float sum = 0.f;
    for (size_t j = 0; j < W->cols; ++j)
      sum += W->data[i * W->cols + j] * x->data[j];
    y->data[i] = sum;
  }
  return 0;
}

int ye_exact_attention(YeExactContext *ctx, const YeTensor *Q, const YeTensor *K,
                       const YeTensor *V, YeTensor *out) {
  (void)ctx;
  (void)Q;
  (void)K;
  (void)V;
  if (!out || !out->data) return -1;
  memset(out->data, 0, out->rows * out->cols * sizeof(float));
  return 0;
}

int ye_exact_decode_step(YeExactContext *ctx, const int32_t *tokens,
                         size_t n_tokens, float *logits, size_t vocab) {
  (void)ctx;
  (void)tokens;
  (void)n_tokens;
  if (!logits || vocab == 0) return -1;
  memset(logits, 0, vocab * sizeof(float));
  return 0;
}
