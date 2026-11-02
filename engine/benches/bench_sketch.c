#include "yodia_engine/exact.h"
#include "yodia_engine/estimate.h"
#include "yodia_engine/verify.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_rand(YeTensor *t, unsigned seed) {
  unsigned s = seed;
  for (size_t i = 0; i < t->rows * t->cols; ++i) {
    s = s * 1664525u + 1013904223u;
    t->data[i] = ((s >> 8) & 0xffff) / 65535.f - 0.5f;
  }
}

static void exact_matmul(const YeTensor *W, const YeTensor *x, YeTensor *y) {
  for (size_t i = 0; i < W->rows; ++i) {
    float sum = 0.f;
    for (size_t j = 0; j < W->cols; ++j)
      sum += W->data[i * W->cols + j] * x->data[j];
    y->data[i] = sum;
  }
}

int main(void) {
  const size_t rows = 64, cols = 128, k = 32;
  YeTensor W = {.data = calloc(rows * cols, sizeof(float)), .rows = rows, .cols = cols};
  YeTensor x = {.data = calloc(cols, sizeof(float)), .rows = cols, .cols = 1};
  YeTensor y_exact = {.data = calloc(rows, sizeof(float)), .rows = rows, .cols = 1};
  if (!W.data || !x.data || !y_exact.data) return 2;

  fill_rand(&W, 42);
  fill_rand(&x, 7);
  exact_matmul(&W, &x, &y_exact);

  YeEstimateRequest ereq = {
      .kind = YE_EST_SKETCH,
      .W = &W,
      .x = &x,
      .sketch_dim = k,
      .residual_budget = 5.f,
  };
  YeEstimateResult est = {0};
  ye_estimate_matmul(NULL, &ereq, &est);
  if (!est.ok) {
    printf("sketch_failed\n");
    return 1;
  }

  YeVerifyRequest vreq = {
      .kind = YE_VERIFY_RESIDUAL,
      .estimate = &est,
      .exact_ref = &y_exact,
      .max_residual = 50.f, /* loose for CountSketch smoke; tighten in research */
  };
  YeVerifyResult vout = {0};
  ye_verify_gate(&vreq, &vout);

  printf("ye_bench_sketch\n");
  printf("sketch_ok=%d confidence=%.3f residual=%.6f accept=%d reason=%s\n",
         est.ok, est.confidence, vout.score, vout.accept,
         vout.reason ? vout.reason : "");

  free(est.y_hat.data);
  free(W.data);
  free(x.data);
  free(y_exact.data);
  /* Exit 0 even if reject — measures path; accept expected with loose budget */
  return 0;
}
