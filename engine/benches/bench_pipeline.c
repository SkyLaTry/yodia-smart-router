#include "yodia_engine/pipeline.h"
#include "yodia_engine/quality.h"
#include <stdio.h>
#include <stdlib.h>

static void fill(YeTensor *t, unsigned seed) {
  unsigned s = seed;
  for (size_t i = 0; i < t->rows * t->cols; ++i) {
    s = s * 1664525u + 1013904223u;
    t->data[i] = ((s >> 8) & 0xffff) / 65535.f * 0.2f;
  }
}

int main(void) {
  const size_t rows = 32, cols = 64;
  YeTensor W = {.data = calloc(rows * cols, sizeof(float)), .rows = rows, .cols = cols};
  YeTensor x = {.data = calloc(cols, sizeof(float)), .rows = cols, .cols = 1};
  YeTensor y = {.data = calloc(rows, sizeof(float)), .rows = rows, .cols = 1};
  YeQualityReport rep = {0};
  fill(&W, 1);
  fill(&x, 2);

  int accepts = 0, trials = 20;
  for (int t = 0; t < trials; ++t) {
    fill(&x, (unsigned)(3 + t));
    int r = ye_pipeline_matmul(NULL, &W, &x, &y, 48, 100.f, &rep);
    if (r == 1) accepts++;
  }

  printf("ye_bench_pipeline\n");
  printf("trials=%d accepts=%d rejects=%zu accept_rate=%.2f mean_residual=%.4f\n",
         trials, accepts, rep.rejects,
         trials ? (float)accepts / (float)trials : 0.f, rep.mean_kl);
  free(W.data);
  free(x.data);
  free(y.data);
  return 0;
}
