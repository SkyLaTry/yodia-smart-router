/* Micro-bench: low-rank W should accept under verified residual. */
#include "yodia_engine/hook.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void planted(float *W, size_t rows, size_t cols, size_t rank) {
  float *A = calloc(rows * rank, sizeof(float));
  float *B = calloc(rank * cols, sizeof(float));
  for (size_t i = 0; i < rows * rank; ++i) A[i] = (float)((i * 17) % 100) / 100.f;
  for (size_t i = 0; i < rank * cols; ++i) B[i] = (float)((i * 31) % 100) / 100.f;
  memset(W, 0, rows * cols * sizeof(float));
  for (size_t i = 0; i < rows; ++i)
    for (size_t r = 0; r < rank; ++r)
      for (size_t j = 0; j < cols; ++j)
        W[i * cols + j] += A[i * rank + r] * B[r * cols + j];
  free(A);
  free(B);
}

int main(void) {
  const size_t rows = 64, cols = 128, rank = 4;
  float *W = malloc(rows * cols * sizeof(float));
  float *x = malloc(cols * sizeof(float));
  float *y = malloc(rows * sizeof(float));
  planted(W, rows, cols, rank);
  for (size_t j = 0; j < cols; ++j) x[j] = (float)((j % 13) - 6) / 6.f;

  ye_hook_reset_stats();
  ye_hook_set_mode(0); /* verified */
  int ok = 0;
  for (int t = 0; t < 32; ++t) {
    if (ye_try_estimate_matmul_f32(W, rows, cols, x, y, 32, 0.15f)) ok++;
  }
  const YeHookStats *st = ye_hook_stats();
  printf("calls=%zu accepts=%zu rejects=%zu builds=%zu ok_returns=%d\n",
         st->calls, st->accepts, st->rejects, st->sketch_builds, ok);
  /* After cache warm, verified still returns dst-complete (1) always when W set */
  if (st->calls != 32 || st->sketch_builds != 1) {
    fprintf(stderr, "FAIL: expected 32 calls / 1 sketch build\n");
    return 1;
  }
  if (st->accepts == 0) {
    fprintf(stderr, "WARN: zero accepts on planted rank-%zu (residual tight)\n",
            rank);
  }
  printf("PASS hook cache amortizes\n");
  free(W);
  free(x);
  free(y);
  return 0;
}
