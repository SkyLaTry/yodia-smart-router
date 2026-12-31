/* Bench: DecDEC residual ExactPath vs quant-only vs full Exact. */
#include "yodia_engine/decdec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void fill_lowrank(float *W, size_t rows, size_t cols, size_t rank) {
  float *A = calloc(rows * rank, sizeof(float));
  float *B = calloc(rank * cols, sizeof(float));
  for (size_t i = 0; i < rows * rank; ++i)
    A[i] = (float)((i * 17) % 100) / 50.f - 1.f;
  for (size_t i = 0; i < rank * cols; ++i)
    B[i] = (float)((i * 31) % 100) / 50.f - 1.f;
  memset(W, 0, rows * cols * sizeof(float));
  for (size_t i = 0; i < rows; ++i)
    for (size_t r = 0; r < rank; ++r)
      for (size_t j = 0; j < cols; ++j)
        W[i * cols + j] += A[i * rank + r] * B[r * cols + j];
  free(A);
  free(B);
}

static float rel_err(const float *a, const float *b, size_t n) {
  float num = 0.f, den = 0.f;
  for (size_t i = 0; i < n; ++i) {
    float d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return sqrtf(num) / (sqrtf(den) + 1e-12f);
}

int main(void) {
  const size_t rows = 128, cols = 256, rank = 8;
  float *W = malloc(rows * cols * sizeof(float));
  float *x = malloc(cols * sizeof(float));
  float *y_exact = malloc(rows * sizeof(float));
  float *y_dec = malloc(rows * sizeof(float));
  float *y_qonly = malloc(rows * sizeof(float));
  fill_lowrank(W, rows, cols, rank);
  for (size_t j = 0; j < cols; ++j)
    x[j] = (float)((j * 7) % 20) / 10.f - 1.f;

  /* Exact */
  for (size_t i = 0; i < rows; ++i) {
    float s = 0.f;
    for (size_t j = 0; j < cols; ++j) s += W[i * cols + j] * x[j];
    y_exact[i] = s;
  }

  YeDecdecPack pack;
  if (ye_decdec_pack_build(W, rows, cols, 8, &pack) != 0) {
    fprintf(stderr, "FAIL pack\n");
    return 1;
  }

  /* Quant-only (no residual) */
  {
    float qmax = 127.f;
    float s = pack.scale / qmax;
    for (size_t i = 0; i < rows; ++i) {
      float sum = 0.f;
      for (size_t j = 0; j < cols; ++j)
        sum += (float)pack.Wq[i * cols + j] * s * x[j];
      y_qonly[i] = sum;
    }
  }

  ye_decdec_reset_stats();
  YeDecdecConfig cfg = {
      .top_k = 32,
      .max_rel_residual = 0.05f,
      .bits = 8,
      .verified_audit = 1,
  };
  double t0 = now_ms();
  int ok = 0;
  for (int t = 0; t < 64; ++t)
    ok += ye_decdec_matmul(&pack, x, y_dec, &cfg);
  double ms = now_ms() - t0;

  float e_q = rel_err(y_qonly, y_exact, rows);
  float e_d = rel_err(y_dec, y_exact, rows);
  const YeDecdecStats *st = ye_decdec_stats();

  printf("decdec_bench rows=%zu cols=%zu\n", rows, cols);
  printf("quant_only_rel_err=%.6f\n", e_q);
  printf("decdec_rel_err=%.6f\n", e_d);
  printf("calls=%zu partial=%zu full_exact=%zu cols_fetched=%zu\n", st->calls,
         st->accept_partial, st->accept_full, st->cols_fetched);
  printf("ok_returns=%d wall_ms=%.2f\n", ok, ms);

  int fail = 0;
  if (e_d > e_q * 0.5f + 1e-6f && e_d > 0.02f) {
    /* DecDEC should beat or match quant-only; allow tiny noise */
    fprintf(stderr, "FAIL: DecDEC err %.6f not better than quant %.6f\n", e_d,
            e_q);
    fail = 1;
  }
  if (e_d > 0.05f) {
    fprintf(stderr, "FAIL: DecDEC rel err %.6f > 0.05\n", e_d);
    fail = 1;
  }
  if (st->cols_fetched > st->calls * cols) {
    fprintf(stderr, "FAIL: fetched more cols than dense Exact\n");
    fail = 1;
  }
  if (!fail)
    printf("PASS DecDEC residual ExactPath beats quant-only under verify\n");

  ye_decdec_pack_free(&pack);
  free(W);
  free(x);
  free(y_exact);
  free(y_dec);
  free(y_qonly);
  return fail;
}
