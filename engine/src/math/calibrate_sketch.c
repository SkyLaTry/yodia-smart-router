#include "yodia_engine/estimate.h"
#include "yodia_engine/exact.h"
#include "yodia_engine/verify.h"
#include <stdlib.h>

int ye_calibrate_sketch_dim(YeExactContext *ctx, const YeTensor *W,
                            const YeTensor *x, size_t k_min, size_t k_max,
                            float max_residual, size_t *out_k,
                            float *out_residual) {
  if (!W || !x || !out_k) return -1;
  if (k_min < 2) k_min = 2;
  if (k_max < k_min) k_max = k_min;
  if (k_max > W->cols) k_max = W->cols;

  YeTensor y_exact = {
      .data = (float *)calloc(W->rows, sizeof(float)),
      .rows = W->rows,
      .cols = 1,
  };
  if (!y_exact.data) return -2;
  ye_exact_matmul(ctx, W, x, &y_exact);

  size_t best_k = k_max;
  float best_r = 1e30f;
  int accepted = 0;
  float budget = max_residual > 0.f ? max_residual : 1e-2f;

  size_t ks[16];
  size_t nks = 0;
  for (size_t k = k_min; k <= k_max && nks < 16; ) {
    ks[nks++] = k;
    if (k >= k_max) break;
    size_t next = k * 2;
    if (next <= k || next > k_max) {
      if (ks[nks - 1] != k_max) ks[nks++] = k_max;
      break;
    }
    k = next;
  }

  for (size_t i = 0; i < nks; ++i) {
    size_t k = ks[i];
    YeEstimateRequest ereq = {
        .kind = YE_EST_SKETCH,
        .W = W,
        .x = x,
        .sketch_dim = k,
        .residual_budget = budget,
    };
    YeEstimateResult est = {0};
    ye_estimate_matmul(ctx, &ereq, &est);
    if (!est.ok || !est.y_hat.data) continue;

    YeVerifyRequest vreq = {
        .kind = YE_VERIFY_RESIDUAL,
        .estimate = &est,
        .exact_ref = &y_exact,
        .max_residual = budget,
    };
    YeVerifyResult vout = {0};
    ye_verify_gate(&vreq, &vout);
    if (vout.score < best_r) {
      best_r = vout.score;
      best_k = k;
    }
    if (vout.accept) {
      accepted = 1;
      best_k = k;
      best_r = vout.score;
      free(est.y_hat.data);
      break;
    }
    free(est.y_hat.data);
  }

  *out_k = best_k;
  if (out_residual) *out_residual = best_r;
  free(y_exact.data);
  return accepted;
}
