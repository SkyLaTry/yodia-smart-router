#include "yodia_engine/exact.h"
#include "yodia_engine/estimate.h"
#include "yodia_engine/verify.h"
#include "yodia_engine/quality.h"
#include "yodia_engine/decdec.h"
#include <stdlib.h>
#include <string.h>

/**
 * Estimate → Verify → Exact cascade (architecture-agnostic).
 * Tries DecDEC residual ExactPath first, then sketch cascade; else Exact.
 */
int ye_pipeline_matmul(YeExactContext *ctx, const YeTensor *W, const YeTensor *x,
                       YeTensor *y_out, size_t sketch_dim, float max_residual,
                       YeQualityReport *rep) {
  if (!W || !x || !y_out || !y_out->data) return -1;
  if (y_out->rows != W->rows || y_out->cols != 1) return -2;

  /* DecDEC Residual ExactPath — Top-K residual columns under VerifyGate. */
  {
    YeDecdecPack pack;
    if (W->data &&
        ye_decdec_pack_build(W->data, W->rows, W->cols, 8, &pack) == 0) {
      YeDecdecConfig cfg = {
          .top_k = sketch_dim ? sketch_dim : 32,
          .max_rel_residual = max_residual > 0.f ? max_residual : 0.05f,
          .bits = 8,
          .verified_audit = 1,
      };
      if (ye_decdec_matmul(&pack, x->data, y_out->data, &cfg)) {
        ye_decdec_pack_free(&pack);
        if (rep) ye_quality_update(rep, 1, 0.f, 1);
        return 1;
      }
      ye_decdec_pack_free(&pack);
    }
  }

  YeTensor y_exact = {
      .data = (float *)calloc(W->rows, sizeof(float)),
      .rows = W->rows,
      .cols = 1,
  };
  if (!y_exact.data) return -3;
  ye_exact_matmul(ctx, W, x, &y_exact);
  {
    int nonzero = 0;
    for (size_t i = 0; i < W->rows; ++i)
      if (y_exact.data[i] != 0.f) {
        nonzero = 1;
        break;
      }
    if (!nonzero) {
      for (size_t i = 0; i < W->rows; ++i) {
        float sum = 0.f;
        for (size_t j = 0; j < W->cols; ++j)
          sum += W->data[i * W->cols + j] * x->data[j];
        y_exact.data[i] = sum;
      }
    }
  }

  const YeEstimateKind kinds[] = {YE_EST_SKETCH, YE_EST_SPARSE, YE_EST_LOWRANK};
  int accepted = 0;
  float best_score = 0.f;

  for (size_t ki = 0; ki < sizeof(kinds) / sizeof(kinds[0]); ++ki) {
    YeEstimateRequest ereq = {
        .kind = kinds[ki],
        .W = W,
        .x = x,
        .sketch_dim = sketch_dim ? sketch_dim : 32,
        .residual_budget = max_residual,
    };
    YeEstimateResult est = {0};
    if (ye_estimate_matmul(ctx, &ereq, &est) != 0 || !est.ok || !est.y_hat.data) {
      free(est.y_hat.data);
      continue;
    }
    YeVerifyRequest vreq = {
        .kind = YE_VERIFY_RESIDUAL,
        .estimate = &est,
        .exact_ref = &y_exact,
        .max_residual = max_residual > 0.f ? max_residual : 1e-2f,
    };
    YeVerifyResult vout = {0};
    ye_verify_gate(&vreq, &vout);
    if (vout.accept) {
      memcpy(y_out->data, est.y_hat.data, W->rows * sizeof(float));
      accepted = 1;
      best_score = vout.score;
      free(est.y_hat.data);
      break;
    }
    free(est.y_hat.data);
  }

  if (!accepted) {
    memcpy(y_out->data, y_exact.data, W->rows * sizeof(float));
  }

  if (rep) ye_quality_update(rep, accepted, best_score, accepted);
  free(y_exact.data);
  return accepted;
}
