#ifndef YODIA_ENGINE_ESTIMATE_H
#define YODIA_ENGINE_ESTIMATE_H

#include "exact.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * EstimatePath — cheap surrogate (sketch / low-rank / geometric / sparse).
 * Bootstrap stub may always fail soft so VerifyGate rejects → ExactPath.
 */

typedef enum YeEstimateKind {
  YE_EST_NONE = 0,
  YE_EST_SKETCH = 1,
  YE_EST_LOWRANK = 2,
  YE_EST_GEOMETRIC = 3,
  YE_EST_SPARSE = 4,
  YE_EST_POLY = 5
} YeEstimateKind;

typedef struct YeEstimateRequest {
  YeEstimateKind kind;
  const YeTensor *W;
  const YeTensor *x;
  /* optional geometric / sketch params */
  size_t sketch_dim;
  float residual_budget;
} YeEstimateRequest;

typedef struct YeEstimateResult {
  YeTensor y_hat;
  float confidence; /* 0..1 heuristic */
  int ok;           /* 0 = estimate unavailable */
} YeEstimateResult;

/** Produce y_hat ≈ W x. ok=0 means caller must use ExactPath. */
int ye_estimate_matmul(YeExactContext *ctx, const YeEstimateRequest *req,
                       YeEstimateResult *out);

/** Cheap attention surrogate (e.g. linear / LSH). */
int ye_estimate_attention(YeExactContext *ctx, YeEstimateKind kind,
                          const YeTensor *Q, const YeTensor *K, const YeTensor *V,
                          YeEstimateResult *out);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_ESTIMATE_H */
