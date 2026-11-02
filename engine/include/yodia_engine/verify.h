#ifndef YODIA_ENGINE_VERIFY_H
#define YODIA_ENGINE_VERIFY_H

#include "estimate.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * VerifyGate — accept estimate only when within QualityBound of ExactPath.
 * Reject → caller must run ExactPath.
 */

typedef enum YeVerifyKind {
  YE_VERIFY_TOKEN = 1,
  YE_VERIFY_LOGIT = 2,
  YE_VERIFY_RESIDUAL = 3
} YeVerifyKind;

typedef struct YeVerifyRequest {
  YeVerifyKind kind;
  const YeEstimateResult *estimate;
  /* optional ExactPath sample for residual / logit compare */
  const YeTensor *exact_ref;
  const float *exact_logits;
  size_t vocab;
  int32_t draft_token;
  int32_t exact_token;
  float max_residual;
  float max_kl;
} YeVerifyRequest;

typedef struct YeVerifyResult {
  int accept; /* 1 = safe to emit estimate */
  float score;
  const char *reason;
} YeVerifyResult;

int ye_verify_gate(const YeVerifyRequest *req, YeVerifyResult *out);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_VERIFY_H */
