#include "yodia_engine/quality.h"
#include <stddef.h>

YeQualityBound ye_quality_default_bound(YeQualityMode mode) {
  YeQualityBound b;
  b.mode = mode;
  b.max_residual = 1e-3f;
  b.max_kl = 0.05f;
  b.min_token_agree = 0.99f;
  b.audit_every_n = 256;
  if (mode == YE_QUALITY_TURBO_RESEARCH) {
    b.max_residual = 1e-2f;
    b.max_kl = 0.2f;
    b.min_token_agree = 0.90f;
  }
  return b;
}

int ye_quality_update(YeQualityReport *rep, int accepted, float kl,
                      int token_match) {
  if (!rep) return -1;
  if (accepted)
    rep->accepts++;
  else {
    rep->rejects++;
    rep->exact_fallbacks++;
  }
  size_t total = rep->accepts + rep->rejects;
  if (total == 0) return 0;
  if (token_match)
    rep->token_agree =
        (rep->token_agree * (float)(total - 1) + 1.f) / (float)total;
  else
    rep->token_agree =
        (rep->token_agree * (float)(total - 1) + 0.f) / (float)total;
  rep->mean_kl = (rep->mean_kl * (float)(total - 1) + kl) / (float)total;
  rep->within_bound = rep->token_agree >= 0.99f && rep->mean_kl <= 0.05f;
  return 0;
}
