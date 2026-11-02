#ifndef YODIA_ENGINE_QUALITY_H
#define YODIA_ENGINE_QUALITY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum YeQualityMode {
  YE_QUALITY_VERIFIED = 0,     /* default — no silent drop */
  YE_QUALITY_CALIBRATED = 1,   /* + periodic ExactPath audits */
  YE_QUALITY_TURBO_RESEARCH = 2 /* aggressive; may warn */
} YeQualityMode;

typedef struct YeQualityBound {
  YeQualityMode mode;
  float max_residual;
  float max_kl;
  float min_token_agree; /* 0..1 vs ExactPath over audit window */
  size_t audit_every_n;
} YeQualityBound;

typedef struct YeQualityReport {
  size_t accepts;
  size_t rejects;
  size_t exact_fallbacks;
  float token_agree;
  float mean_kl;
  int within_bound;
} YeQualityReport;

YeQualityBound ye_quality_default_bound(YeQualityMode mode);

int ye_quality_update(YeQualityReport *rep, int accepted, float kl,
                      int token_match);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_QUALITY_H */
