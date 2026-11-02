#ifndef YODIA_ENGINE_PIPELINE_H
#define YODIA_ENGINE_PIPELINE_H

#include "exact.h"
#include "quality.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Estimate→Verify→Exact matmul. Returns 1 accept, 0 exact fallback, <0 error. */
int ye_pipeline_matmul(YeExactContext *ctx, const YeTensor *W, const YeTensor *x,
                       YeTensor *y_out, size_t sketch_dim, float max_residual,
                       YeQualityReport *rep);

/** Adaptive sketch_dim search. Returns 1 if some k accepted. */
int ye_calibrate_sketch_dim(YeExactContext *ctx, const YeTensor *W,
                            const YeTensor *x, size_t k_min, size_t k_max,
                            float max_residual, size_t *out_k,
                            float *out_residual);

#ifdef __cplusplus
}
#endif

#endif
