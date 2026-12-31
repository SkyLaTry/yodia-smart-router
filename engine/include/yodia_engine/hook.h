#ifndef YODIA_ENGINE_HOOK_H
#define YODIA_ENGINE_HOOK_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct YeHookStats {
  size_t calls;
  size_t accepts;
  size_t rejects;
  size_t sketch_builds;
  size_t rangefinder_builds;
  size_t sketch_accepts;
  size_t rangefinder_accepts;
  size_t lowrank_accepts;
} YeHookStats;

const YeHookStats *ye_hook_stats(void);
void ye_hook_reset_stats(void);
/** 0=verified (Exact residual always), 1=calibrated, 2=turbo */
void ye_hook_set_mode(int mode);
/**
 * Profile gate: measured EstimatePath accept_rate in [0,1].
 * Raises Exact-audit period when high (fewer Exact checks in calibrated/turbo).
 */
void ye_hook_set_profile_gate(float accept_rate);
void ye_hook_flush_stats_file(const char *path);

/**
 * Build / refresh CountSketch (+ rangefinder WΩ) cache for weight key.
 * W is row-major float[rows * cols]. Safe to free W after return.
 */
int ye_sketch_cache_build(const void *key, const float *W, size_t rows,
                          size_t cols, size_t sketch_dim);

/** 1 if a live sketch exists for key with matching dims. */
int ye_sketch_cache_ready(const void *key, size_t rows, size_t cols);

/**
 * Apply amortized EstimatePath + VerifyGate. Returns 1 if y_out is final
 * (skip Exact), 0 if caller must ExactPath.
 */
int ye_try_estimate_matmul_f32(const float *W, size_t rows, size_t cols,
                               const float *x, float *y_out, size_t sketch_dim,
                               float max_residual);

int ye_try_estimate_matmul_keyed(const void *key, const float *W, size_t rows,
                                 size_t cols, const float *x, float *y_out,
                                 size_t sketch_dim, float max_residual);

#ifdef __cplusplus
}
#endif

#endif
