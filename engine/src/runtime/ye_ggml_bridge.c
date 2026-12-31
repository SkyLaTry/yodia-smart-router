/**
 * ggml MUL_MAT → EstimatePath bridge (compiled into ggml-cpu with
 * -DGGML_YE_IN_GGML).
 */
#ifdef GGML_YE_IN_GGML

#include "ggml.h"
#include "ggml-cpu.h"
#include "yodia_engine/hook.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ye_mode_from_env(void) {
  const char *m = getenv("YSR_QUALITY_MODE");
  if (!m) m = getenv("GGML_YE_MODE");
  if (!m) return 0; /* verified default */
  if (!strcmp(m, "verified")) return 0;
  if (!strcmp(m, "turbo_research") || !strcmp(m, "turbo")) return 2;
  return 1;
}

static int ye_enabled(void) {
  const char *e = getenv("GGML_YE_ESTIMATE");
  if (e && (!strcmp(e, "0") || !strcmp(e, "off") || !strcmp(e, "false")))
    return 0;
  return 1;
}

static size_t ye_sketch_dim(void) {
  const char *ks = getenv("GGML_YE_SKETCH_DIM");
  size_t k = ks ? (size_t)atoi(ks) : 48;
  if (k < 4) k = 4;
  if (k > 64) k = 64;
  return k;
}

static void ye_maybe_flush(void) {
  static size_t n = 0;
  if ((++n % 32) != 0) return;
  const char *home = getenv("YSR_HOME");
  char path[512];
  if (home && home[0])
    snprintf(path, sizeof(path), "%s/hook_stats.json", home);
  else {
    const char *h = getenv("HOME");
    if (!h) return;
    snprintf(path, sizeof(path), "%s/.yodia-smart-router/hook_stats.json", h);
  }
  ye_hook_flush_stats_file(path);
}

static int64_t ye_max_dequant_elems(void) {
  const char *e = getenv("GGML_YE_MAX_DEQUANT");
  if (e) return (int64_t)atoll(e);
  return 48LL * 1024 * 1024;
}

static float *ye_dequant_matrix(const struct ggml_tensor *src0, int64_t rows,
                                int64_t cols) {
  const struct ggml_type_traits *tt = ggml_get_type_traits(src0->type);
  if (!tt || !tt->to_float) return NULL;
  if (rows * cols > ye_max_dequant_elems()) return NULL;

  float *W = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
  if (!W) return NULL;

  for (int64_t i = 0; i < rows; ++i) {
    const void *row = (const char *)src0->data + (size_t)i * src0->nb[1];
    tt->to_float(row, W + (size_t)i * (size_t)cols, cols);
  }
  return W;
}

static void ye_apply_profile_gate_env(void) {
  const char *ar = getenv("YSR_YE_ACCEPT_RATE");
  if (!ar) ar = getenv("GGML_YE_ACCEPT_RATE");
  if (ar && ar[0]) ye_hook_set_profile_gate((float)atof(ar));
}

int ye_ggml_try_mul_mat(struct ggml_tensor *dst) {
  if (!ye_enabled() || !dst || !dst->src[0] || !dst->src[1]) return 0;

  static int once = 0;
  if (!once) {
    ye_hook_set_mode(ye_mode_from_env());
    ye_apply_profile_gate_env();
    once = 1;
  }

  const struct ggml_tensor *src0 = dst->src[0];
  const struct ggml_tensor *src1 = dst->src[1];

  if (src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return 0;
  if (dst->type != GGML_TYPE_F32) return 0;
  if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
      !ggml_is_contiguous(dst))
    return 0;
  if (src1->type != GGML_TYPE_F32) return 0;

  const int64_t cols = src0->ne[0];
  const int64_t rows = src0->ne[1];
  if (rows <= 0 || cols <= 0 || src1->ne[0] != cols) return 0;
  if (rows > 16384 || cols > 65536) return 0;

  const float *x = (const float *)src1->data;
  float *y = (float *)dst->data;
  if (!x || !y || !src0->data) return 0;

  const size_t k = ye_sketch_dim();
  const void *key = src0->data;
  const int mode = ye_mode_from_env();
  const int warm = ye_sketch_cache_ready(key, (size_t)rows, (size_t)cols);

  /* Calibrated/turbo warm: skip Exact most of the time. */
  if (warm && mode >= 1) {
    if (ye_try_estimate_matmul_keyed(key, NULL, (size_t)rows, (size_t)cols, x,
                                     y, k, 0.f)) {
      ye_maybe_flush();
      return 1;
    }
    return 0; /* audit sample → ExactPath */
  }

  float *W_owned = NULL;
  const float *W = NULL;
  if (src0->type == GGML_TYPE_F32) {
    W = (const float *)src0->data;
  } else {
    /* Need dense W for verified residual or first-touch sketch build. */
    if (!warm || mode == 0) {
      W_owned = ye_dequant_matrix(src0, rows, cols);
      if (!W_owned) return 0;
      W = W_owned;
    }
  }

  if (!warm && W) {
    if (!ye_sketch_cache_build(key, W, (size_t)rows, (size_t)cols, k)) {
      free(W_owned);
      return 0;
    }
  }

  if (!W) {
    free(W_owned);
    return 0;
  }

  int ok = ye_try_estimate_matmul_keyed(key, W, (size_t)rows, (size_t)cols, x,
                                        y, k, 0.f);
  free(W_owned);
  ye_maybe_flush();
  /* When W was available, keyed always fills y (estimate or Exact copy).
   * Treat as complete so ggml ExactPath is not run a second time. */
  (void)ok;
  return 1;
}

#else

int ye_ggml_try_mul_mat(void *dst) {
  (void)dst;
  return 0;
}

#endif /* GGML_YE_IN_GGML */
