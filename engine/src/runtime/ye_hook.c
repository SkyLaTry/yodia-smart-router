/**
 * In-kernel EstimatePath: amortized CountSketch + rangefinder (WΩ) caches.
 * VerifyGate residual vs Exact; profile gate widens Exact-audit period.
 */
#include "yodia_engine/hook.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  YE_CACHE_SLOTS = 8192,
  YE_MAX_SKETCH_K = 64,
  YE_METHOD_SKETCH = 0,
  YE_METHOD_RANGE = 1,
  YE_METHOD_LOWRANK = 2
};

typedef struct YeSketchCache {
  const void *key;
  size_t rows;
  size_t cols;
  size_t k;
  float *Ws;     /* CountSketch: rows x k */
  float *WOmega; /* Rangefinder: rows x k = W Ω */
  int preferred; /* YE_METHOD_* learned on audit */
  int live;
} YeSketchCache;

static YeHookStats g_hook;
static YeSketchCache g_cache[YE_CACHE_SLOTS];
static int g_mode = 1;
static size_t g_call_i = 0;
static float g_rel_budget = 0.2f;
static float g_profile_accept = -1.f;
static unsigned g_audit_period = 8;

void ye_hook_set_profile_gate(float accept_rate);

void ye_hook_set_mode(int mode) {
  g_mode = mode;
  if (mode == 0)
    g_rel_budget = 0.12f;
  else if (mode == 2)
    g_rel_budget = 0.35f;
  else
    g_rel_budget = 0.2f;
  /* Recompute audit period with current profile gate */
  ye_hook_set_profile_gate(g_profile_accept);
}

void ye_hook_set_profile_gate(float accept_rate) {
  g_profile_accept = accept_rate;
  unsigned base = 8;
  if (g_mode == 0) {
    g_audit_period = 1; /* verified: every call Exact-checks */
    return;
  }
  if (g_mode == 2) base = 32;
  if (accept_rate >= 0.f) {
    if (accept_rate >= 0.75f) base *= 4;
    else if (accept_rate >= 0.5f) base *= 2;
    else if (accept_rate < 0.15f) base = g_mode == 2 ? 8 : 4;
  }
  if (base < 1) base = 1;
  g_audit_period = base;
}

void ye_hook_reset_stats(void) { memset(&g_hook, 0, sizeof(g_hook)); }

const YeHookStats *ye_hook_stats(void) { return &g_hook; }

void ye_hook_flush_stats_file(const char *path) {
  if (!path) return;
  FILE *f = fopen(path, "w");
  if (!f) return;
  double ar =
      g_hook.calls ? (double)g_hook.accepts / (double)g_hook.calls : 0.0;
  fprintf(f,
          "{\"calls\":%zu,\"accepts\":%zu,\"rejects\":%zu,\"sketch_builds\":%zu,"
          "\"rangefinder_builds\":%zu,\"sketch_accepts\":%zu,"
          "\"rangefinder_accepts\":%zu,\"lowrank_accepts\":%zu,"
          "\"mode\":%d,\"profile_accept\":%.4f,\"audit_period\":%u,"
          "\"accept_rate\":%.6f}\n",
          g_hook.calls, g_hook.accepts, g_hook.rejects, g_hook.sketch_builds,
          g_hook.rangefinder_builds, g_hook.sketch_accepts,
          g_hook.rangefinder_accepts, g_hook.lowrank_accepts, g_mode,
          g_profile_accept, g_audit_period, ar);
  fclose(f);
}

static uint32_t ye_hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static size_t slot_for(const void *key) {
  size_t x = (size_t)(uintptr_t)key;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x % YE_CACHE_SLOTS;
}

static void free_slot(YeSketchCache *c) {
  if (c->Ws) free(c->Ws);
  if (c->WOmega) free(c->WOmega);
  memset(c, 0, sizeof(*c));
}

static YeSketchCache *cache_lookup(const void *key, size_t rows, size_t cols) {
  size_t start = slot_for(key);
  for (size_t n = 0; n < YE_CACHE_SLOTS; ++n) {
    YeSketchCache *c = &g_cache[(start + n) % YE_CACHE_SLOTS];
    if (!c->live) return NULL;
    if (c->key == key && c->rows == rows && c->cols == cols) return c;
  }
  return NULL;
}

static YeSketchCache *cache_claim(const void *key) {
  size_t start = slot_for(key);
  YeSketchCache *empty = NULL;
  for (size_t n = 0; n < YE_CACHE_SLOTS; ++n) {
    YeSketchCache *c = &g_cache[(start + n) % YE_CACHE_SLOTS];
    if (c->live && c->key == key) {
      free_slot(c);
      return c;
    }
    if (!c->live && !empty) empty = c;
  }
  if (empty) return empty;
  free_slot(&g_cache[start]);
  return &g_cache[start];
}

int ye_sketch_cache_ready(const void *key, size_t rows, size_t cols) {
  return cache_lookup(key, rows, cols) != NULL;
}

int ye_sketch_cache_build(const void *key, const float *W, size_t rows,
                          size_t cols, size_t sketch_dim) {
  if (!key || !W || rows == 0 || cols == 0) return 0;
  size_t k = sketch_dim ? sketch_dim : 32;
  if (k > YE_MAX_SKETCH_K) k = YE_MAX_SKETCH_K;
  if (k > cols) k = cols;
  if (k < 4) k = cols < 4 ? cols : 4;

  YeSketchCache *c = cache_claim(key);
  c->Ws = (float *)calloc(rows * k, sizeof(float));
  c->WOmega = (float *)calloc(rows * k, sizeof(float));
  if (!c->Ws || !c->WOmega) {
    free_slot(c);
    return 0;
  }

  /* CountSketch Ws */
  for (size_t j = 0; j < cols; ++j) {
    uint32_t h = ye_hash32((uint32_t)j + 0x9e3779b9u);
    size_t b = (size_t)(h % (uint32_t)k);
    float s = (h >> 1) & 1u ? 1.f : -1.f;
    for (size_t i = 0; i < rows; ++i)
      c->Ws[i * k + b] += s * W[i * cols + j];
  }
  g_hook.sketch_builds++;

  /* Rangefinder WΩ: Ω from deterministic hash */
  for (size_t j = 0; j < cols; ++j) {
    for (size_t t = 0; t < k; ++t) {
      uint32_t h = ye_hash32((uint32_t)(j * 131 + t * 17 + 0xabc));
      float o = ((h & 0xffff) / 65535.f) * 2.f - 1.f;
      for (size_t i = 0; i < rows; ++i)
        c->WOmega[i * k + t] += W[i * cols + j] * o;
    }
  }
  g_hook.rangefinder_builds++;

  c->key = key;
  c->rows = rows;
  c->cols = cols;
  c->k = k;
  c->preferred = YE_METHOD_SKETCH;
  c->live = 1;
  return 1;
}

static void apply_sketch(const YeSketchCache *c, const float *x, float *y) {
  float xs[YE_MAX_SKETCH_K];
  memset(xs, 0, sizeof(xs));
  for (size_t j = 0; j < c->cols; ++j) {
    uint32_t h = ye_hash32((uint32_t)j + 0x9e3779b9u);
    size_t b = (size_t)(h % (uint32_t)c->k);
    float s = (h >> 1) & 1u ? 1.f : -1.f;
    xs[b] += s * x[j];
  }
  for (size_t i = 0; i < c->rows; ++i) {
    float sum = 0.f;
    for (size_t b = 0; b < c->k; ++b) sum += c->Ws[i * c->k + b] * xs[b];
    y[i] = sum;
  }
}

/** Amortized rangefinder: y = (WΩ) u, u = (ΩᵀΩ)^{-1} Ωᵀ x */
static int apply_rangefinder(const YeSketchCache *c, const float *x, float *y) {
  if (!c->WOmega) return 0;
  size_t k = c->k;
  float z[YE_MAX_SKETCH_K];
  float G[YE_MAX_SKETCH_K * YE_MAX_SKETCH_K];
  float aug[YE_MAX_SKETCH_K * (YE_MAX_SKETCH_K + 1)];
  float u[YE_MAX_SKETCH_K];
  memset(z, 0, sizeof(z));
  memset(G, 0, sizeof(G));

  for (size_t j = 0; j < c->cols; ++j) {
    for (size_t t = 0; t < k; ++t) {
      uint32_t h = ye_hash32((uint32_t)(j * 131 + t * 17 + 0xabc));
      float o = ((h & 0xffff) / 65535.f) * 2.f - 1.f;
      z[t] += o * x[j];
    }
  }
  for (size_t j = 0; j < c->cols; ++j) {
    float ot[YE_MAX_SKETCH_K];
    for (size_t t = 0; t < k; ++t) {
      uint32_t h = ye_hash32((uint32_t)(j * 131 + t * 17 + 0xabc));
      ot[t] = ((h & 0xffff) / 65535.f) * 2.f - 1.f;
    }
    for (size_t a = 0; a < k; ++a)
      for (size_t b = 0; b < k; ++b) G[a * k + b] += ot[a] * ot[b];
  }
  for (size_t a = 0; a < k; ++a) {
    for (size_t b = 0; b < k; ++b) aug[a * (k + 1) + b] = G[a * k + b];
    aug[a * (k + 1) + k] = z[a];
  }
  for (size_t col = 0; col < k; ++col) {
    size_t piv = col;
    for (size_t r = col + 1; r < k; ++r)
      if (fabsf(aug[r * (k + 1) + col]) > fabsf(aug[piv * (k + 1) + col]))
        piv = r;
    for (size_t cc = 0; cc <= k; ++cc) {
      float tmp = aug[col * (k + 1) + cc];
      aug[col * (k + 1) + cc] = aug[piv * (k + 1) + cc];
      aug[piv * (k + 1) + cc] = tmp;
    }
    float diag = aug[col * (k + 1) + col];
    if (fabsf(diag) < 1e-12f) continue;
    for (size_t cc = 0; cc <= k; ++cc) aug[col * (k + 1) + cc] /= diag;
    for (size_t r = 0; r < k; ++r) {
      if (r == col) continue;
      float f = aug[r * (k + 1) + col];
      for (size_t cc = 0; cc <= k; ++cc)
        aug[r * (k + 1) + cc] -= f * aug[col * (k + 1) + cc];
    }
  }
  for (size_t a = 0; a < k; ++a) u[a] = aug[a * (k + 1) + k];
  for (size_t i = 0; i < c->rows; ++i) {
    float sum = 0.f;
    for (size_t t = 0; t < k; ++t) sum += c->WOmega[i * k + t] * u[t];
    y[i] = sum;
  }
  return 1;
}

static void apply_lowrank(const float *W, size_t rows, size_t cols,
                          const float *x, size_t rank, float *y) {
  memset(y, 0, rows * sizeof(float));
  size_t r = rank ? rank : 8;
  if (r > cols) r = cols;
  size_t step = cols / (r ? r : 1);
  if (step == 0) step = 1;
  float scale = (float)cols / (float)(r ? r : 1);
  for (size_t t = 0; t < r; ++t) {
    size_t c = t * step;
    if (c >= cols) c = cols - 1;
    float xv = x[c] * scale;
    for (size_t i = 0; i < rows; ++i) y[i] += W[i * cols + c] * xv;
  }
}

static float rel_l2(const float *a, const float *b, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  if (den < 1e-12) den = 1e-12;
  return (float)(sqrt(num) / sqrt(den));
}

static void exact_gemv(const float *W, size_t rows, size_t cols, const float *x,
                       float *y) {
  for (size_t i = 0; i < rows; ++i) {
    float sum = 0.f;
    for (size_t j = 0; j < cols; ++j) sum += W[i * cols + j] * x[j];
    y[i] = sum;
  }
}

static int within_budget(const float *y_hat, const float *y_ex, size_t n,
                         float budget) {
  if (budget < 1.f) return rel_l2(y_hat, y_ex, n) <= budget;
  double absr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)y_hat[i] - (double)y_ex[i];
    absr += d * d;
  }
  return sqrt(absr) <= budget;
}

int ye_try_estimate_matmul_keyed(const void *key, const float *W, size_t rows,
                                 size_t cols, const float *x, float *y_out,
                                 size_t sketch_dim, float max_residual) {
  if (!key || !x || !y_out || rows == 0 || cols == 0) return 0;
  if (rows > 16384 || cols > 65536) return 0;
  g_hook.calls++;
  g_call_i++;

  size_t k = sketch_dim ? sketch_dim : 32;
  YeSketchCache *c = cache_lookup(key, rows, cols);
  if (!c) {
    if (!W) {
      g_hook.rejects++;
      return 0;
    }
    if (!ye_sketch_cache_build(key, W, rows, cols, k)) {
      g_hook.rejects++;
      return 0;
    }
    c = cache_lookup(key, rows, cols);
    if (!c) {
      g_hook.rejects++;
      return 0;
    }
  }

  float *y_hat = (float *)malloc(rows * sizeof(float));
  if (!y_hat) {
    g_hook.rejects++;
    return 0;
  }

  /* Prefer learned method when warm */
  if (c->preferred == YE_METHOD_RANGE && c->WOmega)
    apply_rangefinder(c, x, y_hat);
  else
    apply_sketch(c, x, y_hat);

  int need_exact =
      (g_mode == 0) || ((g_call_i % (size_t)g_audit_period) == 0);

  if (!need_exact) {
    memcpy(y_out, y_hat, rows * sizeof(float));
    free(y_hat);
    g_hook.accepts++;
    if (c->preferred == YE_METHOD_RANGE) g_hook.rangefinder_accepts++;
    else g_hook.sketch_accepts++;
    return 1;
  }

  if (!W) {
    free(y_hat);
    g_hook.rejects++;
    return 0;
  }

  float *y_ex = (float *)malloc(rows * sizeof(float));
  if (!y_ex) {
    free(y_hat);
    g_hook.rejects++;
    return 0;
  }
  exact_gemv(W, rows, cols, x, y_ex);
  float budget = max_residual > 0.f ? max_residual : g_rel_budget;

  int accept = within_budget(y_hat, y_ex, rows, budget);
  int method = c->preferred;

  if (!accept && c->WOmega) {
    apply_rangefinder(c, x, y_hat);
    if (within_budget(y_hat, y_ex, rows, budget)) {
      accept = 1;
      method = YE_METHOD_RANGE;
    }
  }
  if (!accept) {
    apply_lowrank(W, rows, cols, x, k < 8 ? k : 8, y_hat);
    if (within_budget(y_hat, y_ex, rows, budget)) {
      accept = 1;
      method = YE_METHOD_LOWRANK;
    }
  }

  if (accept) {
    memcpy(y_out, y_hat, rows * sizeof(float));
    g_hook.accepts++;
    c->preferred = method;
    if (method == YE_METHOD_RANGE) g_hook.rangefinder_accepts++;
    else if (method == YE_METHOD_LOWRANK) g_hook.lowrank_accepts++;
    else g_hook.sketch_accepts++;
  } else {
    memcpy(y_out, y_ex, rows * sizeof(float));
    g_hook.rejects++;
  }
  free(y_hat);
  free(y_ex);
  return 1;
}

int ye_try_estimate_matmul_f32(const float *W, size_t rows, size_t cols,
                               const float *x, float *y_out, size_t sketch_dim,
                               float max_residual) {
  if (!W) return 0;
  return ye_try_estimate_matmul_keyed((const void *)W, W, rows, cols, x, y_out,
                                      sketch_dim, max_residual);
}
