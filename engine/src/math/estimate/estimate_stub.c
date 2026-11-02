#include "yodia_engine/estimate.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic hash for CountSketch / rangefinder (no libc rand). */
static uint32_t ye_hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static float ye_sign(uint32_t h) { return (h & 1u) ? 1.f : -1.f; }

static int sketch_matmul(const YeTensor *W, const YeTensor *x, size_t k,
                         YeEstimateResult *out) {
  if (!W || !x || !W->data || !x->data || !out) return -1;
  if (W->cols != x->rows || x->cols != 1) return -2;
  if (k == 0) k = 16;
  if (k > W->cols) k = W->cols;

  float *Ws = (float *)calloc(W->rows * k, sizeof(float));
  float *xs = (float *)calloc(k, sizeof(float));
  float *y = (float *)calloc(W->rows, sizeof(float));
  if (!Ws || !xs || !y) {
    free(Ws);
    free(xs);
    free(y);
    return -3;
  }

  for (size_t j = 0; j < W->cols; ++j) {
    uint32_t h = ye_hash32((uint32_t)j + 0x9e3779b9u);
    size_t b = (size_t)(h % (uint32_t)k);
    float s = ye_sign(h >> 1);
    xs[b] += s * x->data[j];
    for (size_t i = 0; i < W->rows; ++i)
      Ws[i * k + b] += s * W->data[i * W->cols + j];
  }
  for (size_t i = 0; i < W->rows; ++i) {
    float sum = 0.f;
    for (size_t b = 0; b < k; ++b) sum += Ws[i * k + b] * xs[b];
    y[i] = sum;
  }
  free(Ws);
  free(xs);
  out->y_hat.data = y;
  out->y_hat.rows = W->rows;
  out->y_hat.cols = 1;
  out->ok = 1;
  float ratio = (float)k / (float)(W->cols ? W->cols : 1);
  out->confidence = ratio > 1.f ? 1.f : ratio;
  return 0;
}

/** Column-subset low-rank style partial matmul. */
static int lowrank_matmul(const YeTensor *W, const YeTensor *x, size_t rank,
                          YeEstimateResult *out) {
  if (!W || !x || !out) return -1;
  if (W->cols != x->rows || x->cols != 1) return -2;
  size_t r = rank ? rank : 8;
  if (r > W->cols) r = W->cols;
  if (r > W->rows) r = W->rows;
  if (r == 0) return -2;

  float *y = (float *)calloc(W->rows, sizeof(float));
  if (!y) return -3;
  size_t step = W->cols / r;
  if (step == 0) step = 1;
  float scale = (float)W->cols / (float)r;
  for (size_t t = 0; t < r; ++t) {
    size_t c = t * step;
    if (c >= W->cols) c = W->cols - 1;
    float xv = x->data[c] * scale;
    for (size_t i = 0; i < W->rows; ++i)
      y[i] += W->data[i * W->cols + c] * xv;
  }
  out->y_hat.data = y;
  out->y_hat.rows = W->rows;
  out->y_hat.cols = 1;
  out->ok = 1;
  out->confidence = (float)r / (float)W->cols;
  return 0;
}

/**
 * Right-sketch rangefinder (TS mirror): project x onto random Ω then W x̂.
 * Often lower residual than CountSketch on dense W at moderate k.
 */
static int rangefinder_matmul(const YeTensor *W, const YeTensor *x, size_t k,
                              YeEstimateResult *out) {
  if (!W || !x || !out) return -1;
  if (W->cols != x->rows || x->cols != 1) return -2;
  if (k < 2) k = 2;
  if (k > W->cols) k = W->cols;

  float *Omega = (float *)malloc(W->cols * k * sizeof(float));
  float *z = (float *)calloc(k, sizeof(float));
  float *G = (float *)calloc(k * k, sizeof(float));
  float *aug = (float *)calloc(k * (k + 1), sizeof(float));
  float *u = (float *)calloc(k, sizeof(float));
  float *xHat = (float *)calloc(W->cols, sizeof(float));
  float *y = (float *)calloc(W->rows, sizeof(float));
  if (!Omega || !z || !G || !aug || !u || !xHat || !y) {
    free(Omega);
    free(z);
    free(G);
    free(aug);
    free(u);
    free(xHat);
    free(y);
    return -3;
  }

  for (size_t j = 0; j < W->cols; ++j) {
    for (size_t t = 0; t < k; ++t) {
      uint32_t h = ye_hash32((uint32_t)(j * 131 + t * 17 + 0xabc));
      Omega[j * k + t] = ((h & 0xffff) / 65535.f) * 2.f - 1.f;
    }
  }
  for (size_t t = 0; t < k; ++t) {
    float s = 0.f;
    for (size_t j = 0; j < W->cols; ++j) s += Omega[j * k + t] * x->data[j];
    z[t] = s;
  }
  for (size_t a = 0; a < k; ++a)
    for (size_t b = 0; b < k; ++b) {
      float s = 0.f;
      for (size_t j = 0; j < W->cols; ++j)
        s += Omega[j * k + a] * Omega[j * k + b];
      G[a * k + b] = s;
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
    for (size_t c = 0; c <= k; ++c) {
      float tmp = aug[col * (k + 1) + c];
      aug[col * (k + 1) + c] = aug[piv * (k + 1) + c];
      aug[piv * (k + 1) + c] = tmp;
    }
    float diag = aug[col * (k + 1) + col];
    if (fabsf(diag) < 1e-12f) continue;
    for (size_t c = 0; c <= k; ++c) aug[col * (k + 1) + c] /= diag;
    for (size_t r = 0; r < k; ++r) {
      if (r == col) continue;
      float f = aug[r * (k + 1) + col];
      for (size_t c = 0; c <= k; ++c)
        aug[r * (k + 1) + c] -= f * aug[col * (k + 1) + c];
    }
  }
  for (size_t a = 0; a < k; ++a) u[a] = aug[a * (k + 1) + k];
  for (size_t j = 0; j < W->cols; ++j) {
    float s = 0.f;
    for (size_t t = 0; t < k; ++t) s += Omega[j * k + t] * u[t];
    xHat[j] = s;
  }
  for (size_t i = 0; i < W->rows; ++i) {
    float sum = 0.f;
    for (size_t j = 0; j < W->cols; ++j)
      sum += W->data[i * W->cols + j] * xHat[j];
    y[i] = sum;
  }

  free(Omega);
  free(z);
  free(G);
  free(aug);
  free(u);
  free(xHat);
  out->y_hat.data = y;
  out->y_hat.rows = W->rows;
  out->y_hat.cols = 1;
  out->ok = 1;
  out->confidence = (float)k / (float)W->cols;
  return 0;
}

int ye_estimate_matmul(YeExactContext *ctx, const YeEstimateRequest *req,
                       YeEstimateResult *out) {
  (void)ctx;
  if (!out) return -1;
  out->ok = 0;
  out->confidence = 0.f;
  out->y_hat.data = 0;
  out->y_hat.rows = 0;
  out->y_hat.cols = 0;
  if (!req || !req->W || !req->x) return 0;
  if (req->kind == YE_EST_NONE) return 0;

  size_t k = req->sketch_dim ? req->sketch_dim : 32;
  if (req->kind == YE_EST_SKETCH) return sketch_matmul(req->W, req->x, k, out);
  if (req->kind == YE_EST_LOWRANK) return lowrank_matmul(req->W, req->x, k, out);
  if (req->kind == YE_EST_SPARSE || req->kind == YE_EST_POLY)
    return rangefinder_matmul(req->W, req->x, k, out);
  if (req->kind == YE_EST_GEOMETRIC)
    return rangefinder_matmul(req->W, req->x, k, out);

  return sketch_matmul(req->W, req->x, k, out);
}

int ye_estimate_attention(YeExactContext *ctx, YeEstimateKind kind,
                          const YeTensor *Q, const YeTensor *K, const YeTensor *V,
                          YeEstimateResult *out) {
  (void)ctx;
  (void)kind;
  (void)Q;
  (void)K;
  (void)V;
  if (!out) return -1;
  out->ok = 0;
  out->confidence = 0.f;
  return 0;
}
