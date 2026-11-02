/**
 * DecDEC Residual ExactPath — fundamental Estimate→Correct→Verify for fitless.
 */
#include "yodia_engine/decdec.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static YeDecdecStats g_st;

const YeDecdecStats *ye_decdec_stats(void) { return &g_st; }
void ye_decdec_reset_stats(void) { memset(&g_st, 0, sizeof(g_st)); }

static float ye_absmax(const float *W, size_t n) {
  float m = 0.f;
  for (size_t i = 0; i < n; ++i) {
    float a = fabsf(W[i]);
    if (a > m) m = a;
  }
  return m > 1e-12f ? m : 1.f;
}

int ye_decdec_pack_build(const float *W, size_t rows, size_t cols, int bits,
                         YeDecdecPack *out) {
  if (!W || !out || rows == 0 || cols == 0) return -1;
  if (bits != 4 && bits != 8) bits = 8;
  memset(out, 0, sizeof(*out));
  out->rows = rows;
  out->cols = cols;
  out->bits = bits;
  size_t n = rows * cols;
  out->scale = ye_absmax(W, n);
  float qmax = bits == 4 ? 7.f : 127.f;
  out->Wq = (int8_t *)malloc(n * sizeof(int8_t));
  out->R = (float *)malloc(n * sizeof(float));
  if (!out->Wq || !out->R) {
    free(out->Wq);
    free(out->R);
    memset(out, 0, sizeof(*out));
    return -2;
  }
  out->owns_R = 1;
  for (size_t i = 0; i < n; ++i) {
    float q = nearbyintf(W[i] / out->scale * qmax);
    if (q > qmax) q = qmax;
    if (q < -qmax) q = -qmax;
    out->Wq[i] = (int8_t)q;
    float deq = ((float)out->Wq[i] / qmax) * out->scale;
    out->R[i] = W[i] - deq;
  }
  return 0;
}

void ye_decdec_pack_free(YeDecdecPack *p) {
  if (!p) return;
  free(p->Wq);
  if (p->owns_R) free(p->R);
  memset(p, 0, sizeof(*p));
}

static void gemv_q(const YeDecdecPack *p, const float *x, float *y) {
  float qmax = p->bits == 4 ? 7.f : 127.f;
  float s = p->scale / qmax;
  for (size_t i = 0; i < p->rows; ++i) {
    float sum = 0.f;
    const int8_t *row = p->Wq + i * p->cols;
    for (size_t j = 0; j < p->cols; ++j)
      sum += (float)row[j] * s * x[j];
    y[i] = sum;
  }
}

static void gemv_exact(const float *W, size_t rows, size_t cols, const float *x,
                       float *y) {
  for (size_t i = 0; i < rows; ++i) {
    float sum = 0.f;
    for (size_t j = 0; j < cols; ++j)
      sum += W[i * cols + j] * x[j];
    y[i] = sum;
  }
}

static void gemv_residual_cols(const YeDecdecPack *p, const float *x,
                               const size_t *idx, size_t k, float *y) {
  memset(y, 0, p->rows * sizeof(float));
  if (!p->R) return;
  for (size_t t = 0; t < k; ++t) {
    size_t j = idx[t];
    float xv = x[j];
    for (size_t i = 0; i < p->rows; ++i)
      y[i] += p->R[i * p->cols + j] * xv;
  }
}

/** Select Top-K columns by |x_j|. */
static size_t select_topk(const float *x, size_t cols, size_t k, size_t *idx) {
  if (k > cols) k = cols;
  if (k == 0) k = 1;
  for (size_t t = 0; t < k; ++t) {
    size_t best = 0;
    float bv = -1.f;
    for (size_t j = 0; j < cols; ++j) {
      int taken = 0;
      for (size_t u = 0; u < t; ++u)
        if (idx[u] == j) {
          taken = 1;
          break;
        }
      if (taken) continue;
      float a = fabsf(x[j]);
      if (a > bv) {
        bv = a;
        best = j;
      }
    }
    idx[t] = best;
  }
  return k;
}

int ye_decdec_residual_gate(const YeDecdecPack *pack, const float *x,
                            size_t top_k, float max_rel, float *energy_out) {
  if (!pack || !x || !pack->R) return 0;
  size_t k = top_k ? top_k : (size_t)sqrt((double)pack->cols);
  if (k < 1) k = 1;
  if (k > pack->cols) k = pack->cols;
  size_t *idx = (size_t *)malloc(k * sizeof(size_t));
  if (!idx) return 0;
  select_topk(x, pack->cols, k, idx);

  float xn = 0.f;
  for (size_t j = 0; j < pack->cols; ++j) xn += x[j] * x[j];
  xn = sqrtf(xn) + 1e-12f;

  /* Frobenius-ish bound: ||R_S x_S|| ≤ ||R_S||_F ||x_S|| */
  float rF = 0.f, xS = 0.f;
  for (size_t t = 0; t < k; ++t) {
    size_t j = idx[t];
    xS += x[j] * x[j];
    for (size_t i = 0; i < pack->rows; ++i) {
      float v = pack->R[i * pack->cols + j];
      rF += v * v;
    }
  }
  free(idx);
  float energy = sqrtf(rF) * sqrtf(xS) / xn;
  if (energy_out) *energy_out = energy;
  g_st.sketch_gates++;
  return energy <= max_rel;
}

int ye_decdec_matmul(const YeDecdecPack *pack, const float *x, float *y_out,
                     const YeDecdecConfig *cfg) {
  if (!pack || !x || !y_out || !pack->Wq) return 0;
  g_st.calls++;

  YeDecdecConfig local = {
      .top_k = 0,
      .max_rel_residual = 0.05f,
      .bits = pack->bits,
      .verified_audit = 1,
  };
  if (cfg) local = *cfg;

  size_t k = local.top_k;
  if (k == 0) k = (size_t)sqrt((double)pack->cols);
  if (k < 4) k = 4;
  if (k > pack->cols) k = pack->cols;

  float *y0 = (float *)malloc(pack->rows * sizeof(float));
  float *yR = (float *)malloc(pack->rows * sizeof(float));
  float *yE = (float *)malloc(pack->rows * sizeof(float));
  size_t *idx = (size_t *)malloc(k * sizeof(size_t));
  if (!y0 || !yR || !yE || !idx) {
    free(y0);
    free(yR);
    free(yE);
    free(idx);
    return 0;
  }

  gemv_q(pack, x, y0);
  select_topk(x, pack->cols, k, idx);
  gemv_residual_cols(pack, x, idx, k, yR);
  g_st.cols_fetched += k;

  for (size_t i = 0; i < pack->rows; ++i)
    y_out[i] = y0[i] + yR[i];

  /* Reconstruct dense W = dequant(Wq)+R for Exact audit when R present */
  int accept = 1;
  if (local.verified_audit && pack->R) {
    float qmax = pack->bits == 4 ? 7.f : 127.f;
    float *W = (float *)malloc(pack->rows * pack->cols * sizeof(float));
    if (W) {
      for (size_t i = 0; i < pack->rows * pack->cols; ++i) {
        float deq = ((float)pack->Wq[i] / qmax) * pack->scale;
        W[i] = deq + pack->R[i];
      }
      gemv_exact(W, pack->rows, pack->cols, x, yE);
      float num = 0.f, den = 0.f;
      for (size_t i = 0; i < pack->rows; ++i) {
        float d = y_out[i] - yE[i];
        num += d * d;
        den += yE[i] * yE[i];
      }
      float rel = sqrtf(num) / (sqrtf(den) + 1e-12f);
      if (rel > local.max_rel_residual) {
        /* Full ExactPath fallback */
        memcpy(y_out, yE, pack->rows * sizeof(float));
        g_st.accept_full++;
        accept = 1;
      } else {
        g_st.accept_partial++;
      }
      free(W);
    }
  } else {
    float energy = 0.f;
    if (ye_decdec_residual_gate(pack, x, k, local.max_rel_residual, &energy))
      g_st.accept_partial++;
    else {
      /* Without R pack, cannot Exact — keep partial */
      g_st.accept_partial++;
    }
  }

  free(y0);
  free(yR);
  free(yE);
  free(idx);
  return accept;
}
