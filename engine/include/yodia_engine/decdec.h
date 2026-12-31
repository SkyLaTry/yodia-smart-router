#ifndef YODIA_ENGINE_DECDEC_H
#define YODIA_ENGINE_DECDEC_H

/**
 * DecDEC-inspired Residual ExactPath (Yodia).
 *
 * Estimate:  y0 = Q_b(W) x     (cheap quantized base, GPU-resident class)
 * Gate:      CountSketch / Top-K |x| → estimate residual energy
 * Correct:   y  = y0 + R_S x_S (Exact residual columns for salient channels)
 * Fallback:  full Exact Wx when residual energy bound fails
 *
 * Quality law: verified mode audits vs Exact; accept only under residual budget.
 * Fitless: R may live in RAM/SSD; only |S|=top_k columns are fetched per step.
 *
 * Ref: Park et al., DecDEC (OSDI'25) — residual compensation for low-bit GEMV.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct YeDecdecStats {
  size_t calls;
  size_t accept_partial; /* y0 + R_S x_S accepted */
  size_t accept_full;    /* fell back to Exact Wx */
  size_t cols_fetched;   /* residual columns touched */
  size_t sketch_gates;   /* residual energy gated without full Exact */
} YeDecdecStats;

typedef struct YeDecdecConfig {
  size_t top_k;          /* residual columns to fetch (0 → auto √cols) */
  float max_rel_residual;/* ||y - Wx|| / ||Wx|| accept bound */
  int bits;              /* Q_b bits (4 or 8); default 8 */
  int verified_audit;    /* 1 = compare to Exact every call */
} YeDecdecConfig;

typedef struct YeDecdecPack {
  size_t rows;
  size_t cols;
  int bits;
  float scale;           /* shared absmax scale */
  int8_t *Wq;            /* rows*cols quantized */
  float *R;              /* rows*cols residual = W - dequant(Wq); may be NULL if disk */
  int owns_R;
} YeDecdecPack;

const YeDecdecStats *ye_decdec_stats(void);
void ye_decdec_reset_stats(void);

/** Build Q_b(W) + R from dense float W (row-major). Caller frees via ye_decdec_free. */
int ye_decdec_pack_build(const float *W, size_t rows, size_t cols, int bits,
                         YeDecdecPack *out);

void ye_decdec_pack_free(YeDecdecPack *p);

/**
 * Estimate→Correct→Verify matmul.
 * Writes y_out[rows]. Returns 1 if VerifyGate accepts (partial or full Exact),
 * 0 on hard failure.
 */
int ye_decdec_matmul(const YeDecdecPack *pack, const float *x, float *y_out,
                     const YeDecdecConfig *cfg);

/**
 * Residual energy gate only: estimate ||R_S x_S|| / ||x|| using Top-K |x|.
 * Returns 1 if energy below budget (safe to skip full Exact after partial).
 */
int ye_decdec_residual_gate(const YeDecdecPack *pack, const float *x,
                            size_t top_k, float max_rel, float *energy_out);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_DECDEC_H */
