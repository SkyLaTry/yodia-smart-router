#include "yodia_engine/verify.h"
#include <math.h>

static float l2_residual(const YeTensor *a, const YeTensor *b) {
  if (!a || !b || !a->data || !b->data) return 1e30f;
  if (a->rows != b->rows || a->cols != b->cols) return 1e30f;
  size_t n = a->rows * a->cols;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a->data[i] - (double)b->data[i];
    sum += d * d;
  }
  return (float)sqrt(sum);
}

int ye_verify_gate(const YeVerifyRequest *req, YeVerifyResult *out) {
  if (!req || !out) return -1;
  out->accept = 0;
  out->score = 0.f;
  out->reason = "estimate_unavailable_or_below_bound";

  if (req->kind == YE_VERIFY_TOKEN) {
    if (req->draft_token == req->exact_token) {
      out->accept = 1;
      out->score = 1.f;
      out->reason = "token_match";
    } else {
      out->reason = "token_mismatch";
    }
    return 0;
  }

  if (req->kind == YE_VERIFY_RESIDUAL) {
    if (!req->estimate || !req->estimate->ok || !req->exact_ref) {
      out->reason = "residual_missing_inputs";
      return 0;
    }
    float r = l2_residual(&req->estimate->y_hat, req->exact_ref);
    float budget = req->max_residual > 0.f ? req->max_residual : 1e-2f;
    out->score = r;
    if (r <= budget) {
      out->accept = 1;
      out->reason = "residual_within_budget";
    } else {
      out->reason = "residual_exceeds_budget";
    }
    return 0;
  }

  if (req->kind == YE_VERIFY_LOGIT) {
    out->reason = "logit_stub_reject";
    return 0;
  }

  return 0;
}
