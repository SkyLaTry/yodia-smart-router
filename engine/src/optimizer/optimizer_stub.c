#include "yodia_engine/hierarchy.h"
#include <stddef.h>

typedef struct YeLoadPlan {
  size_t context_size;
  int n_gpu_layers;
  float gpu_ratio;
  int threads;
  int batch;
  int ubatch;
  int flash_attn;
  int speculative;
  int fitless;
} YeLoadPlan;

typedef struct YeLoadInputs {
  size_t weight_bytes;
  size_t vram_bytes;
  size_t ram_bytes;
  size_t disk_bytes;
  size_t job_floor_ctx;
  size_t model_max_ctx;
  size_t n_layers;
  int cpu_only;
} YeLoadInputs;

int ye_optimizer_plan(const YeLoadInputs *in, YeLoadPlan *out) {
  if (!in || !out) return -1;
  YeHierarchyInputs hin = {
      .weight_bytes = in->weight_bytes,
      .vram_bytes = in->cpu_only ? 0 : in->vram_bytes,
      .ram_bytes = in->ram_bytes,
      .disk_bytes_available = in->disk_bytes,
      .n_layers = in->n_layers ? in->n_layers : 32,
      .latency_slo_ms = 5000.0,
  };
  YeHierarchyPlan hp;
  if (ye_hierarchy_plan(&hin, &hp) != 0 || !hp.ok) return -2;

  out->fitless = hp.fitless;
  out->flash_attn = !in->cpu_only && in->vram_bytes > (8ull << 30);
  /* Speculative helps when target is slow (CPU or huge weights). */
  out->speculative =
      in->cpu_only || in->weight_bytes > (20ull << 30) ? 1 : 0;
  out->threads = 0;
  out->batch = 512;
  out->ubatch = 128;

  size_t floor = in->job_floor_ctx ? in->job_floor_ctx : 65536;
  size_t cap = in->model_max_ctx ? in->model_max_ctx : floor;
  out->context_size = floor < cap ? floor : cap;

  if (in->cpu_only || in->vram_bytes == 0) {
    out->n_gpu_layers = 0;
    out->gpu_ratio = 0.f;
  } else {
    double ratio = (double)in->vram_bytes / (double)(in->weight_bytes + 1);
    if (ratio > 0.85) ratio = 0.85;
    if (ratio < 0.15) ratio = 0.15;
    out->gpu_ratio = (float)ratio;
    out->n_gpu_layers = (int)(hin.n_layers * ratio);
  }
  return 0;
}
