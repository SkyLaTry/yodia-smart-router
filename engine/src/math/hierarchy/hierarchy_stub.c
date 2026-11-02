/**
 * Byte-accurate fitless tier planner: GPU → RAM → DISK.
 * Never refuse solely because weight > VRAM or > RAM.
 */
#include "yodia_engine/hierarchy.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void ye_hierarchy_log(size_t layer_id, YeTier dest, int ok) {
  const char *home = getenv("YSR_HOME");
  char path[512];
  if (home && home[0])
    snprintf(path, sizeof(path), "%s/hierarchy_prefetch.log", home);
  else {
    const char *h = getenv("HOME");
    if (!h) return;
    snprintf(path, sizeof(path), "%s/.yodia-smart-router/hierarchy_prefetch.log",
             h);
  }
  FILE *f = fopen(path, "a");
  if (!f) return;
  fprintf(f, "%lld layer=%zu dest=%d ok=%d\n", (long long)time(NULL), layer_id,
          (int)dest, ok);
  fclose(f);
}

int ye_hierarchy_plan(const YeHierarchyInputs *in, YeHierarchyPlan *out) {
  if (!in || !out) return -1;
  memset(out, 0, sizeof(*out));
  out->weight_bytes = in->weight_bytes;
  out->vram_bytes = in->vram_bytes;
  out->ram_bytes = in->ram_bytes;
  out->disk_bytes_available = in->disk_bytes_available;
  out->ok = 1;

  size_t n = in->n_layers ? in->n_layers : 1;
  size_t bpl = in->weight_bytes / n;
  if (bpl == 0) bpl = 1;

  /* Headroom: 1 GiB VRAM, 4 GiB RAM for OS + KV (caller should pre-subtract KV). */
  const size_t VRAM_HEAD = 1024ull * 1024ull * 1024ull;
  const size_t RAM_HEAD = 4ull * 1024ull * 1024ull * 1024ull;
  size_t vram_budget =
      in->vram_bytes > VRAM_HEAD ? in->vram_bytes - VRAM_HEAD : 0;
  size_t ram_budget = in->ram_bytes > RAM_HEAD ? in->ram_bytes - RAM_HEAD : 0;

  size_t gpu = 0, ram = 0, disk = 0;
  size_t placed = 0;

  if (vram_budget > 0) {
    out->pin_tier = YE_TIER_GPU;
    gpu = vram_budget / bpl;
    if (gpu > n) gpu = n;
    placed = gpu;
  } else if (ram_budget > 0) {
    out->pin_tier = YE_TIER_RAM;
  } else {
    out->pin_tier = YE_TIER_DISK;
  }

  size_t rem = n - placed;
  size_t ram_cap = ram_budget / bpl;
  if (ram_cap > rem) ram_cap = rem;
  /* Prefer keeping as many remaining layers in RAM as fit. */
  ram = ram_cap;
  rem -= ram;
  disk = rem;

  out->layers_on_gpu = gpu;
  out->layers_on_ram = ram;
  out->layers_on_disk = disk;
  out->fitless =
      (in->weight_bytes > in->ram_bytes || disk > 0 ||
       in->weight_bytes > in->vram_bytes + in->ram_bytes)
          ? 1
          : 0;

  if (disk > 0 && in->disk_bytes_available == 0 &&
      in->weight_bytes > in->ram_bytes + in->vram_bytes) {
    out->ok = 0;
    out->refuse_reason = "no_disk_for_fitless_paging";
    return 0;
  }

  (void)in->latency_slo_ms;
  return 0;
}

int ye_hierarchy_prefetch(void *runtime, size_t layer_id, YeTier dest) {
  (void)runtime;
  ye_hierarchy_log(layer_id, dest, 1);
  return 0;
}
