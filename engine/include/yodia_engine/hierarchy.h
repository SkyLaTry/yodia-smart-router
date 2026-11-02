#ifndef YODIA_ENGINE_HIERARCHY_H
#define YODIA_ENGINE_HIERARCHY_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Memory hierarchy — GPU (hot) → RAM (warm) → SSD/NVMe (cold).
 * Never refuse solely because model > VRAM or > RAM.
 */

typedef enum YeTier {
  YE_TIER_GPU = 0,
  YE_TIER_RAM = 1,
  YE_TIER_DISK = 2
} YeTier;

typedef struct YeHierarchyPlan {
  size_t weight_bytes;
  size_t vram_bytes;
  size_t ram_bytes;
  size_t disk_bytes_available;
  YeTier pin_tier; /* hottest tier that holds active layers */
  size_t layers_on_gpu;
  size_t layers_on_ram;
  size_t layers_on_disk;
  int fitless; /* 1 if weight_bytes > ram_bytes */
  int ok;
  const char *refuse_reason; /* non-NULL only if ok=0 */
} YeHierarchyPlan;

typedef struct YeHierarchyInputs {
  size_t weight_bytes;
  size_t vram_bytes;
  size_t ram_bytes;
  size_t disk_bytes_available;
  size_t n_layers;
  double latency_slo_ms;
} YeHierarchyInputs;

/** Plan paging. ok=0 only if cannot stream under SLO / no disk. */
int ye_hierarchy_plan(const YeHierarchyInputs *in, YeHierarchyPlan *out);

/** Prefetch layer into tier. */
int ye_hierarchy_prefetch(void *runtime, size_t layer_id, YeTier dest);

#ifdef __cplusplus
}
#endif

#endif /* YODIA_ENGINE_HIERARCHY_H */
