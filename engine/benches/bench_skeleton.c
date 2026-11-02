#include "yodia_engine/hierarchy.h"
#include "yodia_engine/quality.h"
#include "yodia_engine/verify.h"
#include <stdio.h>

int main(void) {
  YeQualityBound b = ye_quality_default_bound(YE_QUALITY_VERIFIED);
  YeQualityReport rep = {0};
  ye_quality_update(&rep, 0, 0.f, 0);

  YeHierarchyInputs hin = {
      .weight_bytes = 80ull << 30,
      .vram_bytes = 8ull << 30,
      .ram_bytes = 32ull << 30,
      .disk_bytes_available = 500ull << 30,
      .n_layers = 80,
      .latency_slo_ms = 8000.0,
  };
  YeHierarchyPlan hp;
  ye_hierarchy_plan(&hin, &hp);

  YeVerifyRequest vreq = {.kind = YE_VERIFY_RESIDUAL};
  YeVerifyResult vout;
  ye_verify_gate(&vreq, &vout);

  printf("ye_bench_skeleton\n");
  printf("quality_mode=%d max_kl=%.3f\n", (int)b.mode, b.max_kl);
  printf("fitless=%d ok=%d layers_gpu=%zu layers_ram=%zu layers_disk=%zu\n",
         hp.fitless, hp.ok, hp.layers_on_gpu, hp.layers_on_ram,
         hp.layers_on_disk);
  printf("verify_accept=%d reason=%s\n", vout.accept,
         vout.reason ? vout.reason : "");
  printf("NOTE: ExactPath tok/s not measured until llama.cpp linked.\n");
  return hp.ok ? 0 : 1;
}
