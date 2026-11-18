import type { LoadPlan, QualityMode } from "./types.js";
import {
  planOffloadPack,
  resolveComputeMode,
  type ComputeMode,
  type OffloadPack,
} from "./offloadPlan.js";

export type HardwareSnapshot = {
  /** MemAvailable (or free estimate) — live headroom. */
  ramBytes: number;
  /** MemTotal when known — used for 50%/33% spill policy. */
  ramTotalBytes?: number;
  vramBytes: number;
  diskBytes: number;
  cpuOnly: boolean;
  vramFreeBytes?: number;
};

export type PlannerInput = {
  weightBytes: number;
  modelMaxCtx: number;
  jobFloorCtx: number;
  nLayers: number;
  hw: HardwareSnapshot;
  qualityMode: QualityMode;
  bestContext?: boolean;
  /** mmproj / vision projector bytes to reserve from VRAM. */
  mmprojBytes?: number;
  /** Speculative draft weight bytes to reserve (if draft will load). */
  draftBytes?: number;
  /** Override YSR_COMPUTE_MODE for this plan. */
  computeMode?: ComputeMode;
  /** Exact KV bytes/token from GGUF geometry, when known. */
  bytesPerToken?: number;
  /** Hard cap on planned context (health step-down). */
  ctxCap?: number;
};

export type LoadPlanExt = LoadPlan & {
  hybrid: boolean;
  layersRam: number;
  packSource: OffloadPack["source"];
  computeMode: ComputeMode;
  /** KV bytes/token actually used for the VRAM budget. */
  bytesPerToken: number;
};

/** Portable load planner (CPU / GPU / hybrid). LMS-style joint VRAM pack. */
export function planLoad(input: PlannerInput): LoadPlanExt {
  const { hw, jobFloorCtx, modelMaxCtx, weightBytes, nLayers, qualityMode } =
    input;
  const useBest = input.bestContext !== false;
  const mode = input.computeMode ?? resolveComputeMode();

  const pack = planOffloadPack({
    weightBytes,
    modelMaxCtx,
    nLayers,
    hw,
    jobFloorCtx:
      jobFloorCtx > 0
        ? jobFloorCtx
        : Number(process.env.YSR_JOB_FLOOR_CTX || 0) || undefined,
    reserveBytes: (input.mmprojBytes || 0) + (input.draftBytes || 0),
    nParallel: 1,
    mode,
    bestContext: useBest,
    bytesPerToken: input.bytesPerToken,
    ctxCap: input.ctxCap,
  });

  let speculative = hw.cpuOnly || weightBytes > 20 * 1024 ** 3;
  if (!hw.cpuOnly && hw.vramBytes > 0) {
    const vramGiB = hw.vramBytes / 1024 ** 3;
    /* Large targets benefit from ngram/draft; tiny models skip spec overhead. */
    speculative =
      weightBytes > 1.5 * 1024 ** 3 ||
      speculative ||
      (vramGiB >= 8 && weightBytes > 800 * 1024 ** 2);
    /* ≤8 GiB: still allow ngram but do not reserve draft VRAM in the pack. */
    if (vramGiB < 8 && weightBytes < 6 * 1024 ** 3) {
      speculative = weightBytes > 2 * 1024 ** 3;
    }
  }

  return {
    contextSize: pack.contextSize,
    nGpuLayers: pack.nGpuLayers,
    gpuRatio: pack.gpuRatio,
    flashAttn: pack.flashAttn,
    speculative,
    fitless: pack.fitless,
    qualityMode,
    hybrid: pack.hybrid,
    layersRam: pack.layersRam,
    packSource: pack.source,
    computeMode: pack.mode,
    bytesPerToken: pack.bytesPerToken,
  };
}

export function defaultHardware(): HardwareSnapshot {
  const ramBytes =
    typeof process !== "undefined" && process.memoryUsage
      ? Math.max(8 * 1024 ** 3, (process.memoryUsage().rss || 0) * 8)
      : 16 * 1024 ** 3;
  return {
    ramBytes,
    vramBytes: 0,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: true,
  };
}

export { resolveComputeMode, planOffloadPack };
export type { ComputeMode, OffloadPack };
