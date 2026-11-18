/**
 * Compute offload under a locked Yodia production context.
 *
 * Invariant: contextSize comes only from `planBestContext` (power/max = VRAM-fit ≥65k,
 * min locks the floor). Modes never shrink context to fit layers —
 * spill layers to RAM instead.
 *
 * YSR_COMPUTE_MODE:
 *   auto|gpu — maximize -ngl under fixed KV+weights budget
 *   cpu      — -ngl 0; same Yodia context
 *   hybrid   — alias of auto (layer spill only; ctx unchanged)
 */
import {
  planBestContext,
  CONTEXT_BUCKETS,
  resolveBytesPerToken,
  VRAM_HEADROOM_BYTES,
} from "./contextPlan.js";
import type { HardwareSnapshot } from "./loadPlanner.js";
import { usableHostRamForWeights } from "./ramBudget.js";

export type ComputeMode = "auto" | "gpu" | "hybrid" | "cpu";

export type OffloadPack = {
  mode: ComputeMode;
  contextSize: number;
  nGpuLayers: number;
  nLayers: number;
  layersRam: number;
  gpuRatio: number;
  /** True when some layers stay on CPU/RAM under a fixed full context. */
  hybrid: boolean;
  fitless: boolean;
  flashAttn: boolean;
  source: "vram_pack" | "ram_budget" | "cpu_forced" | "gpu_full";
  gpuWeightBytes: number;
  kvBudgetBytes: number;
  bytesPerToken: number;
  /** Locked Yodia context — never reduced by layer packing. */
  contextLocked: true;
};

export function resolveComputeMode(env = process.env): ComputeMode {
  if (env.YSR_YE_CPU_ONLY === "1" && !(env.YSR_COMPUTE_MODE || "").trim()) {
    return "cpu";
  }
  const raw = (env.YSR_COMPUTE_MODE || "auto").trim().toLowerCase();
  if (raw === "gpu" || raw === "hybrid" || raw === "cpu" || raw === "auto") {
    return raw;
  }
  return "auto";
}

function bytesPerToken(exact?: number): number {
  return resolveBytesPerToken(exact);
}

function layerWeightBytes(weightBytes: number, nLayers: number): number {
  return Math.max(1, Math.ceil(weightBytes / Math.max(1, nLayers)));
}

/**
 * Yodia ctx first (immutable), then max GPU layers that still leave room for
 * that KV. Never reduce contextSize.
 */
export function planOffloadPack(opts: {
  weightBytes: number;
  modelMaxCtx: number;
  nLayers: number;
  hw: HardwareSnapshot & { vramFreeBytes?: number };
  jobFloorCtx?: number;
  reserveBytes?: number;
  nParallel?: number;
  mode?: ComputeMode;
  bestContext?: boolean;
  /** Exact KV bytes/token from GGUF geometry, when known. */
  bytesPerToken?: number;
  /** Hard cap on planned context (step-down retries). */
  ctxCap?: number;
}): OffloadPack {
  const mode = opts.mode ?? resolveComputeMode();
  const nLayers = Math.max(1, opts.nLayers);
  const reserve = Math.max(0, opts.reserveBytes ?? 0);
  const nParallel = Math.max(1, opts.nParallel ?? 1);
  const bpt = bytesPerToken(opts.bytesPerToken);

  /* Always Yodia production context — modes do not override.
   * bestContext:false (chat floor pin) must reach planBestContext — previously
   * this flag was accepted then ignored, so every load power-grew to ~232k. */
  const best = planBestContext({
    modelMaxCtx: opts.modelMaxCtx,
    weightBytes: opts.weightBytes,
    hw: opts.hw,
    jobFloorCtx: opts.jobFloorCtx,
    ctxCap: opts.ctxCap,
    reserveBytes: reserve,
    nParallel,
    bytesPerToken: bpt,
    ...(opts.bestContext === false
      ? { growContext: false as const }
      : opts.bestContext === true
        ? { growContext: true as const }
        : {}),
  });
  const contextSize = best.contextSize;
  const kvNeeded = Math.ceil(contextSize * bpt * nParallel);
  const ramBudget = usableHostRamForWeights({
    ramAvailableBytes: opts.hw.ramBytes,
    ramTotalBytes: opts.hw.ramTotalBytes,
  });
  const fitless = opts.weightBytes > ramBudget + Math.max(0, opts.hw.vramBytes);

  if (mode === "cpu" || opts.hw.cpuOnly || opts.hw.vramBytes <= 0) {
    return {
      mode: mode === "cpu" ? "cpu" : "auto",
      contextSize,
      nGpuLayers: 0,
      nLayers,
      layersRam: nLayers,
      gpuRatio: 0,
      hybrid: false,
      fitless,
      flashAttn: false,
      source: mode === "cpu" ? "cpu_forced" : "ram_budget",
      gpuWeightBytes: 0,
      kvBudgetBytes: kvNeeded,
      bytesPerToken: bpt,
      contextLocked: true,
    };
  }

  const vramTotal = opts.hw.vramBytes;
  const vramFree =
    opts.hw.vramFreeBytes && opts.hw.vramFreeBytes > 0
      ? opts.hw.vramFreeBytes
      : vramTotal;
  const vramUsable = Math.max(
    0,
    Math.min(vramFree, vramTotal) - VRAM_HEADROOM_BYTES - reserve,
  );
  const weightBudget = Math.max(0, vramUsable - kvNeeded);
  const perLayer = layerWeightBytes(opts.weightBytes, nLayers);

  let ngl = 0;
  if (weightBudget >= opts.weightBytes) {
    ngl = nLayers;
  } else if (perLayer > 0) {
    ngl = Math.min(nLayers, Math.floor(weightBudget / perLayer));
  }
  ngl = Math.max(0, Math.min(nLayers, ngl));

  const hybrid = ngl > 0 && ngl < nLayers;
  const gpuW = ngl * perLayer;

  return {
    mode,
    contextSize,
    nGpuLayers: ngl,
    nLayers,
    layersRam: Math.max(0, nLayers - ngl),
    gpuRatio: ngl / nLayers,
    hybrid,
    fitless,
    flashAttn: vramTotal > 8 * 1024 ** 3,
    source: hybrid ? "vram_pack" : ngl === nLayers ? "gpu_full" : "ram_budget",
    gpuWeightBytes: gpuW,
    kvBudgetBytes: kvNeeded,
    bytesPerToken: bpt,
    contextLocked: true,
  };
}

export function offloadContextBuckets(): readonly number[] {
  return CONTEXT_BUCKETS;
}
