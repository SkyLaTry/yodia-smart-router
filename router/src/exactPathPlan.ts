/**
 * Fresh ExactPath launch plan for one GGUF on the current host.
 *
 * Every field is recomputed from GGUF geometry + live hardware — never from a
 * previous model's plan, catalog id, or a hardcoded mid-tier context.
 */
import type { HardwareSnapshot } from "./loadPlanner.js";
import { planLoad, type LoadPlanExt } from "./loadPlanner.js";
import {
  HARNESS_CTX_FLOOR,
  MID_CTX_LADDER_TARGET,
  resolveEngineContextMode,
  resolveModelMaxCtx,
  resolveSoftCtxPowerCeiling,
  resolveVramHeadroomBytes,
} from "./contextPlan.js";
import {
  kvBytesAtContext,
  kvBytesPerToken,
  modelGeometry,
  type ModelGeometry,
} from "./roofline.js";
import { buildCensus, type Census, type TensorEntry } from "./tensorCensus.js";
import {
  planPlacement,
  placementLaunchArgs,
  type Placement,
} from "./placement.js";
import { bandwidthProfile } from "./roofline.js";
import {
  moeLaunchArgs,
  planMoePlacement,
  type MoePlacement,
} from "./moePlan.js";
import {
  adaptiveDraftNMax,
  defaultEngineLaunch,
  draftFamilyCompatible,
  fitScratch,
  resolveSpeculativeMode,
  type EngineLaunchOpts,
} from "./engineLaunch.js";
import type { GgufMeta } from "./gguf.js";
import type { EngineBinaryCaps } from "./binaryCaps.js";
import { planMtpForTarget } from "./mtpDetect.js";
import { usableHostRamForWeights } from "./ramBudget.js";

export type ExactPathPlanInput = {
  meta: GgufMeta;
  weightBytes: number;
  hw: HardwareSnapshot & { vramFreeBytes?: number };
  /** Optional job floor (else harness 65k). */
  jobFloorCtx?: number;
  /**
   * When true, load at jobFloorCtx / harness floor only — do not power-grow
   * KV to VRAM max. Yodia chat warm always pins an explicit context_size.
   */
  lockContext?: boolean;
  /** Hard context cap for step-down retries after a hung health window. */
  ctxCap?: number;
  qualityMode?: "verified" | "calibrated" | "turbo_research";
  mmprojBytes?: number;
  draftPath?: string | null;
  draftBytes?: number;
  allowSpec?: boolean;
  forceSpec?: boolean;
  autoNgram?: boolean;
  binaryCaps?: EngineBinaryCaps | null;
  /** Disable tensor placement (tests / YSR_PLACEMENT=0). */
  placementEnabled?: boolean;
};

export type ExactPathPlan = {
  modelMaxCtx: number;
  contextSize: number;
  nLayers: number;
  nGpuLayers: number;
  geom: ModelGeometry;
  census: Census;
  plan: LoadPlanExt;
  placement: Placement | null;
  moe: MoePlacement | null;
  /** True when any expert tensor is off-GPU (placement or n-cpu-moe). */
  expertsSpilled: boolean;
  /** `--moe-cache` MiB when binary supports it and experts spill; else 0. */
  moeCacheMiB: number;
  autoKvQuant: string | null;
  launch: EngineLaunchOpts;
  gpuResident: boolean;
  placementArgs: string[];
  moeArgs: string[];
  moeCacheArgs: string[];
  speculative: ReturnType<typeof resolveSpeculativeMode>;
  /** Stable fingerprint for same-model reload decisions. */
  fingerprint: string;
};

/** Whether placement left any MoE expert tensors off the GPU. */
export function placementExpertsSpilled(
  census: Census,
  placement: Placement | null,
): boolean {
  if (!placement) return false;
  for (const t of census.tensors) {
    if (t.role !== "expert") continue;
    const tier = placement.assignment.get(t.name);
    if (tier && tier !== "gpu") return true;
  }
  return false;
}

/**
 * Budget leftover VRAM for hot-expert cache (llama.cpp `--moe-cache N` MiB).
 * No-op when the binary lacks the flag or experts are fully GPU-resident.
 */
export function planMoeCacheMiB(opts: {
  leftoverVramBytes: number;
  expertsSpilled: boolean;
  moeCacheAvailable: boolean;
}): number {
  if (!opts.moeCacheAvailable || !opts.expertsSpilled) return 0;
  if (process.env.YSR_MOE_CACHE === "0") return 0;
  const env = Number(process.env.YSR_MOE_CACHE_MIB || 0);
  if (env > 0) return Math.floor(env);
  const pad = 256 * 1024 * 1024;
  const mib = Math.floor(
    Math.max(0, opts.leftoverVramBytes - pad) / (1024 * 1024),
  );
  /* Tiny caches thrash; need a meaningful budget. */
  return mib >= 64 ? mib : 0;
}

export function moeCacheLaunchArgs(moeCacheMiB: number): string[] {
  if (moeCacheMiB <= 0) return [];
  return ["--moe-cache", String(moeCacheMiB)];
}

/**
 * Disable mmap when RAM-tier weights must stay resident.
 * Prism / LMS 2.28+ use `--load-mode none`; older llama-server uses `--no-mmap`.
 * Never emit a flag the binary rejects (Prism: `invalid argument: --no-mmap`).
 */
export function mmapDisableLaunchArgs(
  caps?: EngineBinaryCaps | null,
): string[] {
  if (caps?.loadMode) return ["--load-mode", "none"];
  if (caps?.legacyNoMmap !== false) return ["--no-mmap"];
  /* Probed binary supports neither — skip rather than crash the child. */
  if (caps?.probed) return [];
  return ["--no-mmap"];
}

/** Build a full ExactPath plan for this GGUF + host (pure; no process spawn). */
export function planExactPath(input: ExactPathPlanInput): ExactPathPlan {
  const geom = modelGeometry(input.meta);
  const census = buildCensus(input.meta);
  const nLayers = Math.max(1, geom.nLayers || input.meta.blockCount || 32);
  const modelMaxCtx = resolveModelMaxCtx(
    input.meta.contextLength || undefined,
  );
  // Unknown VRAM with a known GPU must not force -ngl 0 — hardware.ts
  // floors size; still ignore vramBytes<=0 only when cpuOnly is already set.
  const cpuOnly = Boolean(input.hw.cpuOnly);
  const ctxMode = resolveEngineContextMode();
  const lockContext = input.lockContext === true;
  // Chat warm passes lockContext — never power-grow past the pinned floor.
  const wantBest = !lockContext && ctxMode !== "min";
  const jobFloor =
    input.jobFloorCtx && input.jobFloorCtx > 0
      ? input.jobFloorCtx
      : HARNESS_CTX_FLOOR;

  const plannedCacheType = (process.env.YSR_CTK || "q8_0").trim();
  const exactBytesPerToken = kvBytesPerToken(geom, plannedCacheType);
  const mmprojBytes = Math.max(0, input.mmprojBytes || 0);
  const draftPath = input.draftPath || null;
  const draftBytes = Math.max(0, input.draftBytes || 0);
  const allowSpec = input.allowSpec !== false;
  const forceSpec = Boolean(input.forceSpec);
  const draftOk =
    Boolean(draftPath) &&
    (forceSpec || draftFamilyCompatible(input.meta.path, draftPath!));

  let plan = planLoad({
    weightBytes: input.weightBytes,
    modelMaxCtx,
    jobFloorCtx: jobFloor,
    nLayers,
    hw: input.hw,
    qualityMode: input.qualityMode || "verified",
    bestContext: wantBest,
    mmprojBytes,
    draftBytes: allowSpec && draftOk ? draftBytes : 0,
    bytesPerToken: exactBytesPerToken,
    ctxCap: input.ctxCap,
  });

  let autoKvQuant: string | null = null;
  if (
    plan.hybrid &&
    plan.computeMode !== "cpu" &&
    !process.env.YSR_CTK &&
    process.env.YSR_AUTO_KV_QUANT !== "0"
  ) {
    const lockedCtx = plan.contextSize;
    const kvNeeded = kvBytesAtContext(geom, lockedCtx, "q8_0");
    const vramTotal = input.hw.vramBytes;
    const vramFree =
      input.hw.vramFreeBytes && input.hw.vramFreeBytes > 0
        ? input.hw.vramFreeBytes
        : vramTotal;
    const reserve =
      mmprojBytes + (allowSpec && draftOk ? draftBytes : 0);
    const vramUsable = Math.max(
      0,
      Math.min(vramFree, vramTotal) - resolveVramHeadroomBytes() - reserve,
    );
    const weightBudget = Math.max(0, vramUsable - kvNeeded);
    const perLayer = Math.max(
      1,
      Math.ceil(input.weightBytes / Math.max(1, nLayers)),
    );
    let nglLight =
      weightBudget >= input.weightBytes
        ? nLayers
        : Math.min(nLayers, Math.floor(weightBudget / perLayer));
    nglLight = Math.max(0, Math.min(nLayers, nglLight));
    if (nglLight > plan.nGpuLayers) {
      plan = {
        ...plan,
        nGpuLayers: nglLight,
        layersRam: Math.max(0, nLayers - nglLight),
        gpuRatio: nglLight / nLayers,
        hybrid: nglLight > 0 && nglLight < nLayers,
        packSource:
          nglLight > 0 && nglLight < nLayers
            ? "vram_pack"
            : nglLight === nLayers
              ? "gpu_full"
              : "ram_budget",
      };
      /* Measured KL on RTX 3090 / Q4_K: K q8_0 0.035, K q4_0 0.081-0.245,
       * V q8_0 0.002-0.020. Never spend the quality budget on K q4_0. */
      autoKvQuant = "q8_0";
    }
  }

  let ngl = cpuOnly || plan.computeMode === "cpu" ? 0 : plan.nGpuLayers;
  ngl = Math.max(0, Math.min(nLayers, ngl));

  const effectiveCacheType = autoKvQuant || process.env.YSR_CTK || "q8_0";
  const effectiveBytesPerToken = kvBytesPerToken(geom, effectiveCacheType);
  const kvBytes = kvBytesAtContext(geom, plan.contextSize, effectiveCacheType);
  const vramReserve = mmprojBytes + (allowSpec && draftOk ? draftBytes : 0);
  const weightBudget = Math.max(
    0,
    Math.min(input.hw.vramFreeBytes || input.hw.vramBytes, input.hw.vramBytes) -
      resolveVramHeadroomBytes() -
      vramReserve -
      kvBytes,
  );

  /*
   * Soft power window (not floor-or-bust, not model-max):
   *   - Prefer mid ladder (131k) … soft ceiling (174k by default).
   *   - Keep ≥ YSR_PREFER_GPU_WEIGHT_RATIO (default 0.6) of weights on GPU;
   *     spill the rest to RAM under that locked soft ctx.
   *   - Never re-enter with lockContext:true — that collapsed hybrid ~242k
   *     plans down to the 65k harness floor (gpu_full 65k/85k).
   * Disable with YSR_PREFER_GPU_RESIDENCY=0 (keep planBestContext as-is).
   */
  if (
    !cpuOnly &&
    plan.computeMode !== "cpu" &&
    !lockContext &&
    process.env.YSR_PREFER_GPU_RESIDENCY !== "0"
  ) {
    const ratioRaw = Number(process.env.YSR_PREFER_GPU_WEIGHT_RATIO || 0.6);
    const minGpuRatio = Math.min(
      1,
      Math.max(0.4, Number.isFinite(ratioRaw) ? ratioRaw : 0.6),
    );
    const minGpuBytes = input.weightBytes * minGpuRatio;
    const softCeiling = resolveSoftCtxPowerCeiling(modelMaxCtx);
    // Soft window never exceeds softCeiling. A model-max jobFloor (e.g. 262k)
    // must not lift nextCap above the ceiling — that made alreadySoft false
    // forever and recurse until stack overflow on engine load.
    const softJobFloor = Math.min(jobFloor, softCeiling);
    const softFloor = Math.min(
      softCeiling,
      Math.max(softJobFloor, MID_CTX_LADDER_TARGET),
    );
    const vramTotal = input.hw.vramBytes;
    const vramFree =
      input.hw.vramFreeBytes && input.hw.vramFreeBytes > 0
        ? input.hw.vramFreeBytes
        : vramTotal;
    const vramUsable = Math.max(
      0,
      Math.min(vramFree, vramTotal) -
        resolveVramHeadroomBytes() -
        vramReserve,
    );
    const ctxForGpuBytes = (gpuBytes: number): number => {
      const kvRoom = vramUsable - gpuBytes;
      if (kvRoom <= 0) return softJobFloor;
      return Math.max(
        softJobFloor,
        Math.min(
          softCeiling,
          Math.floor(kvRoom / effectiveBytesPerToken),
        ),
      );
    };
    const fullGpuMaxCtx = ctxForGpuBytes(input.weightBytes);
    const balancedMaxCtx = ctxForGpuBytes(minGpuBytes);
    let nextCap = Math.min(
      softCeiling,
      Math.max(fullGpuMaxCtx, balancedMaxCtx),
    );
    if (nextCap < softFloor && balancedMaxCtx >= softFloor) {
      nextCap = softFloor;
    } else if (nextCap < softFloor && fullGpuMaxCtx >= softFloor) {
      nextCap = softFloor;
    }
    nextCap = Math.max(softJobFloor, Math.min(softCeiling, nextCap));
    const alreadySoft =
      Boolean(input.ctxCap && input.ctxCap > 0) &&
      (input.ctxCap! <= softCeiling + 1 || input.ctxCap === nextCap);
    const needsSoftCap = plan.contextSize > softCeiling + 512;
    const needsLift =
      plan.contextSize + 512 < softFloor && nextCap >= softFloor;
    if (
      !alreadySoft &&
      (needsSoftCap || needsLift) &&
      nextCap !== plan.contextSize &&
      nextCap !== input.ctxCap
    ) {
      return planExactPath({
        ...input,
        ctxCap: nextCap,
        // Keep power-grow under ctxCap — do not lock to harness floor.
        lockContext: false,
        jobFloorCtx: jobFloor,
      });
    }
  }

  const placementEnabled =
    input.placementEnabled !== false && process.env.YSR_PLACEMENT !== "0";
  let placement: Placement | null = null;
  const placementArgs: string[] = [];
  if (placementEnabled && !cpuOnly) {
    placement = planPlacement({
      census,
      capacity: {
        gpuBytes: weightBudget,
        ramBytes: usableHostRamForWeights({
          ramAvailableBytes: input.hw.ramBytes,
          ramTotalBytes: input.hw.ramTotalBytes,
        }),
      },
      bw: bandwidthProfile(),
      cpuOnly: plan.computeMode === "cpu",
    });
    const emitted = placementLaunchArgs(placement);
    if (emitted.length) {
      placementArgs.push(...emitted);
      if (
        process.env.YSR_NO_MMAP !== "0" &&
        placement.bytesByTier.ram > 0 &&
        !placement.fitless
      ) {
        placementArgs.push(...mmapDisableLaunchArgs(input.binaryCaps));
      }
    }
    // -ot pins evicted tensors; -ngl must stay at nLayers only while *some*
    // weight remains on GPU. All-RAM placement + -ngl N is a CUDA timeout trap.
    if (plan.computeMode !== "cpu") {
      ngl = placement.bytesByTier.gpu > 0 ? nLayers : 0;
    }
  }

  /*
   * Always plan MoE for MoE GGUFs (metrics + native --n-cpu-moe when placement
   * is off). Placement supersedes --n-cpu-moe when a census is available.
   */
  let moe: MoePlacement | null = null;
  const moeArgs: string[] = [];
  if (geom.moe && !cpuOnly && plan.computeMode !== "cpu") {
    moe = planMoePlacement({ geom, weightBudgetBytes: weightBudget });
    if (!placement) {
      moeArgs.push(...moeLaunchArgs(moe));
      if (!moe.denseOverflow) ngl = nLayers;
    }
  }

  const expertsSpilled =
    (moe != null && moe.nCpuMoe > 0) ||
    placementExpertsSpilled(census, placement);

  const gpuWeightBytes = placement
    ? placement.bytesByTier.gpu
    : ngl > 0 && nLayers > 0
      ? Math.round((ngl / nLayers) * input.weightBytes)
      : 0;
  const scratchLeftover = Math.max(0, weightBudget - gpuWeightBytes);
  const launch = defaultEngineLaunch(input.hw.vramBytes, {
    computeMode: plan.computeMode,
  });
  if (!cpuOnly && plan.computeMode !== "cpu") {
    const scratch = fitScratch(scratchLeftover, launch);
    launch.batchSize = scratch.batchSize;
    launch.ubatchSize = scratch.ubatchSize;
  }
  if (autoKvQuant) {
    launch.cacheTypeK = autoKvQuant;
    launch.cacheTypeV = autoKvQuant;
  } else if (
    (plan.computeMode === "cpu" || cpuOnly) &&
    !process.env.YSR_CTK &&
    process.env.YSR_AUTO_KV_QUANT !== "0"
  ) {
    launch.cacheTypeK = "q4_0";
    launch.cacheTypeV = "q4_0";
  }

  const moeCacheMiB = planMoeCacheMiB({
    leftoverVramBytes: Math.max(0, scratchLeftover - scratchBytesSafe(launch)),
    expertsSpilled,
    moeCacheAvailable: Boolean(input.binaryCaps?.moeCache),
  });
  const moeCacheArgs = moeCacheLaunchArgs(moeCacheMiB);

  const mtpPlan = planMtpForTarget(input.meta.path);
  const speculative = resolveSpeculativeMode({
    targetPath: input.meta.path,
    draftPath,
    allowSpec:
      allowSpec &&
      (forceSpec ||
        plan.speculative ||
        mtpPlan.enable ||
        (Boolean(draftPath) && input.weightBytes > 1.5 * 1024 ** 3) ||
        Boolean(input.autoNgram)),
    forceSpec,
    launch,
    autoNgram: Boolean(input.autoNgram),
    vramBytes: input.hw.vramBytes,
    draftBytes,
    moeCpuLayers: moe?.nCpuMoe ?? 0,
    nLayers,
  });
  speculative.draftNMax = adaptiveDraftNMax(speculative.draftNMax, {
    moeCpuLayers: moe?.nCpuMoe ?? 0,
    nLayers,
    specType: speculative.specType,
  });

  const gpuResident =
    !cpuOnly &&
    plan.computeMode !== "cpu" &&
    (placement
      ? placement.bytesByTier.ram === 0 && !placement.fitless
      : ngl >= nLayers);

  const fingerprint = [
    `c${plan.contextSize}`,
    `ngl${ngl}`,
    `ctk${launch.cacheTypeK}`,
    `moe${moe?.nCpuMoe ?? 0}`,
    `mc${moeCacheMiB}`,
    `ot${placementArgs.length}`,
    `sp${speculative.specType || "none"}`,
  ].join("|");

  return {
    modelMaxCtx,
    contextSize: plan.contextSize,
    nLayers,
    nGpuLayers: ngl,
    geom,
    census,
    plan,
    placement,
    moe,
    expertsSpilled,
    moeCacheMiB,
    autoKvQuant,
    launch,
    gpuResident,
    placementArgs,
    moeArgs,
    moeCacheArgs,
    speculative,
    fingerprint,
  };
}

function scratchBytesSafe(launch: EngineLaunchOpts): number {
  return (
    768 * 1024 * 1024 + 6 * 1024 * 1024 * Math.max(1, launch.ubatchSize)
  );
}

/** Evicted expert tensor names (debug / tests). */
export function listSpilledExperts(
  census: Census,
  placement: Placement,
): TensorEntry[] {
  return census.tensors.filter(
    (t) =>
      t.role === "expert" && placement.assignment.get(t.name) !== "gpu",
  );
}