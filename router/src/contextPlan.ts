/**
 * Yodia-aligned context planning for ExactPath loads.
 *
 * Power = largest context that keeps weights GPU-resident and leaves decode
 * scratch. Modes never shrink below the harness floor when the model supports
 * it — layer offload spills instead.
 */
import type { HardwareSnapshot } from "./loadPlanner.js";
import {
  maxContextWithRamSpill,
  MID_CTX_LADDER_TARGET,
  SOFT_CTX_POWER_CEILING,
  usableHostRamForWeights,
} from "./ramBudget.js";

/**
 * Same practical buckets as Yodia `steppedContextLoad.CONTEXT_BUCKETS`.
 * Dense rungs 32k→65k so health step-down can land near host-max (~49k).
 */
export const CONTEXT_BUCKETS = [
  4_096, 8_192, 12_288, 16_384, 24_576, 32_768, 36_864, 40_960, 45_056,
  49_152, 53_248, 57_344, 61_440, 65_536, 87_381, 109_227, 131_072, 174_763,
  218_453, 262_144, 524_288, 1_048_576,
] as const;

export {
  MID_CTX_LADDER_TARGET,
  SOFT_CTX_POWER_CEILING,
  usableHostRamForWeights,
};

/**
 * Soft power ceiling for ExactPath context growth.
 * Default {@link SOFT_CTX_POWER_CEILING} (174 763). `YSR_CTX_SOFT_TARGET=0|max|full`
 * disables the soft cap (model max / hardCap only). Numeric env = token ceiling.
 */
export function resolveSoftCtxPowerCeiling(
  modelMax: number,
  env: NodeJS.ProcessEnv = process.env,
): number {
  const cap = Math.max(1, Math.floor(modelMax));
  const raw = (env.YSR_CTX_SOFT_TARGET || "").trim().toLowerCase();
  if (raw === "0" || raw === "max" || raw === "full" || raw === "off") {
    return cap;
  }
  if (raw) {
    const n = Number(raw);
    if (Number.isFinite(n) && n > 0) return Math.min(cap, Math.floor(n));
  }
  return Math.min(cap, SOFT_CTX_POWER_CEILING);
}

/** Open ceiling when GGUF omits context_length — never invent a mid-tier like 131k. */
export const OPEN_MODEL_CTX_MAX = CONTEXT_BUCKETS[CONTEXT_BUCKETS.length - 1]!;

/**
 * Model's own max window. Known GGUF value wins; unknown stays open so VRAM
 * (not a hardcoded 131k) is the limiter.
 */
export function resolveModelMaxCtx(raw?: number | null): number {
  if (raw && Number.isFinite(raw) && raw > 0) return Math.floor(raw);
  return OPEN_MODEL_CTX_MAX;
}

/** Preferred harness / agent tool-loop floor (Yodia aims here first). */
export const HARNESS_CTX_FLOOR = 65_536;

/**
 * Absolute physical load floor for ExactPath health step-down.
 * May land here when ≥{@link HARNESS_CTX_FLOOR} never answers /health.
 * Keep in sync with Yodia `LOCAL_PHYSICAL_CTX_FLOOR`.
 */
export const PHYSICAL_CTX_FLOOR = 8_192;

/** Conservative KV growth (~96 KiB/token) when no GGUF geometry is available. */
export const FALLBACK_BYTES_PER_TOKEN = 96 * 1024;

/**
 * KV bytes per context token.
 *
 * Prefers the exact value derived from GGUF attention geometry, which for
 * hybrid SSM models counts only the full-attention layers. The flat fallback
 * overestimates those architectures by several-fold and costs GPU layers.
 */
export function resolveBytesPerToken(exact?: number | null): number {
  const env = Number(process.env.YSR_BYTES_PER_TOKEN || 0);
  if (env > 0) return env;
  if (exact && exact > 0) return exact;
  return FALLBACK_BYTES_PER_TOKEN;
}

/**
 * Driver / fragmentation pad on top of probed free VRAM.
 * Default **512 MiB** — 24 GiB cards that stably hold ~22 GiB of weights+KV+mmproj
 * should not lose another full GiB here (old 1 GiB pad crushed mid-ladder plans).
 * Override: `YSR_VRAM_HEADROOM_MIB`.
 */
export const VRAM_HEADROOM_BYTES = 512 * 1024 * 1024;

/** Resolve VRAM headroom (bytes), honoring `YSR_VRAM_HEADROOM_MIB`. */
export function resolveVramHeadroomBytes(
  env: NodeJS.ProcessEnv = process.env,
): number {
  if (Object.prototype.hasOwnProperty.call(env, "YSR_VRAM_HEADROOM_MIB")) {
    const mib = Number(env.YSR_VRAM_HEADROOM_MIB);
    if (Number.isFinite(mib) && mib >= 0) {
      return Math.floor(mib * 1024 * 1024);
    }
  }
  return VRAM_HEADROOM_BYTES;
}

/**
 * Spare of the unused window (planned − harness/job floor) after bucket snap.
 * Default **10%** of unused — matches Yodia `LOCAL_CTX_UNUSED_HEADROOM_RATIO`.
 * Absolute: `YSR_CTX_FIT_HEADROOM_TOKENS` (0 disables). Ratio:
 * `YSR_CTX_FIT_HEADROOM_RATIO`. Never drops below the harness floor.
 */
/** Default spare = 10% of (planned − floor). Absolute env override optional. */
export const DEFAULT_CTX_FIT_HEADROOM_RATIO = 0.1;

/** Absolute-token override docs; default path uses the ratio (0 = unset). */
export const DEFAULT_CTX_FIT_HEADROOM_TOKENS = 0;

export function resolveCtxFitHeadroomTokens(
  planned: number,
  floor: number,
  env: NodeJS.ProcessEnv = process.env,
): number {
  if (Object.prototype.hasOwnProperty.call(env, "YSR_CTX_FIT_HEADROOM_TOKENS")) {
    const n = Number(env.YSR_CTX_FIT_HEADROOM_TOKENS);
    if (Number.isFinite(n) && n >= 0) return Math.floor(n);
  }
  const lo = Math.max(1, Math.floor(floor));
  const top = Math.max(lo, Math.floor(planned));
  const unused = Math.max(0, top - lo);
  const ratioRaw = Number(env.YSR_CTX_FIT_HEADROOM_RATIO);
  const ratio =
    Number.isFinite(ratioRaw) && ratioRaw >= 0 && ratioRaw <= 0.5
      ? ratioRaw
      : DEFAULT_CTX_FIT_HEADROOM_RATIO;
  return Math.floor(unused * ratio);
}

/** Apply post-plan token headroom; never below `floor`. */
export function applyCtxFitHeadroom(
  planned: number,
  floor: number,
  env: NodeJS.ProcessEnv = process.env,
): number {
  const lo = Math.max(1, Math.floor(floor));
  const top = Math.max(lo, Math.floor(planned));
  const headroom = resolveCtxFitHeadroomTokens(top, lo, env);
  if (headroom <= 0) return top;
  return Math.max(lo, top - headroom);
}

/**
 * llama-server often rounds `-c` up (e.g. 232144 → 232192). Treat that as a
 * match, not a stale engine.
 */
export const CTX_LIVE_ALIGN_SLACK = 512;

/**
 * Whether a healthy resident must be torn down for a new context plan.
 *
 * - **Undersized** (`live + slack < planned`): reload — KV window too small.
 * - **Equal / slightly larger** (alignment): keep.
 * - **Oversized**: keep — free-VRAM after a resident load often plans *smaller*
 *   than the live slot; killing mid-turn caused "Harness turn stalled". Fresh
 *   loads already apply fit headroom; idle unload eventually clears old max.
 */
export function shouldReloadEngineForContext(
  liveCtx: number,
  plannedCtx: number,
  alignSlack: number = CTX_LIVE_ALIGN_SLACK,
): boolean {
  const live = Math.floor(liveCtx);
  const planned = Math.floor(plannedCtx);
  if (!Number.isFinite(live) || live <= 0) return false;
  if (!Number.isFinite(planned) || planned <= 0) return false;
  const slack = Math.max(0, Math.floor(alignSlack));
  return live + slack < planned;
}

/**
 * Decode/prefill CUDA scratch reserved before filling leftover VRAM with KV.
 * Keeps `-b/-ub` from collapsing on max-fit context. Override with
 * `YSR_SCRATCH_RESERVE_MIB` (0 disables). Default matches the smallest
 * `fitScratch` decode step (**64** ubatch ≈ 1.125 GiB) — the old 256-ubatch
 * reserve (2.25 GiB) over-reserved and forced 65k/85k full-GPU packs.
 */
import { scratchBytesFor } from "./engineLaunch.js";

const PLAN_SCRATCH_UBATCH = 64;

export function scratchReserveBytes(
  env: NodeJS.ProcessEnv = process.env,
): number {
  if (Object.prototype.hasOwnProperty.call(env, "YSR_SCRATCH_RESERVE_MIB")) {
    const mib = Number(env.YSR_SCRATCH_RESERVE_MIB);
    if (Number.isFinite(mib) && mib >= 0) {
      return Math.floor(mib * 1024 * 1024);
    }
  }
  return scratchBytesFor(PLAN_SCRATCH_UBATCH);
}

export function snapContextBucket(tokens: number, max: number): number {
  const cap = Math.max(1, Math.floor(max));
  const t = Math.min(cap, Math.max(1, Math.floor(tokens)));
  let best: number = CONTEXT_BUCKETS[0]!;
  for (const b of CONTEXT_BUCKETS) {
    if (b <= t && b <= cap) best = b;
  }
  return Math.min(cap, best);
}

/**
 * Descending context ladder from a planned size down to the physical floor.
 * Used when ExactPath listens but never answers /health (huge n_ctx hang) or
 * OOMs above a host soft-cap (e.g. model healthy only ≤~51k).
 * Default floor is {@link PHYSICAL_CTX_FLOOR} (not the 65k agent preference).
 */
export function buildContextStepDownLadder(
  planned: number,
  floor: number = PHYSICAL_CTX_FLOOR,
): number[] {
  const lo = Math.max(1, Math.floor(floor));
  const top = Math.max(lo, Math.floor(planned));
  const out: number[] = [];
  const seen = new Set<number>();
  const push = (n: number) => {
    const v = Math.min(top, Math.max(lo, Math.floor(n)));
    if (seen.has(v)) return;
    seen.add(v);
    out.push(v);
  };
  push(top);
  for (let i = CONTEXT_BUCKETS.length - 1; i >= 0; i--) {
    const b = CONTEXT_BUCKETS[i]!;
    if (b < top && b >= lo) push(b);
  }
  push(lo);
  return out;
}

export type EngineContextMode = "power" | "max" | "min";

/**
 * Power (default): grow context to the largest bucket that fits after weights
 * + headroom + scratch — full GPU residency, max window, peak decode.
 * `max` is the same fit path (alias). `min` locks the harness floor.
 */
export function resolveEngineContextMode(
  env: NodeJS.ProcessEnv = process.env,
): EngineContextMode {
  const raw = (env.YSR_ENGINE_CTX || "power").trim().toLowerCase();
  if (raw === "max" || raw === "full") return "max";
  if (raw === "min" || raw === "small" || raw === "floor") return "min";
  return "power";
}

export type BestContextPlan = {
  contextSize: number;
  modelMax: number;
  vramCap: number;
  harnessFloor: number;
  source:
    | "vram_budget"
    | "ram_budget"
    | "ram_spill_budget"
    | "model_max"
    | "env_floor"
    | "power_floor";
  bytesPerToken: number;
};

/**
 * Production context for a GGUF on this machine.
 *
 * Power/max: fill VRAM with KV up to deviceCap after weights, 1 GiB headroom,
 * and scratch reserve, then subtract `YSR_CTX_FIT_HEADROOM_TOKENS` (default
 * 30 000) so loads stay off the razor edge of model-max. Min: lock 65_536.
 * Invariant: when modelMax >= 65_536, contextSize >= 65_536.
 */
export function planBestContext(opts: {
  modelMaxCtx: number;
  weightBytes: number;
  hw: HardwareSnapshot & { vramFreeBytes?: number };
  jobFloorCtx?: number;
  ctxCap?: number;
  /** Extra VRAM reserved (mmproj, draft, ...). */
  reserveBytes?: number;
  /** llama-server parallel slots (KV multiplies). Default 1 for Engine. */
  nParallel?: number;
  /** Exact KV bytes/token from GGUF geometry, when known. */
  bytesPerToken?: number;
  /**
   * Force grow/lock. Default follows `YSR_ENGINE_CTX` (power/max grow, min
   * locks floor).
   */
  growContext?: boolean;
}): BestContextPlan {
  const modelMax = Math.max(2_048, resolveModelMaxCtx(opts.modelMaxCtx));
  // Ignore stale bench YSR_CTX_CAP below harness floor when the GGUF can do ≥65k.
  const envCapRaw = Number(process.env.YSR_CTX_CAP || 0);
  const envCap =
    Number.isFinite(envCapRaw) &&
    envCapRaw > 0 &&
    !(envCapRaw < HARNESS_CTX_FLOOR && modelMax >= HARNESS_CTX_FLOOR)
      ? envCapRaw
      : 0;
  const hardCap =
    envCap > 0
      ? Math.min(modelMax, envCap)
      : opts.ctxCap && opts.ctxCap > 0
        ? Math.min(modelMax, opts.ctxCap)
        : modelMax;

  const neverBelow = Math.min(
    hardCap,
    hardCap >= HARNESS_CTX_FLOOR ? HARNESS_CTX_FLOOR : hardCap,
  );
  const prefer = Math.min(
    hardCap,
    opts.jobFloorCtx && opts.jobFloorCtx > 0
      ? Math.max(neverBelow, opts.jobFloorCtx)
      : neverBelow,
  );
  const mode = resolveEngineContextMode();
  // Explicit growContext:false must lock (chat warm pins a floor) — do not let
  // prefer>neverBelow re-enable power grow and load 232k when Yodia asked 65k.
  const grow =
    opts.growContext === true ||
    (opts.growContext !== false &&
      (mode !== "min" || prefer > neverBelow));

  const bpt = resolveBytesPerToken(opts.bytesPerToken);
  const nParallel = Math.max(1, opts.nParallel ?? 1);
  const reserve = Math.max(0, opts.reserveBytes ?? 0);
  const scratch = grow ? scratchReserveBytes() : 0;

  if (opts.hw.cpuOnly) {
    const softCeiling = resolveSoftCtxPowerCeiling(hardCap);
    const ram = opts.hw.ramBytes;
    const weight = Math.max(0, opts.weightBytes);
    const kvBudget = Math.max(
      0,
      ram - weight - 4 * 1024 ** 3 - reserve - scratch,
    );
    const ramCap = Math.max(2_048, Math.floor(kvBudget / bpt / nParallel));
    const target = pickContextTarget({
      grow,
      neverBelow,
      prefer,
      hardCap: softCeiling,
      deviceCap: Math.min(ramCap, softCeiling),
    });
    const snapped = snapContextBucket(target, softCeiling);
    // Locked floors (chat warm) must not lose fit-headroom — that only
    // applies when power-growing toward VRAM/model max.
    let ctx = grow
      ? applyCtxFitHeadroom(snapped, neverBelow)
      : Math.max(neverBelow, snapped);
    if (grow) ctx = Math.min(softCeiling, Math.max(neverBelow, ctx));
    return {
      contextSize: ctx,
      modelMax,
      vramCap: ramCap,
      harnessFloor: neverBelow,
      source: grow ? "ram_budget" : "power_floor",
      bytesPerToken: bpt,
    };
  }

  const vramHeadroom = resolveVramHeadroomBytes();
  /* Soft ceiling only for uncapped power grow. Explicit ctxCap (health
   * step-down / ExactPath soft re-entry) already set hardCap — honor it. */
  const softCeiling =
    opts.ctxCap && opts.ctxCap > 0
      ? hardCap
      : resolveSoftCtxPowerCeiling(hardCap);
  const vramTotal = opts.hw.vramBytes;
  const vramFree =
    opts.hw.vramFreeBytes && opts.hw.vramFreeBytes > 0
      ? opts.hw.vramFreeBytes
      : Math.max(0, vramTotal - opts.weightBytes);
  const vramUsable = Math.max(
    0,
    Math.min(vramFree, vramTotal) - vramHeadroom - reserve - scratch,
  );
  const weightsFitGpu = opts.weightBytes <= vramUsable;

  /* Oversized GGUF: spill cold weights to host RAM so KV can still hit the mid
   * ladder (131k) when physics allows; neverBelow (65k) remains the floor. */
  if (grow && !weightsFitGpu) {
    const ramBudget = usableHostRamForWeights({
      ramAvailableBytes: opts.hw.ramBytes,
      ramTotalBytes: opts.hw.ramTotalBytes,
    });
    const spillCtx = maxContextWithRamSpill({
      weightBytes: opts.weightBytes,
      vramUsableBytes: vramUsable,
      ramBudgetBytes: ramBudget,
      bytesPerToken: bpt,
      nParallel,
      hardCap,
      floor: neverBelow,
      buckets: CONTEXT_BUCKETS,
    });
    const raw = spillCtx ?? neverBelow;
    const snapped = snapContextBucket(raw, hardCap);
    const preferMid = Math.min(
      softCeiling,
      Math.max(neverBelow, MID_CTX_LADDER_TARGET),
    );
    /* Prefer at least mid-ladder when spill math allows it. */
    const boosted =
      snapped < preferMid &&
      maxContextWithRamSpill({
        weightBytes: opts.weightBytes,
        vramUsableBytes: vramUsable,
        ramBudgetBytes: ramBudget,
        bytesPerToken: bpt,
        nParallel,
        hardCap: softCeiling,
        floor: preferMid,
        buckets: CONTEXT_BUCKETS,
      }) != null
        ? preferMid
        : snapped;
    /* Once mid-ladder is reachable, do not let fit-headroom drop below it. */
    const headroomFloor =
      boosted >= preferMid ? preferMid : neverBelow;
    let ctx = applyCtxFitHeadroom(
      Math.max(neverBelow, boosted),
      headroomFloor,
    );
    if (grow) ctx = Math.min(ctx, softCeiling);
    ctx = Math.max(neverBelow, ctx);
    return {
      contextSize: ctx,
      modelMax,
      vramCap: Math.max(2_048, Math.floor(vramUsable / bpt / nParallel)),
      harnessFloor: neverBelow,
      source: "ram_spill_budget",
      bytesPerToken: bpt,
    };
  }

  // LM Studio-style: even when the model fits on GPU, consider spilling some
  // weights to RAM to buy a bigger context window — but stay under softCeiling.
  const afterWeights = Math.max(
    0,
    Math.min(vramFree, vramTotal - Math.min(opts.weightBytes, vramTotal)),
  );
  const kvBudget = Math.max(
    0,
    afterWeights - vramHeadroom - reserve - scratch,
  );
  const vramCap = Math.max(2_048, Math.floor(kvBudget / bpt / nParallel));

  // Also check if spilling some weights to RAM would allow more context
  let hybridCtx = 0;
  if (grow) {
    const ramBudget = usableHostRamForWeights({
      ramAvailableBytes: opts.hw.ramBytes,
      ramTotalBytes: opts.hw.ramTotalBytes,
    });
    const spillResult = maxContextWithRamSpill({
      weightBytes: opts.weightBytes,
      vramUsableBytes: vramUsable,
      ramBudgetBytes: ramBudget,
      bytesPerToken: bpt,
      nParallel,
      hardCap: softCeiling,
      floor: neverBelow,
      buckets: CONTEXT_BUCKETS,
    });
    if (spillResult) {
      const spillSnapped = snapContextBucket(spillResult, softCeiling);
      hybridCtx = applyCtxFitHeadroom(spillSnapped, neverBelow);
      hybridCtx = Math.min(softCeiling, Math.max(neverBelow, hybridCtx));
    }
  }

  // Pick the bigger context: full-GPU vs hybrid (both soft-capped).
  const fullGpuTarget = pickContextTarget({
    grow,
    neverBelow,
    prefer,
    hardCap: softCeiling,
    deviceCap: Math.min(vramCap, softCeiling),
  });
  const fullGpuSnapped = snapContextBucket(fullGpuTarget, softCeiling);
  let fullGpuCtx = grow
    ? applyCtxFitHeadroom(fullGpuSnapped, neverBelow)
    : Math.max(neverBelow, fullGpuSnapped);
  if (grow) fullGpuCtx = Math.min(softCeiling, fullGpuCtx);

  const preferMid = Math.min(
    softCeiling,
    Math.max(neverBelow, MID_CTX_LADDER_TARGET),
  );
  /* When hybrid can reach mid-ladder but full-GPU cannot, take hybrid so we
   * do not settle on ~85k full-GPU when 131k–174k with layer spill fits. */
  let ctx: number;
  let useHybrid: boolean;
  if (hybridCtx >= preferMid && fullGpuCtx < preferMid) {
    ctx = hybridCtx;
    useHybrid = true;
  } else if (hybridCtx > fullGpuCtx) {
    ctx = hybridCtx;
    useHybrid = true;
  } else {
    ctx = fullGpuCtx;
    useHybrid = false;
  }
  if (grow) ctx = Math.min(softCeiling, Math.max(neverBelow, ctx));

  return {
    contextSize: ctx,
    modelMax,
    vramCap: useHybrid
      ? Math.max(2_048, Math.floor(vramUsable / bpt / nParallel))
      : vramCap,
    harnessFloor: neverBelow,
    source: useHybrid ? "ram_spill_budget" : grow ? "vram_budget" : "power_floor",
    bytesPerToken: bpt,
  };
}

function pickContextTarget(opts: {
  grow: boolean;
  neverBelow: number;
  prefer: number;
  hardCap: number;
  deviceCap: number;
}): number {
  if (!opts.grow) {
    // Lock to the job/harness prefer (floor), not device VRAM max.
    return Math.max(opts.neverBelow, Math.min(opts.hardCap, opts.prefer));
  }
  let target = Math.min(
    opts.hardCap,
    Math.max(opts.neverBelow, Math.min(opts.deviceCap, opts.hardCap)),
  );
  if (opts.deviceCap >= opts.prefer) {
    target = Math.max(target, Math.min(opts.prefer, opts.deviceCap));
  }
  return Math.max(opts.neverBelow, target);
}
