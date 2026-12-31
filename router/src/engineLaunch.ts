/**
 * ExactPath launch knobs aligned with Yodia `llama_launch` / llamaSwapExport.
 * Goal: maximize decode tok/s on GPU without sacrificing the planned context.
 */
import os from "node:os";
import path from "node:path";
import fs from "node:fs";
import type { LlamaAccel } from "./paths.js";
import { isManagedEngineBinary } from "./paths.js";
import { draftCompatible } from "./modelArch.js";
import { detectQuantTier } from "./quantRecommend.js";
import { isDsparkDraft } from "./draft.js";
import { readPrefillBoostActive } from "./engineSlots.js";
import { pathLooksMtp, planMtpForTarget } from "./mtpDetect.js";
import { readSpecFeedback, writeSpecFeedback } from "./specFeedback.js";

export { draftCompatible as draftFamilyCompatible };

/**
 * Ultra-low-bit decode is compute-bound (Q1_0 ~37% of peak BW on 3090).
 * Auto ngram with near-zero accept only adds verify cost — measured
 * Bonsai Q1_0: 82.9 → 73.7 tok/s with draft_n_accepted=0. Force with
 * YSR_NGRAM=1 when a workload is known to accept.
 */
export function autoNgramHelps(targetPath: string): boolean {
  if (process.env.YSR_NGRAM === "1") return true;
  const tier = detectQuantTier(targetPath);
  if (tier === "Q1_0") return false;
  const base = path.basename(targetPath);
  if (/IQ1[_-]?|Q2_0|TQ1|TQ2/i.test(base)) return false;
  return true;
}

/** Host VRAM tier for adaptive launch knobs. */
export type HardwareTier = "cpu" | "low" | "mid" | "high";

export function hardwareTier(
  vramBytes: number,
  cpuOnly?: boolean,
): HardwareTier {
  if (cpuOnly) return "cpu";
  const gib = vramBytes / 1024 ** 3;
  if (gib < 10) return "low";
  if (gib < 20) return "mid";
  return "high";
}

export type EngineLaunchOpts = {
  batchSize: number;
  ubatchSize: number;
  cacheReuse: number;
  contBatching: boolean;
  /** KV cache dtype (q8_0 frees VRAM + often faster decode at large ctx). */
  cacheTypeK: string;
  cacheTypeV: string;
  /** Speculative draft tokens to propose per step. */
  draftNMax: number;
  /** Prefer ngram when draft family mismatches target. */
  specType: string;
  threads: number;
  threadsBatch: number;
};

/** High-VRAM / CPU-optimized ExactPath launch knobs. */
export function defaultEngineLaunch(
  vramBytes: number,
  opts?: { computeMode?: "auto" | "gpu" | "hybrid" | "cpu" },
): EngineLaunchOpts {
  const mode = opts?.computeMode || "auto";
  const cpuMode = mode === "cpu";
  const gib = vramBytes / 1024 ** 3;
  let batchSize = 512;
  let ubatchSize = 128;
  if (cpuMode) {
    /* Large batches help CPU prefill; decode still single-token. */
    batchSize = 2048;
    ubatchSize = 512;
  } else if (gib >= 20) {
    batchSize = 2048;
    ubatchSize = 512;
  } else if (gib >= 12) {
    batchSize = 1024;
    ubatchSize = 256;
  } else if (gib >= 6) {
    batchSize = 512;
    ubatchSize = 128;
  }

  const envB = Number(process.env.YSR_BATCH || 0);
  const envUb = Number(process.env.YSR_UBATCH || 0);
  if (envB > 0) batchSize = envB;
  if (envUb > 0) ubatchSize = Math.min(envUb, batchSize);

  // Post-Breeze VRAM: Yodia writes ~/.yodia-smart-router/prefill_boost.json.
  // Raise ubatch floor so tool dumps / long pages prefill faster on next load.
  if (readPrefillBoostActive() && ubatchSize < 1024 && !cpuMode) {
    ubatchSize = 1024;
    if (batchSize < ubatchSize) batchSize = ubatchSize;
  }

  const cpus = os.cpus()?.length || 8;
  /*
   * CPU mode: pin all logical cores.
   * GPU mode: omit -t/-tb (threads=0) so llama.cpp keeps its default (-1).
   * Pinning CPU threads on a GPU-resident decode was measured to add
   * overhead at large context without helping tok/s — model-agnostic.
   */
  const threads = Number(
    process.env.YSR_THREADS || (cpuMode ? Math.max(1, cpus) : 0),
  );
  const threadsBatch = Number(
    process.env.YSR_THREADS_BATCH ||
      (cpuMode ? Math.max(1, cpus) : threads),
  );

  const ctk = (process.env.YSR_CTK || "q8_0").trim();
  const ctv = (process.env.YSR_CTV || "q8_0").trim();

  const tier = hardwareTier(vramBytes, cpuMode);
  const draftNMax = Number(
    process.env.YSR_DRAFT_N_MAX ||
      (tier === "cpu" ? 8 : tier === "low" ? 8 : tier === "mid" ? 12 : 16),
  );

  return {
    batchSize,
    ubatchSize: Math.min(ubatchSize, batchSize),
    cacheReuse: Number(process.env.YSR_CACHE_REUSE || 256),
    contBatching: process.env.YSR_CONT_BATCHING !== "0",
    cacheTypeK: ctk,
    cacheTypeV: ctv,
    draftNMax,
    specType: (process.env.YSR_SPEC_TYPE || "").trim(),
    threads,
    threadsBatch,
  };
}

/**
 * Shrink speculative draft width when MoE experts spill to host RAM — VRAM
 * and PCIe budget are better spent on expert paging than a fat draft tree.
 */
export function adaptiveDraftNMax(
  base: number,
  opts?: { moeCpuLayers?: number; nLayers?: number; specType?: string | null },
): number {
  const env = Number(process.env.YSR_DRAFT_N_MAX || 0);
  if (env > 0) return env;
  let n = base;
  const nLayers = Math.max(1, opts?.nLayers || 1);
  const moeCpu = Math.max(0, opts?.moeCpuLayers || 0);
  if (moeCpu > 0 && moeCpu >= nLayers / 2) {
    n = Math.max(4, n - 4);
  }
  if (opts?.specType && /ngram/i.test(opts.specType)) {
    n = Math.min(n, moeCpu > 0 ? 6 : 8);
  }
  return Math.max(1, n);
}

/**
 * Scratch steps, largest first. llama.cpp sizes the CUDA compute buffer from
 * `-ub`, so a 2048/512 default on a 24 GiB card can spend more VRAM on unused
 * prefill workspace than on the KV cache. Quality is identical at every step;
 * only prefill throughput changes.
 */
export const SCRATCH_STEPS = [
  { batchSize: 2048, ubatchSize: 512 },
  { batchSize: 1024, ubatchSize: 256 },
  { batchSize: 512, ubatchSize: 128 },
  { batchSize: 256, ubatchSize: 64 },
] as const;

/**
 * Conservative CUDA workspace model. The 768 MiB floor covers context + graph
 * capture; 6 MiB per ubatch token is an upper bound measured on 27B hybrids
 * (real compute buffers were 2-4 MiB/token). Overestimating keeps us from
 * OOM; underestimating would evict weights.
 */
export const CUDA_FIXED_BYTES = 768 * 1024 * 1024;
export const CUDA_BYTES_PER_UBATCH = 6 * 1024 * 1024;

export function scratchBytesFor(ubatchSize: number): number {
  return CUDA_FIXED_BYTES + CUDA_BYTES_PER_UBATCH * ubatchSize;
}

/**
 * Shrink `-b/-ub` until the predicted CUDA workspace fits in leftover VRAM.
 * Never raises the caller's sizes — env overrides stay a ceiling.
 */
export function fitScratch(
  leftoverBytes: number,
  current: { batchSize: number; ubatchSize: number },
): { batchSize: number; ubatchSize: number; reservedBytes: number } {
  const cap = {
    batchSize: current.batchSize,
    ubatchSize: current.ubatchSize,
  };
  let chosen = {
    batchSize: Math.min(256, cap.batchSize),
    ubatchSize: Math.min(64, cap.ubatchSize),
  };
  for (const step of SCRATCH_STEPS) {
    if (step.batchSize > cap.batchSize || step.ubatchSize > cap.ubatchSize) {
      continue;
    }
    if (scratchBytesFor(step.ubatchSize) <= leftoverBytes) {
      chosen = { batchSize: step.batchSize, ubatchSize: step.ubatchSize };
      break;
    }
  }
  return { ...chosen, reservedBytes: scratchBytesFor(chosen.ubatchSize) };
}

/** Append speed-oriented ExactPath args (after -m/-c/-ngl). */
export function appendEngineSpeedArgs(
  args: string[],
  launch: EngineLaunchOpts,
  opts?: { gpuResident?: boolean },
): void {
  args.push("-b", String(launch.batchSize));
  args.push("-ub", String(launch.ubatchSize));
  if (launch.threads > 0) args.push("-t", String(launch.threads));
  if (launch.threadsBatch > 0) args.push("-tb", String(launch.threadsBatch));
  if (launch.contBatching) args.push("--cont-batching");
  if (launch.cacheReuse > 0) {
    args.push("--cache-reuse", String(launch.cacheReuse));
  }
  if (launch.cacheTypeK && launch.cacheTypeK !== "f16") {
    args.push("-ctk", launch.cacheTypeK);
  }
  if (launch.cacheTypeV && launch.cacheTypeV !== "f16") {
    args.push("-ctv", launch.cacheTypeV);
  }
  /*
   * GPU-resident weights do not need a CUDA pinned host staging buffer.
   * Skipping it frees host RAM (and any host-mapped CUDA pool) without
   * touching quality. Off by default for CPU/hybrid so --override-tensor
   * CPU tensors keep a fast host path. YSR_NO_HOST=0 disables.
   */
  if (opts?.gpuResident && process.env.YSR_NO_HOST !== "0") {
    args.push("--no-host");
  }
}

export function resolveSpeculativeMode(opts: {
  targetPath: string;
  draftPath: string | null;
  allowSpec: boolean;
  forceSpec: boolean;
  launch: EngineLaunchOpts;
  /** Token-level EstimatePath when no same-arch draft (model-agnostic). */
  autoNgram?: boolean;
  /** When set, may prefer ngram over -md on tight VRAM (saves draft weights). */
  vramBytes?: number;
  draftBytes?: number;
  moeCpuLayers?: number;
  nLayers?: number;
}): {
  useDraft: boolean;
  specType: string | null;
  draftNMax: number;
  preferNgram: boolean;
} {
  const none = {
    useDraft: false,
    specType: null as string | null,
    draftNMax: 0,
    preferNgram: false,
  };
  if (!opts.allowSpec && !opts.forceSpec) {
    return none;
  }
  const envType = opts.launch.specType;
  if (envType === "none") {
    return none;
  }

  const draftOk =
    Boolean(opts.draftPath) &&
    draftCompatible(opts.targetPath, opts.draftPath!);
  const vramGiB = (opts.vramBytes || 0) / 1024 ** 3;
  const draftGiB = (opts.draftBytes || 0) / 1024 ** 3;
  const tightVram =
    vramGiB > 0 &&
    vramGiB < 16 &&
    draftGiB > 0.5 &&
    process.env.YSR_PREFER_DRAFT !== "1";
  const moeSpill = (opts.moeCpuLayers || 0) > 0;
  const preferNgram =
    !opts.forceSpec &&
    process.env.YSR_PREFER_DRAFT !== "1" &&
    !(opts.draftPath && isDsparkDraft(opts.draftPath)) &&
    !(opts.draftPath && pathLooksMtp(opts.draftPath)) &&
    autoNgramHelps(opts.targetPath) &&
    (tightVram || (moeSpill && draftGiB > 0.35));

  const draftN = (specType: string | null) =>
    adaptiveDraftNMax(opts.launch.draftNMax, {
      moeCpuLayers: opts.moeCpuLayers,
      nLayers: opts.nLayers,
      specType,
    });

  if (envType) {
    const mtpEnv = /mtp/i.test(envType);
    return {
      useDraft:
        (draftOk && /draft/i.test(envType) && !preferNgram) ||
        (mtpEnv && Boolean(opts.draftPath)),
      specType: envType,
      draftNMax: draftN(envType) || (mtpEnv ? 2 : 0),
      preferNgram: mtpEnv ? false : preferNgram,
    };
  }

  // Pythagoras-style: MTP always-on at launch when the GGUF supports it.
  // Tool calls benefit most (high draft acceptance) — not a separate mode.
  try {
    const mtp = planMtpForTarget(opts.targetPath);
    if (mtp.enable) {
      const nMax = Math.max(2, draftN("draft-mtp") || 2);
      return {
        useDraft: Boolean(mtp.draftPath),
        specType: "draft-mtp",
        draftNMax: nMax,
        preferNgram: false,
      };
    }
  } catch {
    /* detection optional */
  }

  if (draftOk && !preferNgram) {
    const dspark = isDsparkDraft(opts.draftPath!);
    const mtpDraft = pathLooksMtp(opts.draftPath || "");
    const specType = dspark
      ? "draft-dspark"
      : mtpDraft
        ? "draft-mtp"
        : "draft-simple";
    /* DSpark block size is fixed at 4 for current packs; other values crash. */
    const nMax = dspark ? 4 : Math.max(mtpDraft ? 2 : 0, draftN(specType));
    return {
      useDraft: true,
      specType,
      draftNMax: nMax,
      preferNgram: false,
    };
  }
  /* Token-level EstimatePath: ngram when forced or auto (no same-arch draft) */
  const wantNgram =
    opts.forceSpec ||
    process.env.YSR_NGRAM === "1" ||
    ((opts.autoNgram || preferNgram) && autoNgramHelps(opts.targetPath));
  if (wantNgram) {
    /* Measured on RTX 3090 / Glimmer Q4_K: width 8 wins prose (~205 tg) but
     * collapses JSON-like content (~68 tg); width 6 is 166 prose / 222 JSON.
     * The persisted accept ratio from the last turn closes the loop:
     * YSR_NGRAM_WIDTH overrides, else spec-feedback, else the 6 default. */
    const fb = readSpecFeedback();
    const adapted = fb ? adaptiveNgramWidth(fb.width, fb.acceptRatio) : 6;
    /* Persist the applied width so the next timing capture does not overwrite
     * it with the default: the loop must accumulate, not reset. */
    if (fb && adapted !== fb.width) writeSpecFeedback(fb.acceptRatio, adapted);
    const envWidth = Number(process.env.YSR_NGRAM_WIDTH || 0);
    const ngramN = opts.moeCpuLayers
      ? draftN("ngram-cache")
      : Number.isFinite(envWidth) && envWidth > 0
        ? Math.max(4, Math.min(8, envWidth))
        : fb
          ? adapted
          : Math.max(6, draftN("ngram-cache") || 0);
    return {
      useDraft: false,
      specType: "ngram-cache",
      draftNMax: ngramN,
      preferNgram: preferNgram || !draftOk,
    };
  }
  return none;
}

/**
 * Adaptive ngram draft width from the measured acceptance ratio.
 * Measured on Glimmer Q4_K: prose keeps accept 0.75-0.80 at width 8, JSON
 * collapses to 0.32 at 8 but is 0.91 at 6. Grow only on strong acceptance,
 * shrink on collapse, clamp to 4..8.
 */
export function adaptiveNgramWidth(prevWidth: number, acceptRatio: number | null): number {
  const prev = Math.max(4, Math.min(8, Number.isFinite(prevWidth) ? prevWidth : 6));
  if (acceptRatio === null || !Number.isFinite(acceptRatio)) return prev;
  if (acceptRatio > 0.85) return Math.min(8, prev + 2);
  if (acceptRatio < 0.5) return Math.max(4, prev - 2);
  return prev;
}

/**
 * LMS CUDA backends need vendor libcudart/cublas on LD_LIBRARY_PATH.
 *
 * Our own engine must never get them. It ships its shared objects beside the
 * binary and links the system CUDA, so borrowing another app's runtime would
 * both make us depend on that app being installed and risk shadowing our
 * libcudart/libcublas with an older major version — the fallback below matches
 * neither "cuda12" nor "cuda" in `~/.yodia-smart-router/bin/llama-server`, so
 * it used to push LM Studio's CUDA 11 *and* 12 trees at a CUDA 13 build.
 */
export function cudaVendorLibDirs(binaryPath: string): string[] {
  const dirs: string[] = [];
  let real = binaryPath;
  try {
    real = fs.realpathSync(binaryPath);
  } catch {
    /* keep path */
  }
  /* Libs live beside the real LMS binary, not an empty ~/.yodia-smart-router/bin. */
  dirs.push(path.dirname(real));
  if (path.dirname(binaryPath) !== path.dirname(real)) {
    dirs.push(path.dirname(binaryPath));
  }
  if (isManagedEngineBinary(binaryPath)) return dirs;
  const home = os.homedir();
  const vendor12 = path.join(
    home,
    ".lmstudio",
    "extensions",
    "backends",
    "vendor",
    "linux-llama-cuda12-vendor-v1",
  );
  const vendor11 = path.join(
    home,
    ".lmstudio",
    "extensions",
    "backends",
    "vendor",
    "linux-llama-cuda-vendor-v1",
  );
  if (/cuda12/i.test(real) && fs.existsSync(vendor12)) dirs.push(vendor12);
  else if (/cuda/i.test(real) && fs.existsSync(vendor11)) dirs.push(vendor11);
  else {
    if (fs.existsSync(vendor12)) dirs.push(vendor12);
    if (fs.existsSync(vendor11)) dirs.push(vendor11);
  }
  return dirs;
}

export function withCudaLibraryPath(
  binaryPath: string,
  accel: LlamaAccel,
  env: NodeJS.ProcessEnv,
): NodeJS.ProcessEnv {
  if (accel !== "cuda" && !/cuda/i.test(binaryPath)) return env;
  const extras = cudaVendorLibDirs(binaryPath);
  if (!extras.length) return env;
  const prev = env.LD_LIBRARY_PATH || "";
  const merged = [...extras, ...prev.split(":").filter(Boolean)];
  const seen = new Set<string>();
  const uniq = merged.filter((d) => {
    if (seen.has(d)) return false;
    seen.add(d);
    return true;
  });
  return { ...env, LD_LIBRARY_PATH: uniq.join(":") };
}
