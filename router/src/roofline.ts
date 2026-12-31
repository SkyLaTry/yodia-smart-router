/**
 * Roofline analysis for autoregressive decode.
 *
 * Decode of one token is a memory-streaming problem, not a FLOP problem: every
 * active weight byte is read exactly once per token and each byte is used for
 * ~2 FLOPs. So the ceiling is
 *
 *     tok/s_max = effective_bandwidth / bytes_read_per_token
 *
 * where bytes_read_per_token = active weight bytes + KV bytes touched.
 *
 * Everything else in this engine (quant choice, MoE expert placement, KV dtype,
 * speculation) is an attempt to move one of those two terms. This module makes
 * the ceiling measurable so optimization is directed rather than guessed.
 */
import { execFileSync } from "node:child_process";
import os from "node:os";
import type { GgufMeta } from "./gguf.js";
import { readHostCalibration } from "./hostCalibration.js";

export type MemoryTier = "gpu" | "ram" | "disk";

export type BandwidthProfile = {
  /** GiB/s of the device memory attached to the compute unit. */
  gpuGiBs: number;
  /** GiB/s of host RAM as seen by the CPU backend. */
  ramGiBs: number;
  /** GiB/s of the NVMe/SSD tier used for fitless streaming. */
  diskGiBs: number;
  /** PCIe GiB/s — cost of moving a CPU-resident weight to the GPU. */
  pcieGiBs: number;
  source: "measured" | "table" | "env" | "default";
  gpuName?: string;
  /**
   * True when `gpuGiBs` came from an observation on this host rather than a
   * vendor table or a fallback. Consumers reporting a predicted throughput
   * should say so when this is false.
   */
  gpuCalibrated?: boolean;
};

/**
 * Two throughput measurements of the same architecture at different weight
 * sizes determine both terms of `T = T_fix + bytes / BW_eff`.
 *
 * The fixed term is the per-token cost of executing the graph itself and is
 * independent of model size, so it sets a hard ceiling of `1 / T_fix` tok/s that
 * no quantization or configuration change can cross. Measuring it is the only
 * way to tell whether a throughput target is a tuning problem or a kernel one.
 */
export function calibrateFixedCost(
  points: Array<{ weightBytes: number; tokensPerSecond: number }>,
): { fixedSeconds: number; bandwidthGiBs: number; ceilingTokensPerSecond: number } | null {
  if (points.length < 2) return null;
  const sorted = [...points].sort((a, b) => a.weightBytes - b.weightBytes);
  const lo = sorted[0]!;
  const hi = sorted[sorted.length - 1]!;
  if (lo.tokensPerSecond <= 0 || hi.tokensPerSecond <= 0) return null;

  const dBytes = hi.weightBytes - lo.weightBytes;
  const dSeconds = 1 / hi.tokensPerSecond - 1 / lo.tokensPerSecond;
  if (dBytes <= 0 || dSeconds <= 0) return null;

  const bandwidth = dBytes / dSeconds;
  const fixedSeconds = 1 / lo.tokensPerSecond - lo.weightBytes / bandwidth;
  if (!(fixedSeconds > 0)) return null;

  return {
    fixedSeconds,
    bandwidthGiBs: bandwidth / GIB,
    ceilingTokensPerSecond: 1 / fixedSeconds,
  };
}

/** Calibrated per-token graph cost, in seconds. `YSR_FIXED_MS_PER_TOKEN` sets it. */
export function fixedSecondsPerToken(): number {
  const ms = Number(process.env.YSR_FIXED_MS_PER_TOKEN || 0);
  return ms > 0 ? ms / 1000 : 0;
}

export type DecodeRoofline = {
  /** Bytes of weights actually read for one token (MoE-aware). */
  activeWeightBytes: number;
  /** Bytes of KV cache streamed for one token at the given position. */
  kvReadBytes: number;
  bytesPerToken: number;
  /** Seconds of pure memory traffic per token, per tier. */
  gpuSeconds: number;
  ramSeconds: number;
  /** Ceiling if nothing but bandwidth mattered. */
  maxTokensPerSecond: number;
  /** Which tier owns the largest share of the per-token time. */
  bottleneck: MemoryTier | "compute";
  /** Fraction of the ceiling actually achieved, when a measurement is given. */
  achievedFraction?: number;
  notes: string[];
};

export type ModelGeometry = {
  nLayers: number;
  /** Total on-disk weight bytes. */
  weightBytes: number;
  /** Bytes belonging to per-expert FFN tensors (0 for dense models). */
  expertBytes: number;
  expertCount: number;
  expertUsedCount: number;
  /**
   * Layers holding a KV cache that grows with context. Hybrid SSM models keep
   * full attention on only a fraction of their blocks.
   */
  kvLayers: number;
  /**
   * KV-bearing layers split by growth: dense layers grow with context, SWA
   * layers are capped at `swaWindow` positions. Undefined on manually built
   * geometries (treated as all-dense).
   */
  denseKvLayers?: number;
  swaKvLayers?: number;
  swaWindow?: number;
  /**
   * Fixed SWA cache capacity at f16 (swaKvLayers × window × per-layer bytes).
   * Reserved once, independent of context length.
   */
  kvFixedBytesF16?: number;
  /** Layers using constant-size recurrent (SSM/linear-attention) state. */
  ssmLayers: number;
  /** Context-independent recurrent state bytes for one sequence. */
  ssmStateBytes: number;
  /**
   * Exact KV growth bytes per context token at f16 (dense layers only when
   * the SWA split is known; all KV layers otherwise).
   */
  kvBytesPerTokenF16: number;
  moe: boolean;
  hybrid: boolean;
};

const GIB = 1024 ** 3;

/**
 * Peak theoretical bandwidth by GPU family, in vendor GB/s (10^9 bytes).
 * Converted to GiB/s and derated to a realistic streaming fraction below.
 */
const GPU_BW_TABLE: Array<[RegExp, number]> = [
  [/RTX\s*5090/i, 1792],
  [/RTX\s*4090/i, 1008],
  [/RTX\s*4080/i, 717],
  [/RTX\s*3090\s*Ti/i, 1008],
  [/RTX\s*3090/i, 936],
  [/RTX\s*3080\s*Ti/i, 912],
  [/RTX\s*3080/i, 760],
  [/RTX\s*3070/i, 448],
  [/RTX\s*3060/i, 360],
  [/A100/i, 1555],
  [/H100/i, 3350],
  [/RTX\s*A6000/i, 768],
  [/RTX\s*2080\s*Ti/i, 616],
];

let cachedBw: BandwidthProfile | null = null;

function gpuNameFromSmi(): string | null {
  try {
    const out = execFileSync(
      "nvidia-smi",
      ["--query-gpu=name", "--format=csv,noheader"],
      { encoding: "utf8", timeout: 4000 },
    );
    const first = out.split("\n")[0]?.trim();
    return first || null;
  } catch {
    return null;
  }
}

/**
 * Measure host RAM streaming bandwidth with a large sequential copy. Cheap
 * (~50 ms) and far more honest than assuming a DDR generation.
 */
function measureRamBandwidthGiBs(): number | null {
  try {
    const n = 32 * 1024 * 1024; /* 256 MiB of Float64 */
    const src = new Float64Array(n);
    const dst = new Float64Array(n);
    src.fill(1.5);
    /* Warm the pages so we time streaming, not first-touch faults. */
    dst.set(src.subarray(0, n));
    const t0 = process.hrtime.bigint();
    dst.set(src);
    const t1 = process.hrtime.bigint();
    const seconds = Number(t1 - t0) / 1e9;
    if (seconds <= 0) return null;
    /* A copy touches the buffer twice: one read stream + one write stream. */
    const bytes = n * 8 * 2;
    return bytes / seconds / GIB;
  } catch {
    return null;
  }
}

function envNum(key: string): number | null {
  const raw = process.env[key];
  if (!raw) return null;
  const v = Number(raw);
  return Number.isFinite(v) && v > 0 ? v : null;
}

/** Resolve per-tier bandwidth once per process. */
export function bandwidthProfile(opts?: { refresh?: boolean }): BandwidthProfile {
  if (cachedBw && !opts?.refresh) return cachedBw;

  const envGpu = envNum("YSR_GPU_BW_GIBS");
  const envRam = envNum("YSR_RAM_BW_GIBS");
  const envDisk = envNum("YSR_DISK_BW_GIBS");

  const gpuName = gpuNameFromSmi();
  let gpuPeak = 0;
  if (gpuName) {
    for (const [re, bw] of GPU_BW_TABLE) {
      if (re.test(gpuName)) {
        gpuPeak = bw;
        break;
      }
    }
  }

  const measuredRam = envRam ? null : measureRamBandwidthGiBs();

  /*
   * A calibration measured on this host outranks any table. It is only trusted
   * for the GPU it was taken on, since the number is device-specific.
   */
  const cal = readHostCalibration();
  const calGpu =
    cal?.gpuGiBs && (!cal.gpuName || !gpuName || cal.gpuName === gpuName)
      ? cal.gpuGiBs
      : null;

  /* Vendor GB/s → GiB/s, then ~85% of peak as the realistic GEMV streaming rate. */
  const gpuPeakGiBs = gpuPeak > 0 ? (gpuPeak * 1e9) / GIB : 0;

  /*
   * Never leave this at zero. The table is a 13-row whitelist, so any newer,
   * AMD, Intel or Apple part misses it, and a zero here silently turns every
   * predicted throughput into zero. A conservative discrete-GPU figure keeps
   * predictions in the right order of magnitude; `gpuCalibrated` tells the
   * caller not to trust it precisely.
   */
  const gpuGiBs = envGpu ?? calGpu ?? (gpuPeakGiBs > 0 ? gpuPeakGiBs * 0.85 : 200);

  cachedBw = {
    gpuGiBs,
    ramGiBs: envRam ?? measuredRam ?? 20,
    /*
     * 1.5 GiB/s, not a drive's rated sequential figure. Measured cold via
     * O_DIRECT on a consumer NVMe: 1.0 GiB/s at one reader, saturating at
     * ~1.5 with sixteen — against a 3.4 GB/s rating. Weight paging is a
     * shallow-queue random workload and never sees the number on the box, so a
     * rated figure here would make every fitless plan look 2-3x better than it
     * runs. Prefer a measurement (`engine calibrate`).
     */
    diskGiBs: envDisk ?? cal?.diskGiBs ?? 1.5,
    pcieGiBs: envNum("YSR_PCIE_BW_GIBS") ?? 12,
    source:
      envGpu || envRam
        ? "env"
        : calGpu || measuredRam
          ? "measured"
          : gpuPeak
            ? "table"
            : "default",
    gpuName: gpuName || undefined,
    gpuCalibrated: Boolean(envGpu || calGpu),
  };
  return cachedBw;
}

/** True when a tensor name is a per-expert FFN weight (MoE routed block). */
function isExpertTensor(name: string): boolean {
  return /ffn_(gate|up|down)_exps|\bexperts?\b/i.test(name);
}

const GGML_TYPE_BITS: Record<number, number> = {
  0: 32 /* F32 */,
  1: 16 /* F16 */,
  2: 4.5 /* Q4_0 */,
  3: 5 /* Q4_1 */,
  6: 5.5 /* Q5_0 */,
  7: 6 /* Q5_1 */,
  8: 8.5 /* Q8_0 */,
  9: 8.5 /* Q8_1 */,
  10: 2.6 /* Q2_K */,
  11: 3.4 /* Q3_K */,
  12: 4.5 /* Q4_K */,
  13: 5.5 /* Q5_K */,
  14: 6.6 /* Q6_K */,
  15: 8.5 /* Q8_K */,
  16: 2.1 /* IQ2_XXS */,
  17: 2.3 /* IQ2_XS */,
  18: 3.1 /* IQ3_XXS */,
  19: 1.6 /* IQ1_S */,
  20: 4.3 /* IQ4_NL */,
  21: 2.5 /* IQ3_S */,
  22: 2.5 /* IQ2_S */,
  23: 4.3 /* IQ4_XS */,
  30: 1.75 /* IQ1_M */,
};

function tensorBytes(dims: number[], type: number): number {
  const elems = dims.reduce((a, b) => a * (b || 1), 1);
  const bits = GGML_TYPE_BITS[type] ?? 4.5;
  return Math.ceil((elems * bits) / 8);
}

/**
 * Per-layer attention/SSM census from tensor names.
 *
 * Hybrid architectures (Qwen3.5-Next class) interleave gated-DeltaNet blocks,
 * which keep a constant-size recurrent state, with a minority of full-attention
 * blocks that own the only context-growing KV cache. Charging KV to all layers
 * overstates the cache several-fold and makes the planner spill layers to the
 * CPU that would have fit in VRAM.
 */
/**
 * Per-layer SWA flags from GGUF metadata. Explicit arrays win; a scalar
 * pattern uses llama.cpp's default convention (dense_first=false: layers with
 * `il % pattern < pattern - 1` are SWA). No pattern + no window = all dense.
 */
function swaFlags(meta: GgufMeta, kvLayerSet: Set<number>): { dense: number; swa: number } {
  const window = meta.slidingWindow || 0;
  if (!(window > 0) || kvLayerSet.size === 0) return { dense: kvLayerSet.size, swa: 0 };
  const pat = meta.slidingWindowPattern;
  let swa = 0;
  for (const il of kvLayerSet) {
    let isSwa = false;
    if (Array.isArray(pat)) isSwa = pat[il] === true;
    else if (typeof pat === "number" && pat > 0) isSwa = il % pat < pat - 1;
    if (isSwa) swa++;
  }
  return { dense: kvLayerSet.size - swa, swa };
}

function layerCensus(meta: GgufMeta): {
  kvLayers: number;
  denseKvLayers: number;
  swaKvLayers: number;
  ssmLayers: number;
  /** Widths of the K and V projections on a full-attention layer. */
  kWidth: number;
  vWidth: number;
  ssmStateBytes: number;
} {
  const kv = new Set<number>();
  const ssm = new Set<number>();
  let kWidth = 0;
  let vWidth = 0;
  let convBytes = 0;
  let recurrentBytes = 0;
  const emb = meta.embeddingLength || 0;

  const otherDim = (dims: number[]): number => {
    const [a, b] = dims;
    if (emb > 0 && a === emb) return b;
    if (emb > 0 && b === emb) return a;
    return Math.min(a || 0, b || 0);
  };

  for (const t of meta.tensors) {
    const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
    if (!m) continue;
    const li = Number(m[1]);
    const leaf = m[2];
    if (leaf === "attn_k.weight" && t.dims.length === 2) {
      kv.add(li);
      kWidth = kWidth || otherDim(t.dims);
    } else if (leaf === "attn_v.weight" && t.dims.length === 2) {
      kv.add(li);
      vWidth = vWidth || otherDim(t.dims);
    } else if (leaf.startsWith("ssm_")) {
      ssm.add(li);
      if (leaf === "ssm_conv1d.weight" && t.dims.length === 2 && !convBytes) {
        /* Rolling conv window: (kernel-1) positions of the inner width. */
        const [k, inner] = t.dims;
        convBytes = Math.max(0, (k - 1)) * inner * 4;
      }
    }
  }

  if (ssm.size > 0 && !recurrentBytes) {
    /*
     * Gated DeltaNet keeps an outer-product state per head. Derived from the
     * fused QKV width and the SSM head count when both are visible.
     */
    const heads = meta.tensors.find((t) => /^blk\.\d+\.ssm_a$/.test(t.name));
    const norm = meta.tensors.find((t) => /^blk\.\d+\.ssm_norm\.weight$/.test(t.name));
    const nHeads = heads?.dims?.[0] || 0;
    const headDim = norm?.dims?.[0] || 0;
    if (nHeads > 0 && headDim > 0) recurrentBytes = nHeads * headDim * headDim * 4;
  }

  const kvForSplit =
    kv.size > 0
      ? kv
      : new Set(Array.from({ length: Math.max(0, meta.blockCount || 0) }, (_, i) => i));
  const split = swaFlags(meta, kvForSplit);

  return {
    kvLayers: kv.size,
    denseKvLayers: split.dense,
    swaKvLayers: split.swa,
    ssmLayers: ssm.size,
    kWidth,
    vWidth: vWidth || kWidth,
    ssmStateBytes: ssm.size * (convBytes + recurrentBytes),
  };
}

/**
 * Derive the geometry that actually drives decode cost. Falls back to whole-file
 * bytes when tensor info is unavailable.
 */
export function modelGeometry(meta: GgufMeta): ModelGeometry {
  const nLayers = Math.max(1, meta.blockCount || 1);
  const expertCount = meta.expertCount || 0;
  const expertUsedCount = meta.expertUsedCount || 0;
  const moe = expertCount > 1 && expertUsedCount > 0;

  let expertBytes = 0;
  if (moe) {
    for (const t of meta.tensors) {
      if (isExpertTensor(t.name)) expertBytes += tensorBytes(t.dims, t.type);
    }
  }

  const census = layerCensus(meta);
  const headKv = meta.headCountKv || meta.headCount || 0;
  /* Only full-attention layers hold a context-growing cache. */
  const kvLayers = census.kvLayers > 0 ? census.kvLayers : nLayers;
  const denseKvLayers = census.kvLayers > 0 ? census.denseKvLayers : Math.max(0, nLayers - census.swaKvLayers);
  const swaKvLayers = census.swaKvLayers;
  const swaWindow = meta.slidingWindow || 0;
  /*
   * Tensor widths already include every KV head, so they are summed directly.
   * Metadata head_length is the fallback when tensor info is unavailable.
   */
  const perLayerF16 =
    census.kWidth > 0
      ? (census.kWidth + census.vWidth) * 2
      : headKv > 0 && meta.keyLength
        ? headKv * ((meta.keyLength || 0) + (meta.valueLength || meta.keyLength || 0)) * 2
        : 0;

  return {
    nLayers,
    weightBytes: meta.bytes,
    expertBytes,
    expertCount,
    expertUsedCount,
    kvLayers,
    denseKvLayers,
    swaKvLayers,
    swaWindow,
    kvFixedBytesF16: Math.round(swaKvLayers * perLayerF16 * swaWindow),
    ssmLayers: census.ssmLayers,
    ssmStateBytes: census.ssmStateBytes,
    kvBytesPerTokenF16: Math.round(denseKvLayers * perLayerF16),
    moe,
    hybrid: census.ssmLayers > 0 && census.kvLayers > 0,
  };
}

/** Bytes per element of a llama.cpp KV cache dtype. */
export function kvElementBytes(cacheType: string | null | undefined): number {
  switch ((cacheType || "f16").toLowerCase()) {
    case "f32":
      return 4;
    case "f16":
    case "bf16":
      return 2;
    case "q8_0":
      return 1.06;
    case "q5_1":
      return 0.75;
    case "q5_0":
      return 0.69;
    case "q4_1":
      return 0.63;
    case "q4_0":
      return 0.56;
    default:
      return 2;
  }
}

/**
 * Exact KV bytes for one token of context, honouring the cache dtype.
 * Replaces the historical flat 96 KiB/token guess.
 */
export function kvBytesPerToken(
  geom: ModelGeometry,
  cacheType?: string | null,
): number {
  if (geom.kvBytesPerTokenF16 <= 0) return 96 * 1024;
  const scale = kvElementBytes(cacheType) / 2;
  return Math.ceil(geom.kvBytesPerTokenF16 * scale);
}

/**
 * Total KV allocation at one context length: dense-layer growth plus the
 * fixed SWA cache. For non-SWA geometries this is ctx * bytesPerToken.
 */
export function kvBytesAtContext(
  geom: ModelGeometry,
  ctx: number,
  cacheType?: string | null,
): number {
  const scale = kvElementBytes(cacheType) / 2;
  const growth = Math.max(0, ctx) * kvBytesPerToken(geom, cacheType);
  const fixed = Math.ceil((geom.kvFixedBytesF16 || 0) * scale);
  return growth + fixed;
}

/** KV bytes read in one decode step: all dense positions + up to one SWA window. */
export function kvReadBytesAtPositions(
  geom: ModelGeometry,
  positions: number,
  cacheType?: string | null,
): number {
  const pos = Math.max(0, positions);
  const growth = pos * kvBytesPerToken(geom, cacheType);
  const window = geom.swaWindow || 0;
  const swaLayers = geom.swaKvLayers || 0;
  if (!window || !swaLayers || !geom.kvFixedBytesF16) return growth;
  const scale = kvElementBytes(cacheType) / 2;
  const swaPerToken = (geom.kvFixedBytesF16 / window) * scale;
  return growth + Math.min(pos, window) * swaPerToken;
}

/**
 * Weight bytes read for a single decode step. For MoE only the routed experts
 * of each layer are touched, which is why a 1T-parameter MoE can decode at the
 * cost of a ~32B dense model — provided those experts are resident.
 */
export function activeWeightBytes(geom: ModelGeometry): number {
  if (!geom.moe || geom.expertBytes <= 0) return geom.weightBytes;
  const dense = Math.max(0, geom.weightBytes - geom.expertBytes);
  const frac = Math.min(1, geom.expertUsedCount / Math.max(1, geom.expertCount));
  return dense + geom.expertBytes * frac;
}

/**
 * Full per-token roofline. `gpuFraction` is the share of active weight bytes
 * resident in VRAM; the remainder is streamed from host RAM by the CPU backend.
 */
export function decodeRoofline(opts: {
  geom: ModelGeometry;
  /** Share of active weight bytes on the GPU (0..1). */
  gpuFraction: number;
  /** Tokens already in the KV cache — attention reads all of them. */
  kvPositions: number;
  cacheType?: string | null;
  bw?: BandwidthProfile;
  /** Measured tok/s, to report the achieved fraction of the ceiling. */
  measuredTokensPerSecond?: number;
  /** Mean tokens accepted per verify step under speculative decoding. */
  acceptedPerStep?: number;
  /** Calibrated per-token graph cost. Defaults to YSR_FIXED_MS_PER_TOKEN. */
  fixedSeconds?: number;
}): DecodeRoofline {
  const bw = opts.bw ?? bandwidthProfile();
  const notes: string[] = [];
  const active = activeWeightBytes(opts.geom);
  const frac = Math.max(0, Math.min(1, opts.gpuFraction));

  const gpuBytes = active * frac;
  const ramBytes = active * (1 - frac);
  const kvRead = kvReadBytesAtPositions(opts.geom, opts.kvPositions, opts.cacheType);

  const gpuBw = bw.gpuGiBs > 0 ? bw.gpuGiBs * GIB : 0;
  const ramBw = bw.ramGiBs * GIB;

  /* KV lives with the layers it belongs to; charge it at the dominant tier. */
  const gpuSeconds = gpuBw > 0 ? (gpuBytes + kvRead * frac) / gpuBw : 0;
  const ramSeconds = (ramBytes + kvRead * (1 - frac)) / ramBw;
  const fixed = opts.fixedSeconds ?? fixedSecondsPerToken();
  const total = gpuSeconds + ramSeconds + fixed;
  if (fixed > 0) {
    notes.push(
      `includes a calibrated ${(fixed * 1000).toFixed(1)} ms/token graph cost ` +
        `(hard ceiling ${(1 / fixed).toFixed(0)} tok/s)`,
    );
  }

  let ceiling = total > 0 ? 1 / total : 0;
  const speculative = Math.max(1, opts.acceptedPerStep || 1);
  if (speculative > 1) {
    /*
     * Speculation reuses one weight-streaming pass to emit several tokens, so
     * it lifts the roofline itself rather than merely closing the gap to it.
     */
    ceiling *= speculative;
    notes.push(
      `speculation x${speculative.toFixed(2)} accepted/step raises the ceiling`,
    );
  }

  let bottleneck: DecodeRoofline["bottleneck"] = "gpu";
  if (ramSeconds > gpuSeconds) bottleneck = "ram";
  if (gpuBw <= 0) bottleneck = "ram";

  if (opts.geom.moe) {
    notes.push(
      `MoE: ${(active / GIB).toFixed(2)} GiB active of ${(opts.geom.weightBytes / GIB).toFixed(2)} GiB total ` +
        `(${opts.geom.expertUsedCount}/${opts.geom.expertCount} experts)`,
    );
  }
  if (kvRead > active * 0.25) {
    notes.push(
      `KV traffic is ${(kvRead / GIB).toFixed(2)} GiB/token — attention, not weights, dominates`,
    );
  }

  const out: DecodeRoofline = {
    activeWeightBytes: active,
    kvReadBytes: kvRead,
    bytesPerToken: active + kvRead,
    gpuSeconds,
    ramSeconds,
    maxTokensPerSecond: ceiling,
    bottleneck,
    notes,
  };

  if (opts.measuredTokensPerSecond && ceiling > 0) {
    out.achievedFraction = opts.measuredTokensPerSecond / ceiling;
    if (out.achievedFraction < 0.5) {
      out.bottleneck = "compute";
      notes.push(
        `only ${(out.achievedFraction * 100).toFixed(0)}% of the bandwidth ceiling — ` +
          `kernel/dequant bound, not memory bound`,
      );
    }
  }
  return out;
}

/**
 * How many tok/s a target is away from physics, and what would have to change.
 * Used by the tuner to decide whether a knob is worth sweeping at all.
 */
export function feasibility(opts: {
  geom: ModelGeometry;
  targetTokensPerSecond: number;
  gpuFraction: number;
  kvPositions: number;
  cacheType?: string | null;
  bw?: BandwidthProfile;
}): {
  feasible: boolean;
  ceiling: number;
  requiredAcceptedPerStep: number;
  requiredActiveGiB: number;
  reason: string;
} {
  const base = decodeRoofline({ ...opts, acceptedPerStep: 1 });
  const ceiling = base.maxTokensPerSecond;
  const target = Math.max(1, opts.targetTokensPerSecond);
  const requiredAcceptedPerStep = target / Math.max(1e-9, ceiling);
  const bw = opts.bw ?? bandwidthProfile();
  const requiredActiveGiB = (bw.gpuGiBs * GIB) / target / GIB;

  if (ceiling >= target) {
    return {
      feasible: true,
      ceiling,
      requiredAcceptedPerStep: 1,
      requiredActiveGiB,
      reason: `ceiling ${ceiling.toFixed(0)} tok/s already exceeds the ${target} tok/s target; the gap is kernel efficiency`,
    };
  }

  /*
   * A calibrated graph cost caps throughput independently of model size, so no
   * quantization or configuration change can cross it — only fewer/fused kernels.
   */
  const fixed = fixedSecondsPerToken();
  if (fixed > 0 && 1 / fixed < target) {
    return {
      feasible: false,
      ceiling,
      requiredAcceptedPerStep,
      requiredActiveGiB,
      reason:
        `the ${(fixed * 1000).toFixed(1)} ms/token graph cost caps this architecture at ` +
        `${(1 / fixed).toFixed(0)} tok/s regardless of weight size — reaching ${target} tok/s ` +
        `needs that cost cut to ${((1 / target) * 1000).toFixed(1)} ms by fusing kernels`,
    };
  }
  if (requiredAcceptedPerStep <= 4) {
    return {
      feasible: true,
      ceiling,
      requiredAcceptedPerStep,
      requiredActiveGiB,
      reason: `needs ${requiredAcceptedPerStep.toFixed(2)} accepted tokens per verify step — reachable with speculative decoding`,
    };
  }
  return {
    feasible: false,
    ceiling,
    requiredAcceptedPerStep,
    requiredActiveGiB,
    reason:
      `${target} tok/s needs ${requiredAcceptedPerStep.toFixed(1)}x speculation over a ${ceiling.toFixed(1)} tok/s ceiling, ` +
      `or active weights under ${requiredActiveGiB.toFixed(2)} GiB`,
  };
}

/** Host summary for telemetry and the self-test report. */
export function describeBandwidth(bw = bandwidthProfile()): string {
  return (
    `gpu=${bw.gpuGiBs.toFixed(0)} GiB/s${bw.gpuCalibrated ? "" : "~est"}` +
    `${bw.gpuName ? ` (${bw.gpuName})` : ""} ` +
    `ram=${bw.ramGiBs.toFixed(1)} GiB/s disk=${bw.diskGiBs.toFixed(1)} GiB/s ` +
    `cores=${os.cpus()?.length || "?"} src=${bw.source}`
  );
}
