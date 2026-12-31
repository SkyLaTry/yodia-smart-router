/**
 * Hardware-aware quant guidance — bit *allocation*, not bit *coding*.
 * Filename + GGUF tensor types + host VRAM suggest a practical tier.
 */
import path from "node:path";
import { readGgufMeta } from "./gguf.js";

export type QuantTier =
  | "Q1_0"
  | "Q2_K"
  | "Q3_K"
  | "Q4_K_M"
  | "Q5_K_M"
  | "Q6_K"
  | "Q8_0"
  | "IQ4_XS"
  | "IQ4_NL"
  | "F16"
  | "unknown";

export type QuantRecommend = {
  detected: QuantTier;
  /** Suggested pull/import tier for this host. */
  suggested: QuantTier;
  vramGiB: number;
  weightGiB: number;
  isMoe: boolean;
  reason: string;
  /** When a smaller same-arch draft helps speculative decode. */
  draftHint: string;
};

const TIER_ORDER: QuantTier[] = [
  "Q1_0",
  "IQ4_XS",
  "IQ4_NL",
  "Q2_K",
  "Q3_K",
  "Q4_K_M",
  "Q5_K_M",
  "Q6_K",
  "Q8_0",
  "F16",
];

const FILENAME_QUANT = [
  [/Q1[_-]?0/i, "Q1_0"],
  [/IQ4[_-]?XS/i, "IQ4_XS"],
  [/IQ4[_-]?NL/i, "IQ4_NL"],
  [/Q2[_-]?K/i, "Q2_K"],
  [/Q3[_-]?K/i, "Q3_K"],
  [/Q4[_-]?K[_-]?M/i, "Q4_K_M"],
  [/Q4[_-]?K/i, "Q4_K_M"],
  [/Q5[_-]?K/i, "Q5_K_M"],
  [/Q6[_-]?K/i, "Q6_K"],
  [/Q8[_-]?0/i, "Q8_0"],
  [/F16/i, "F16"],
] as const;

export function detectQuantTier(filePath: string): QuantTier {
  const base = path.basename(filePath);
  for (const [re, tier] of FILENAME_QUANT) {
    if (re.test(base)) return tier;
  }
  return "unknown";
}

/**
 * Recommend a quant tier for the host. Does not re-quantize — guides import/pull.
 */
export function recommendQuant(opts: {
  modelPath: string;
  vramBytes: number;
  ramBytes?: number;
}): QuantRecommend {
  const meta = readGgufMeta(opts.modelPath);
  const detected = detectQuantTier(opts.modelPath);
  const vramGiB = opts.vramBytes / 1024 ** 3;
  const weightGiB = meta.bytes / 1024 ** 3;
  const isMoe = Boolean(meta.expertCount && meta.expertCount > 1);
  const ctxReserveGiB = 4;
  const headroomGiB = 2;
  const budgetGiB = Math.max(0, vramGiB - ctxReserveGiB - headroomGiB);

  let suggested = detected;
  let reason = "detected quant fits this GPU with Yodia context headroom";

  if (vramGiB <= 0) {
    suggested = weightGiB > 20 ? "Q4_K_M" : "Q4_K_M";
    reason = "CPU-only host — prefer Q4_K_M balance of quality and RAM";
  } else if (isMoe && vramGiB < 16) {
    suggested = pickTierAtMost("Q4_K_M", budgetGiB, weightGiB);
    reason =
      "MoE on ≤16 GiB VRAM — Q4_K_M or lighter + --n-cpu-moe; expert cache upstream pending";
  } else if (weightGiB > budgetGiB * 1.1) {
    suggested = pickTierForBudget(weightGiB, budgetGiB, detected);
    reason = `weights ${weightGiB.toFixed(1)} GiB exceed ~${budgetGiB.toFixed(1)} GiB VRAM budget after KV`;
  } else if (vramGiB >= 20 && detected === "unknown") {
    suggested = "Q4_K_M";
    reason = "high VRAM — Q4_K_M is the default quality/speed sweet spot";
  }

  const draftHint = draftHintFor(suggested, isMoe, vramGiB);
  return {
    detected,
    suggested,
    vramGiB,
    weightGiB,
    isMoe,
    reason,
    draftHint,
  };
}

function pickTierForBudget(
  weightGiB: number,
  budgetGiB: number,
  detected: QuantTier,
): QuantTier {
  const ratio = budgetGiB / Math.max(0.1, weightGiB);
  if (ratio >= 0.95) return detected !== "unknown" ? detected : "Q4_K_M";
  if (ratio >= 0.7) return pickTierAtMost("Q4_K_M", budgetGiB, weightGiB);
  if (ratio >= 0.45) return pickTierAtMost("Q3_K", budgetGiB, weightGiB);
  if (ratio >= 0.3) return pickTierAtMost("Q2_K", budgetGiB, weightGiB);
  return "Q1_0";
}

function pickTierAtMost(
  cap: QuantTier,
  budgetGiB: number,
  weightGiB: number,
): QuantTier {
  const capIdx = TIER_ORDER.indexOf(cap);
  for (let i = capIdx; i >= 0; i--) {
    const tier = TIER_ORDER[i]!;
    const factor = tierBytesFactor(tier);
    if (weightGiB * factor <= budgetGiB * 1.05) return tier;
  }
  return "Q1_0";
}

/** Rough relative size vs Q4_K_M (not exact — guides only). */
function tierBytesFactor(tier: QuantTier): number {
  switch (tier) {
    case "Q1_0":
      return 0.28;
    case "IQ4_XS":
    case "IQ4_NL":
      return 0.38;
    case "Q2_K":
      return 0.45;
    case "Q3_K":
      return 0.62;
    case "Q4_K_M":
      return 1;
    case "Q5_K_M":
      return 1.15;
    case "Q6_K":
      return 1.35;
    case "Q8_0":
      return 1.75;
    case "F16":
      return 3.5;
    default:
      return 1;
  }
}

function draftHintFor(
  tier: QuantTier,
  isMoe: boolean,
  vramGiB: number,
): string {
  if (isMoe && vramGiB < 16) {
    return "use ngram-cache speculative; skip -md unless draft < 500 MiB same-arch";
  }
  if (tier === "Q1_0" || tier === "Q2_K") {
    return "Q1/Q2 are compute-bound: skip auto-ngram (hurts when accept≈0); prefer a colocated *dspark* sidecar or same-arch draft";
  }
  if (vramGiB >= 16) {
    return "pull a same-arch draft ≤35% of target size for draft-simple speculative";
  }
  return "ngram-cache default; optional small same-arch draft if VRAM allows";
}
