/**
 * Map EngineModelProfile → YE hook gate + sketch dim for ExactPath spawn env.
 */
import type { EngineModelProfile } from "./engineProfile.js";
import type { QualityMode } from "./types.js";

export type YeGate = {
  acceptRate: number;
  sketchDim: number;
  preferredKind: string;
  /** Enable auto ngram speculative when no same-arch draft. */
  autoNgram: boolean;
  /** Suggest enabling YE hook (still requires YSR_YE_ENABLE unless forced). */
  suggestYe: boolean;
  env: Record<string, string>;
};

function majorityKind(profile: EngineModelProfile): string {
  const counts = new Map<string, number>();
  for (const L of profile.layers) {
    if (!L.accepted) continue;
    counts.set(L.kind, (counts.get(L.kind) || 0) + 1);
  }
  let best = "sketch";
  let n = 0;
  for (const [k, c] of counts) {
    if (c > n) {
      best = k;
      n = c;
    }
  }
  return best;
}

function medianDim(profile: EngineModelProfile): number {
  const dims = profile.layers
    .filter((L) => L.accepted)
    .map((L) => L.sketchDim)
    .sort((a, b) => a - b);
  if (!dims.length) {
    const all = profile.layers.map((L) => L.sketchDim).filter((d) => d > 0);
    if (!all.length) return 48;
    all.sort((a, b) => a - b);
    return all[Math.floor(all.length / 2)] || 48;
  }
  return dims[Math.floor(dims.length / 2)] || 48;
}

/** Build YE spawn env from a dim-shaped EstimatePath profile. */
export function resolveYeGate(
  profile: EngineModelProfile | null | undefined,
  qualityMode: QualityMode = "verified",
): YeGate {
  const acceptRate = profile?.acceptRate ?? 0;
  const preferredKind = profile ? majorityKind(profile) : "sketch";
  const sketchDim = Math.min(64, Math.max(8, profile ? medianDim(profile) : 48));
  /* ngram is token-level speculation (no same-arch draft). Default on unless
   * YSR_AUTO_NGRAM=0 — acceptRate gates YE hook quality, not ngram benefit. */
  const autoNgram = process.env.YSR_AUTO_NGRAM !== "0";
  const suggestYe =
    qualityMode !== "verified" && acceptRate >= 0.35;

  const env: Record<string, string> = {
    YSR_YE_ACCEPT_RATE: acceptRate.toFixed(4),
    GGML_YE_ACCEPT_RATE: acceptRate.toFixed(4),
    GGML_YE_SKETCH_DIM: String(sketchDim),
  };
  if (preferredKind === "rangefinder" || preferredKind === "factorized") {
    env.YSR_YE_PREFERRED = preferredKind;
  }

  return {
    acceptRate,
    sketchDim,
    preferredKind,
    autoNgram,
    suggestYe,
    env,
  };
}
