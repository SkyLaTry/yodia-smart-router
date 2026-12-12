/**
 * Host-RAM budget for ExactPath weight spill (GPU→RAM offload).
 *
 * Large GGUFs that exceed VRAM must park cold tensors in RAM so KV can still
 * target the mid ladder step (131 072). Defaults are aggressive on purpose:
 *   - healthy MemAvailable: up to ~55% of MemTotal (floor was “50% or more”)
 *   - stressed (available < 40% of total): up to ~35% of MemTotal (~33%+)
 * Always capped by 90% of MemAvailable so the desktop is not OOMed.
 *
 * Env:
 *   YSR_RAM_WEIGHT_FRAC           healthy fraction of MemTotal (default 0.55)
 *   YSR_RAM_WEIGHT_FRAC_STRESSED  stressed fraction (default 0.35)
 *   YSR_RAM_WEIGHT_AVAIL_CAP      fraction of MemAvailable cap (default 0.90)
 *   YSR_RAM_STRESS_RATIO          available/total below → stressed (default 0.40)
 */
/** Preferred soft floor when hybrid/full-GPU physics allow (≥ harness 65k). */
export const MID_CTX_LADDER_TARGET = 131_072;

/**
 * Default power soft ceiling (CONTEXT_BUCKETS rung). Stops ExactPath from
 * razor-loading model-max (~262k) on day-one; still above mid ladder so long
 * agent turns avoid premature compaction. Override with YSR_CTX_SOFT_TARGET
 * (tokens), or `0`/`max`/`full` for model-max.
 */
export const SOFT_CTX_POWER_CEILING = 174_763;

export type RamBudgetInput = {
  /** MemAvailable (or best free estimate). */
  ramAvailableBytes: number;
  /** MemTotal when known; falls back to available. */
  ramTotalBytes?: number;
  env?: NodeJS.ProcessEnv;
};

export function usableHostRamForWeights(opts: RamBudgetInput): number {
  const env = opts.env ?? process.env;
  const avail = Math.max(0, Math.floor(opts.ramAvailableBytes || 0));
  const total = Math.max(
    avail,
    Math.floor(opts.ramTotalBytes || 0) || avail,
  );
  if (avail <= 0) return 0;

  const stressRatioRaw = Number(env.YSR_RAM_STRESS_RATIO);
  const stressRatio =
    Number.isFinite(stressRatioRaw) && stressRatioRaw > 0 && stressRatioRaw < 1
      ? stressRatioRaw
      : 0.4;
  const stressed = avail < total * stressRatio;

  const healthyRaw = Number(env.YSR_RAM_WEIGHT_FRAC);
  const stressedRaw = Number(env.YSR_RAM_WEIGHT_FRAC_STRESSED);
  const healthyFrac =
    Number.isFinite(healthyRaw) && healthyRaw > 0 && healthyRaw <= 0.85
      ? healthyRaw
      : 0.55;
  const stressedFrac =
    Number.isFinite(stressedRaw) && stressedRaw > 0 && stressedRaw <= 0.7
      ? stressedRaw
      : 0.35;
  const frac = stressed ? stressedFrac : healthyFrac;

  const availCapRaw = Number(env.YSR_RAM_WEIGHT_AVAIL_CAP);
  const availCap =
    Number.isFinite(availCapRaw) && availCapRaw > 0 && availCapRaw <= 1
      ? availCapRaw
      : 0.9;

  const fromTotal = Math.floor(total * frac);
  const fromAvail = Math.floor(avail * availCap);
  return Math.max(0, Math.min(fromTotal, fromAvail));
}

/**
 * Largest context bucket ≤ hardCap that fits when cold weights may spill to RAM.
 * Returns null when not even `floor` fits (caller keeps harness floor / fails).
 */
export function maxContextWithRamSpill(opts: {
  weightBytes: number;
  vramUsableBytes: number;
  ramBudgetBytes: number;
  bytesPerToken: number;
  nParallel?: number;
  hardCap: number;
  floor: number;
  buckets: readonly number[];
}): number | null {
  const bpt = Math.max(1, opts.bytesPerToken);
  const nParallel = Math.max(1, opts.nParallel ?? 1);
  const hard = Math.max(1, Math.floor(opts.hardCap));
  const floor = Math.max(1, Math.min(hard, Math.floor(opts.floor)));
  const vram = Math.max(0, opts.vramUsableBytes);
  const ram = Math.max(0, opts.ramBudgetBytes);
  const weight = Math.max(0, opts.weightBytes);

  const candidates = [...opts.buckets]
    .filter((b) => b <= hard && b >= floor)
    .sort((a, b) => b - a);
  if (!candidates.includes(floor)) candidates.push(floor);
  candidates.sort((a, b) => b - a);

  for (const ctx of candidates) {
    const kv = Math.ceil(ctx * bpt * nParallel);
    if (kv > vram) continue;
    const gpuWeights = Math.max(0, vram - kv);
    const ramNeed = Math.max(0, weight - gpuWeights);
    if (ramNeed <= ram) return ctx;
  }
  return null;
}
