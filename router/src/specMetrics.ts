/**
 * Speculative decoding metrics from llama-server `timings` JSON.
 * Used by self-test, bench, and launch policy feedback loops.
 */

export type SpecTimings = {
  draft_n?: number;
  draft_n_accepted?: number;
  predicted_n?: number;
  predicted_per_second?: number;
};

export type SpecMetrics = {
  draftTokens: number;
  acceptedTokens: number;
  /** Fraction of proposed draft tokens accepted by the target. */
  acceptRatio: number;
  /**
   * Mean tokens emitted per verify step: 1 + accepted / steps.
   * Approximated as 1 + accepted / gen_tokens when steps are unknown.
   */
  acceptedPerStep: number;
  effective: boolean;
};

/** Parse speculative fields from a chat completion `timings` object. */
export function specMetricsFromTimings(
  timings?: Record<string, unknown> | null,
): SpecMetrics | null {
  if (!timings) return null;
  const draftN = num(timings.draft_n);
  const accepted = num(timings.draft_n_accepted);
  const gen = num(timings.predicted_n);
  if (draftN <= 0 && accepted <= 0) return null;
  const acceptRatio = draftN > 0 ? accepted / draftN : 0;
  const steps = gen > 0 ? gen : Math.max(1, accepted);
  const acceptedPerStep = 1 + accepted / Math.max(1, steps);
  return {
    draftTokens: draftN,
    acceptedTokens: accepted,
    acceptRatio,
    acceptedPerStep,
    effective: acceptRatio >= 0.15 || acceptedPerStep >= 1.2,
  };
}

/** Whether speculative mode is worth keeping for the next load. */
export function shouldKeepSpeculative(metrics: SpecMetrics | null): boolean {
  if (!metrics) return true;
  if (metrics.draftTokens < 32) return true;
  return metrics.effective;
}

function num(v: unknown): number {
  return typeof v === "number" && Number.isFinite(v) ? v : 0;
}
