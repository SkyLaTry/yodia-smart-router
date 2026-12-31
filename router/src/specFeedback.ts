/**
 * Durable ngram-width feedback between turns.
 *
 * The accept ratio is measured at the end of a speculative turn and must
 * survive process restarts, so it lives in a small JSON file under YSR_HOME.
 * `resolveSpeculativeMode` reads it and feeds it to `adaptiveNgramWidth`.
 */
import fs from "node:fs";
import path from "node:path";
import { ysrHome } from "./paths.js";
import { specMetricsFromTimings } from "./specMetrics.js";

export type SpecFeedback = {
  /** Accept ratio from the last speculative turn (accepted / drafted). */
  acceptRatio: number;
  /** Draft width used for that measurement. */
  width: number;
  /** ISO timestamp of the write. */
  at: string;
};

export function specFeedbackPath(): string {
  return path.join(ysrHome(), "spec-feedback.json");
}

function clampRatio(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function clampWidth(v: number): number {
  return Math.max(4, Math.min(8, Math.round(v)));
}

export function writeSpecFeedback(acceptRatio: number, width: number): SpecFeedback | null {
  if (!Number.isFinite(acceptRatio) || !Number.isFinite(width)) return null;
  const row: SpecFeedback = {
    acceptRatio: clampRatio(acceptRatio),
    width: clampWidth(width),
    at: new Date().toISOString(),
  };
  try {
    fs.mkdirSync(ysrHome(), { recursive: true });
    fs.writeFileSync(specFeedbackPath(), JSON.stringify(row) + "\n", "utf8");
    return row;
  } catch {
    return null;
  }
}

export function readSpecFeedback(): SpecFeedback | null {
  try {
    const j = JSON.parse(fs.readFileSync(specFeedbackPath(), "utf8")) as Partial<SpecFeedback>;
    const acceptRatio = Number(j.acceptRatio);
    const width = Number(j.width);
    if (!Number.isFinite(acceptRatio) || !Number.isFinite(width)) return null;
    return {
      acceptRatio: clampRatio(acceptRatio),
      width: clampWidth(width),
      at: typeof j.at === "string" ? j.at : "",
    };
  } catch {
    return null;
  }
}

/**
 * Bridge for the runtime path: parse llama-server timings and persist the
 * acceptance for the next launch. Returns null when timings carry no spec data.
 */
export function recordSpecTimings(
  timings: Record<string, unknown> | null | undefined,
  width: number,
): SpecFeedback | null {
  const m = specMetricsFromTimings(timings);
  return m ? writeSpecFeedback(m.acceptRatio, width) : null;
}
