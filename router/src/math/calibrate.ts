/**
 * Adaptive estimate calibration — tries sketch / lowrank across dims
 * until relative residual ≤ budget. Dense random W often rejects under
 * verified(0.12) → ExactPath (correct). Planted low-rank W can accept.
 */

import {
  exactMatmul,
  estimateMatmul,
  residualL2,
  type EstimateKind,
  type Tensor,
} from "./sketch.js";

export type CalibrateOpts = {
  relBudget?: number;
  absFloor?: number;
  kMin?: number;
  kMax?: number;
  qualityMode?: "verified" | "calibrated" | "turbo_research";
  kinds?: EstimateKind[];
};

export type CalibrateResult = {
  ok: boolean;
  sketchDim: number;
  kind: EstimateKind;
  residual: number;
  relResidual: number;
  accepted: boolean;
  trials: Array<{
    kind: EstimateKind;
    k: number;
    residual: number;
    rel: number;
    accept: boolean;
  }>;
};

function defaultRelBudget(
  mode: CalibrateOpts["qualityMode"],
): number {
  if (mode === "turbo_research") return 0.35;
  if (mode === "calibrated") return 0.2;
  return 0.12;
}

export function relativeResidual(
  estimate: Tensor,
  exact: Tensor,
  absFloor = 1e-3,
): { residual: number; rel: number } {
  const residual = residualL2(estimate, exact);
  let norm = 0;
  for (let i = 0; i < exact.data.length; i++) {
    const v = exact.data[i]!;
    norm += v * v;
  }
  norm = Math.sqrt(norm);
  return { residual, rel: residual / Math.max(norm, absFloor) };
}

/** Planted rank-r matrix W = U V (rows x r)(r x cols) for accept demos. */
export function plantedLowRank(
  rows: number,
  cols: number,
  rank: number,
  seed: number,
): Tensor {
  const r = Math.min(rank, rows, cols);
  let s = seed >>> 0;
  const U = new Float32Array(rows * r);
  const V = new Float32Array(r * cols);
  const next = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s >>> 8) & 0xffff) / 65535 - 0.5;
  };
  for (let i = 0; i < U.length; i++) U[i] = next();
  for (let i = 0; i < V.length; i++) V[i] = next();
  const data = new Float32Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let t = 0; t < r; t++) sum += U[i * r + t]! * V[t * cols + j]!;
      data[i * cols + j] = sum;
    }
  }
  return { rows, cols, data };
}

export function calibrateSketchDim(
  W: Tensor,
  x: Tensor,
  opts: CalibrateOpts = {},
): CalibrateResult {
  const relBudget = opts.relBudget ?? defaultRelBudget(opts.qualityMode);
  const absFloor = opts.absFloor ?? 1e-3;
  const kMin = Math.max(2, opts.kMin ?? 4);
  const kMax = Math.min(
    W.cols,
    opts.kMax ?? Math.max(kMin, Math.ceil(W.cols * 0.75)),
  );
  const kinds: EstimateKind[] =
    opts.kinds ?? ["factorized", "rangefinder", "sketch", "lowrank"];

  const exact = exactMatmul(W, x);
  const trials: CalibrateResult["trials"] = [];
  const candidates: number[] = [];
  for (let k = kMin; k <= kMax; k *= 2) candidates.push(k);
  if (candidates[candidates.length - 1] !== kMax) candidates.push(kMax);

  let best = {
    kind: "sketch" as EstimateKind,
    k: kMax,
    residual: Infinity,
    rel: Infinity,
    accept: false,
  };

  for (const kind of kinds) {
    for (const k of candidates) {
      const { yHat } = estimateMatmul(W, x, kind, k);
      const { residual, rel } = relativeResidual(yHat, exact, absFloor);
      const accept = rel <= relBudget || residual <= absFloor;
      trials.push({ kind, k, residual, rel, accept });
      if (accept && (!best.accept || k < best.k || rel < best.rel)) {
        best = { kind, k, residual, rel, accept: true };
      } else if (!best.accept && rel < best.rel) {
        best = { kind, k, residual, rel, accept: false };
      }
    }
    if (best.accept) break;
  }

  return {
    ok: best.accept,
    sketchDim: best.k,
    kind: best.kind,
    residual: best.residual,
    relResidual: best.rel,
    accepted: best.accept,
    trials,
  };
}
