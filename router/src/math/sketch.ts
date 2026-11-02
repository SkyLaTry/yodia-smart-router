/**
 * EstimatePath matmul surrogates + residual VerifyGate (TS mirror of C engine).
 */

export type Tensor = { rows: number; cols: number; data: Float32Array };

export type EstimateKind =
  | "sketch"
  | "lowrank"
  | "factorized"
  | "rangefinder"
  | "block_exact";

function hash32(x: number): number {
  let v = x >>> 0;
  v ^= v >>> 16;
  v = Math.imul(v, 0x7feb352d);
  v ^= v >>> 15;
  v = Math.imul(v, 0x846ca68b);
  v ^= v >>> 16;
  return v >>> 0;
}

export function exactMatmul(W: Tensor, x: Tensor): Tensor {
  const y = new Float32Array(W.rows);
  for (let i = 0; i < W.rows; i++) {
    let sum = 0;
    for (let j = 0; j < W.cols; j++) {
      sum += W.data[i * W.cols + j]! * x.data[j]!;
    }
    y[i] = sum;
  }
  return { rows: W.rows, cols: 1, data: y };
}

export function sketchMatmul(
  W: Tensor,
  x: Tensor,
  sketchDim = 32,
): { yHat: Tensor; confidence: number } {
  const k = Math.min(Math.max(1, sketchDim), W.cols);
  const Ws = new Float32Array(W.rows * k);
  const xs = new Float32Array(k);
  for (let j = 0; j < W.cols; j++) {
    const h = hash32(j + 0x9e3779b9);
    const b = h % k;
    const s = (h >>> 1) & 1 ? 1 : -1;
    xs[b]! += s * x.data[j]!;
    for (let i = 0; i < W.rows; i++) {
      Ws[i * k + b]! += s * W.data[i * W.cols + j]!;
    }
  }
  const y = new Float32Array(W.rows);
  for (let i = 0; i < W.rows; i++) {
    let sum = 0;
    for (let b = 0; b < k; b++) sum += Ws[i * k + b]! * xs[b]!;
    y[i] = sum;
  }
  return {
    yHat: { rows: W.rows, cols: 1, data: y },
    confidence: k / W.cols,
  };
}

/** Column-subset low-rank style partial matmul (cheap, higher residual). */
export function lowRankMatmul(
  W: Tensor,
  x: Tensor,
  rank = 8,
): { yHat: Tensor; confidence: number } {
  const r = Math.min(Math.max(1, rank), W.cols, W.rows);
  const step = Math.max(1, Math.floor(W.cols / r));
  const y = new Float32Array(W.rows);
  const scale = W.cols / r;
  for (let t = 0; t < r; t++) {
    const c = Math.min(W.cols - 1, t * step);
    const xv = x.data[c]! * scale;
    for (let i = 0; i < W.rows; i++) {
      y[i]! += W.data[i * W.cols + c]! * xv;
    }
  }
  return {
    yHat: { rows: W.rows, cols: 1, data: y },
    confidence: r / W.cols,
  };
}

/**
 * Truncated SVD-style: power-iterate left basis U, V=U^T W, y=U(Vx).
 * Residual ~0 when rank(W) ≤ r. Amortizes when W reused.
 */
export function factorizedMatmul(
  W: Tensor,
  x: Tensor,
  rank = 8,
): { yHat: Tensor; confidence: number } {
  const r = Math.min(Math.max(1, rank), W.rows, W.cols);
  const U = new Float32Array(W.rows * r);
  /* sequential power iterations for r directions (Gram-Schmidt) */
  for (let t = 0; t < r; t++) {
    const v = new Float32Array(W.cols);
    for (let j = 0; j < W.cols; j++) {
      v[j] = ((hash32(t * 1009 + j + 3) & 0xffff) / 65535) * 2 - 1;
    }
    for (let it = 0; it < 8; it++) {
      const u = new Float32Array(W.rows);
      for (let i = 0; i < W.rows; i++) {
        let s = 0;
        for (let j = 0; j < W.cols; j++) s += W.data[i * W.cols + j]! * v[j]!;
        u[i] = s;
      }
      /* orthogonalize against previous U cols */
      for (let p = 0; p < t; p++) {
        let dot = 0;
        for (let i = 0; i < W.rows; i++) dot += u[i]! * U[i * r + p]!;
        for (let i = 0; i < W.rows; i++) u[i]! -= dot * U[i * r + p]!;
      }
      let nrm = 0;
      for (let i = 0; i < W.rows; i++) nrm += u[i]! * u[i]!;
      nrm = Math.sqrt(nrm) || 1;
      for (let i = 0; i < W.rows; i++) u[i]! /= nrm;
      for (let j = 0; j < W.cols; j++) {
        let s = 0;
        for (let i = 0; i < W.rows; i++) s += W.data[i * W.cols + j]! * u[i]!;
        v[j] = s;
      }
      for (let i = 0; i < W.rows; i++) U[i * r + t] = u[i]!;
    }
  }
  /* V = U^T W (r x cols); y = U (V x) */
  const Vx = new Float32Array(r);
  for (let t = 0; t < r; t++) {
    let s = 0;
    for (let j = 0; j < W.cols; j++) {
      let col = 0;
      for (let i = 0; i < W.rows; i++) col += U[i * r + t]! * W.data[i * W.cols + j]!;
      s += col * x.data[j]!;
    }
    Vx[t] = s;
  }
  const y = new Float32Array(W.rows);
  for (let i = 0; i < W.rows; i++) {
    let s = 0;
    for (let t = 0; t < r; t++) s += U[i * r + t]! * Vx[t]!;
    y[i] = s;
  }
  return {
    yHat: { rows: W.rows, cols: 1, data: y },
    confidence: r / Math.min(W.rows, W.cols),
  };
}

/** Full column coverage in blocks — exact when blocks cover all cols. */
export function blockExactMatmul(
  W: Tensor,
  x: Tensor,
  block = 16,
): { yHat: Tensor; confidence: number } {
  const b = Math.min(Math.max(1, block), W.cols);
  const y = new Float32Array(W.rows);
  for (let j0 = 0; j0 < W.cols; j0 += b) {
    const j1 = Math.min(W.cols, j0 + b);
    for (let i = 0; i < W.rows; i++) {
      let sum = 0;
      for (let j = j0; j < j1; j++) {
        sum += W.data[i * W.cols + j]! * x.data[j]!;
      }
      y[i]! += sum;
    }
  }
  return {
    yHat: { rows: W.rows, cols: 1, data: y },
    confidence: 1,
  };
}

/**
 * Right-sketch rangefinder: x_hat = Ω (Ω^T Ω)^{-1} Ω^T x; y = W x_hat.
 * Better residual than CountSketch on dense random W at moderate k.
 */
export function rangeFinderMatmul(
  W: Tensor,
  x: Tensor,
  sketchDim = 16,
): { yHat: Tensor; confidence: number } {
  const k = Math.min(Math.max(2, sketchDim), W.cols);
  const Omega = new Float32Array(W.cols * k);
  for (let j = 0; j < W.cols; j++) {
    for (let t = 0; t < k; t++) {
      const h = hash32(j * 131 + t * 17 + 0xabc);
      Omega[j * k + t] = ((h & 0xffff) / 65535) * 2 - 1;
    }
  }
  const z = new Float32Array(k);
  for (let t = 0; t < k; t++) {
    let s = 0;
    for (let j = 0; j < W.cols; j++) s += Omega[j * k + t]! * x.data[j]!;
    z[t] = s;
  }
  const G = new Float32Array(k * k);
  for (let a = 0; a < k; a++) {
    for (let b = 0; b < k; b++) {
      let s = 0;
      for (let j = 0; j < W.cols; j++) {
        s += Omega[j * k + a]! * Omega[j * k + b]!;
      }
      G[a * k + b] = s;
    }
  }
  const aug = new Float32Array(k * (k + 1));
  for (let a = 0; a < k; a++) {
    for (let b = 0; b < k; b++) aug[a * (k + 1) + b] = G[a * k + b]!;
    aug[a * (k + 1) + k] = z[a]!;
  }
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let r = col + 1; r < k; r++) {
      if (
        Math.abs(aug[r * (k + 1) + col]!) >
        Math.abs(aug[piv * (k + 1) + col]!)
      ) {
        piv = r;
      }
    }
    for (let c = 0; c <= k; c++) {
      const tmp = aug[col * (k + 1) + c]!;
      aug[col * (k + 1) + c] = aug[piv * (k + 1) + c]!;
      aug[piv * (k + 1) + c] = tmp;
    }
    const diag = aug[col * (k + 1) + col]!;
    if (Math.abs(diag) < 1e-12) continue;
    for (let c = 0; c <= k; c++) aug[col * (k + 1) + c]! /= diag;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const f = aug[r * (k + 1) + col]!;
      for (let c = 0; c <= k; c++) {
        aug[r * (k + 1) + c]! -= f * aug[col * (k + 1) + c]!;
      }
    }
  }
  const u = new Float32Array(k);
  for (let a = 0; a < k; a++) u[a] = aug[a * (k + 1) + k]!;
  const xHat = new Float32Array(W.cols);
  for (let j = 0; j < W.cols; j++) {
    let s = 0;
    for (let t = 0; t < k; t++) s += Omega[j * k + t]! * u[t]!;
    xHat[j] = s;
  }
  return {
    yHat: exactMatmul(W, { rows: W.cols, cols: 1, data: xHat }),
    confidence: k / W.cols,
  };
}

export function residualL2(a: Tensor, b: Tensor): number {
  let sum = 0;
  for (let i = 0; i < a.data.length; i++) {
    const d = a.data[i]! - b.data[i]!;
    sum += d * d;
  }
  return Math.sqrt(sum);
}

export function verifyResidual(
  estimate: Tensor,
  exact: Tensor,
  maxResidual: number,
): { accept: boolean; residual: number; reason: string } {
  const residual = residualL2(estimate, exact);
  if (residual <= maxResidual) {
    return { accept: true, residual, reason: "residual_within_budget" };
  }
  return { accept: false, residual, reason: "residual_exceeds_budget" };
}

export function estimateMatmul(
  W: Tensor,
  x: Tensor,
  kind: EstimateKind,
  dim: number,
): { yHat: Tensor; confidence: number; kind: EstimateKind } {
  if (kind === "lowrank") return { ...lowRankMatmul(W, x, dim), kind };
  if (kind === "factorized") return { ...factorizedMatmul(W, x, dim), kind };
  if (kind === "rangefinder") {
    return { ...rangeFinderMatmul(W, x, dim), kind };
  }
  if (kind === "block_exact") {
    return { ...blockExactMatmul(W, x, dim), kind };
  }
  return { ...sketchMatmul(W, x, dim), kind };
}

/** Estimate → Verify → Exact (cascade: sketch → rangefinder → lowrank → factorized). */
export function pipelineMatmul(
  W: Tensor,
  x: Tensor,
  opts?: {
    sketchDim?: number;
    maxResidual?: number;
    relBudget?: number;
    kind?: EstimateKind;
    kinds?: EstimateKind[];
  },
): {
  y: Tensor;
  accepted: boolean;
  residual: number;
  relResidual: number;
  kind: EstimateKind;
} {
  const exact = exactMatmul(W, x);
  const kinds: EstimateKind[] = opts?.kind
    ? [opts.kind]
    : opts?.kinds ?? ["sketch", "rangefinder", "lowrank", "factorized"];
  const dim = opts?.sketchDim ?? 32;

  let best: {
    yHat: Tensor;
    residual: number;
    relResidual: number;
    kind: EstimateKind;
    accept: boolean;
  } | null = null;

  for (const kind of kinds) {
    const { yHat } = estimateMatmul(W, x, kind, dim);
    const residual = residualL2(yHat, exact);
    let norm = 0;
    for (let i = 0; i < exact.data.length; i++) {
      const v = exact.data[i]!;
      norm += v * v;
    }
    const relResidual = residual / Math.max(Math.sqrt(norm), 1e-3);
    const accept =
      opts?.relBudget != null
        ? relResidual <= opts.relBudget
        : residual <= (opts?.maxResidual ?? 1e-2);
    if (!best || relResidual < best.relResidual) {
      best = { yHat, residual, relResidual, kind, accept };
    }
    if (accept) {
      return {
        y: yHat,
        accepted: true,
        residual,
        relResidual,
        kind,
      };
    }
  }

  return {
    y: exact,
    accepted: false,
    residual: best?.residual ?? 0,
    relResidual: best?.relResidual ?? 1,
    kind: best?.kind ?? "sketch",
  };
}
