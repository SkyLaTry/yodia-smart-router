/**
 * Geometric / angular LSH attention EstimatePath.
 */
import type { Tensor } from "./sketch.js";
import { residualL2 } from "./sketch.js";
import { exactAttention } from "./attention.js";

function hash32(x: number): number {
  let v = x >>> 0;
  v ^= v >>> 16;
  v = Math.imul(v, 0x7feb352d);
  v ^= v >>> 15;
  v = Math.imul(v, 0x846ca68b);
  v ^= v >>> 16;
  return v >>> 0;
}

/** Random hyperplanes for angular LSH (dim x bits). */
function hyperplanes(dim: number, bits: number, seed: number): Float32Array {
  const H = new Float32Array(dim * bits);
  for (let i = 0; i < H.length; i++) {
    const h = hash32(seed + i * 2654435761);
    H[i] = ((h & 0xffff) / 65535) * 2 - 1;
  }
  return H;
}

function signBits(vec: Float32Array, off: number, dim: number, H: Float32Array, bits: number): number {
  let code = 0;
  for (let b = 0; b < bits; b++) {
    let dot = 0;
    for (let d = 0; d < dim; d++) dot += vec[off + d]! * H[d * bits + b]!;
    if (dot >= 0) code |= 1 << b;
  }
  return code;
}

/**
 * Approximate attention: for each query, attend only to keys in same LSH bucket
 * (or nearest Hamming). Softmax over that subset; empty → uniform over all (Exact fallback cue).
 */
export function estimateGeometricAttention(
  Q: Tensor,
  K: Tensor,
  V: Tensor,
  bits = 8,
): { yHat: Tensor; confidence: number } {
  const n = Q.rows;
  const d = Q.cols;
  const H = hyperplanes(d, bits, 0x51);
  const codes = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    codes[i] = signBits(K.data, i * d, d, H, bits);
  }

  const scale = 1 / Math.sqrt(d);
  const out = new Float32Array(n * d);
  let hit = 0;

  for (let i = 0; i < n; i++) {
    const qCode = signBits(Q.data, i * d, d, H, bits);
    const members: number[] = [];
    for (let j = 0; j < n; j++) {
      const ham = bitCount(qCode ^ codes[j]!);
      if (ham <= 1) members.push(j);
    }
    if (!members.length) {
      for (let j = 0; j < n; j++) members.push(j);
    } else hit += 1;

    let max = -Infinity;
    const scores = new Float32Array(members.length);
    for (let m = 0; m < members.length; m++) {
      const j = members[m]!;
      let dot = 0;
      for (let c = 0; c < d; c++) {
        dot += Q.data[i * d + c]! * K.data[j * d + c]!;
      }
      scores[m] = dot * scale;
      if (scores[m]! > max) max = scores[m]!;
    }
    let sum = 0;
    for (let m = 0; m < members.length; m++) {
      scores[m] = Math.exp(scores[m]! - max);
      sum += scores[m]!;
    }
    for (let c = 0; c < d; c++) {
      let acc = 0;
      for (let m = 0; m < members.length; m++) {
        const j = members[m]!;
        acc += (scores[m]! / (sum || 1)) * V.data[j * d + c]!;
      }
      out[i * d + c] = acc;
    }
  }

  return {
    yHat: { rows: n, cols: d, data: out },
    confidence: hit / Math.max(n, 1),
  };
}

function bitCount(x: number): number {
  let v = x >>> 0;
  let c = 0;
  while (v) {
    c += v & 1;
    v >>>= 1;
  }
  return c;
}

export function pipelineGeometricAttention(
  Q: Tensor,
  K: Tensor,
  V: Tensor,
  opts?: { relBudget?: number; bits?: number },
): { y: Tensor; accepted: boolean; residual: number; relResidual: number } {
  const exact = exactAttention(Q, K, V);
  const { yHat } = estimateGeometricAttention(Q, K, V, opts?.bits ?? 8);
  const residual = residualL2(yHat, exact);
  let norm = 0;
  for (let i = 0; i < exact.data.length; i++) {
    const v = exact.data[i]!;
    norm += v * v;
  }
  const rel = residual / Math.max(Math.sqrt(norm), 1e-3);
  const budget = opts?.relBudget ?? 0.35;
  const accepted = rel <= budget;
  return {
    y: accepted ? yHat : exact,
    accepted,
    residual,
    relResidual: rel,
  };
}
