/**
 * Linear / geometric attention surrogate (research).
 * Softmax(QK^T)V ≈ (Q (K^T 1 / d)) ⊙ V style — very rough; VerifyGate decides.
 */
import type { Tensor } from "./sketch.js";
import { residualL2 } from "./sketch.js";

export function exactAttention(Q: Tensor, K: Tensor, V: Tensor): Tensor {
  /* Q,K,V: seq x dim — naive O(n^2) attention for small research tensors */
  const n = Q.rows;
  const d = Q.cols;
  if (K.rows !== n || V.rows !== n || K.cols !== d || V.cols !== d) {
    throw new Error("Q/K/V shape mismatch");
  }
  const scale = 1 / Math.sqrt(d);
  const scores = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let dot = 0;
      for (let c = 0; c < d; c++) {
        dot += Q.data[i * d + c]! * K.data[j * d + c]!;
      }
      scores[i * n + j] = dot * scale;
    }
  }
  /* row softmax */
  const out = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    let max = -Infinity;
    for (let j = 0; j < n; j++) max = Math.max(max, scores[i * n + j]!);
    let sum = 0;
    const row = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      row[j] = Math.exp(scores[i * n + j]! - max);
      sum += row[j]!;
    }
    for (let j = 0; j < n; j++) row[j]! /= sum || 1;
    for (let c = 0; c < d; c++) {
      let acc = 0;
      for (let j = 0; j < n; j++) acc += row[j]! * V.data[j * d + c]!;
      out[i * d + c] = acc;
    }
  }
  return { rows: n, cols: d, data: out };
}

/**
 * Linear attention: O = Q * (K^T V) / n  (feature map = identity).
 */
export function estimateLinearAttention(
  Q: Tensor,
  K: Tensor,
  V: Tensor,
): { yHat: Tensor; confidence: number } {
  const n = Q.rows;
  const d = Q.cols;
  const kv = new Float32Array(d * d);
  for (let j = 0; j < n; j++) {
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++) {
        kv[a * d + b]! += K.data[j * d + a]! * V.data[j * d + b]!;
      }
    }
  }
  const out = new Float32Array(n * d);
  const inv = 1 / Math.max(n, 1);
  for (let i = 0; i < n; i++) {
    for (let b = 0; b < d; b++) {
      let acc = 0;
      for (let a = 0; a < d; a++) {
        acc += Q.data[i * d + a]! * kv[a * d + b]!;
      }
      out[i * d + b] = acc * inv;
    }
  }
  return {
    yHat: { rows: n, cols: d, data: out },
    confidence: 0.4,
  };
}

export function pipelineAttention(
  Q: Tensor,
  K: Tensor,
  V: Tensor,
  opts?: { relBudget?: number },
): { y: Tensor; accepted: boolean; residual: number; relResidual: number } {
  const exact = exactAttention(Q, K, V);
  const { yHat } = estimateLinearAttention(Q, K, V);
  const residual = residualL2(yHat, exact);
  let norm = 0;
  for (let i = 0; i < exact.data.length; i++) {
    const v = exact.data[i]!;
    norm += v * v;
  }
  const rel = residual / Math.max(Math.sqrt(norm), 1e-3);
  const budget = opts?.relBudget ?? 0.5;
  const accepted = rel <= budget;
  return {
    y: accepted ? yHat : exact,
    accepted,
    residual,
    relResidual: rel,
  };
}
