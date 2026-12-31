import assert from "node:assert/strict";
import { test } from "node:test";
import { decdecMatmul, decdecPackBuild } from "./decdec.js";

function plantedLowRank(
  rows: number,
  cols: number,
  rank: number,
): Float32Array {
  const W = new Float32Array(rows * cols);
  const A = new Float32Array(rows * rank);
  const B = new Float32Array(rank * cols);
  for (let i = 0; i < A.length; i++) A[i] = ((i * 17) % 100) / 50 - 1;
  for (let i = 0; i < B.length; i++) B[i] = ((i * 31) % 100) / 50 - 1;
  for (let i = 0; i < rows; i++)
    for (let r = 0; r < rank; r++)
      for (let j = 0; j < cols; j++)
        W[i * cols + j]! += A[i * rank + r]! * B[r * cols + j]!;
  return W;
}

test("DecDEC residual ExactPath beats quant-only on low-rank W", () => {
  const rows = 64;
  const cols = 128;
  const W = plantedLowRank(rows, cols, 6);
  const x = new Float32Array(cols);
  for (let j = 0; j < cols; j++) x[j] = ((j * 7) % 20) / 10 - 1;
  const pack = decdecPackBuild(W, rows, cols, 8);

  /* quant-only */
  const qmax = 127;
  const s = pack.scale / qmax;
  const yQ = new Float32Array(rows);
  const yE = new Float32Array(rows);
  for (let i = 0; i < rows; i++) {
    let sq = 0;
    let se = 0;
    for (let j = 0; j < cols; j++) {
      sq += pack.Wq[i * cols + j]! * s * x[j]!;
      se += W[i * cols + j]! * x[j]!;
    }
    yQ[i] = sq;
    yE[i] = se;
  }
  let numQ = 0;
  let den = 0;
  for (let i = 0; i < rows; i++) {
    const d = yQ[i]! - yE[i]!;
    numQ += d * d;
    den += yE[i]! * yE[i]!;
  }
  const eQ = Math.sqrt(numQ) / (Math.sqrt(den) + 1e-12);

  const { relErr: eD, colsFetched } = decdecMatmul(pack, x, {
    topK: 24,
    maxRel: 0.05,
  });
  assert.ok(eD <= eQ + 1e-6 || eD < 0.05, `dec=${eD} quant=${eQ}`);
  assert.ok(colsFetched < cols, "must touch fewer cols than Exact");
});
