import assert from "node:assert/strict";
import { test } from "node:test";
import { pipelineGeometricAttention } from "./geometricAttention.js";
import type { Tensor } from "./sketch.js";

function rand(rows: number, cols: number, seed: number): Tensor {
  let s = seed >>> 0;
  const data = new Float32Array(rows * cols);
  for (let i = 0; i < data.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    data[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
  }
  return { rows, cols, data };
}

test("geometric attention returns finite residual", () => {
  const Q = rand(6, 8, 1);
  const K = rand(6, 8, 2);
  const V = rand(6, 8, 3);
  const r = pipelineGeometricAttention(Q, K, V, { relBudget: 2, bits: 6 });
  assert.ok(Number.isFinite(r.residual));
  assert.ok(typeof r.accepted === "boolean");
});
