import assert from "node:assert/strict";
import { test } from "node:test";
import { exactAttention, pipelineAttention } from "./attention.js";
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

test("exactAttention shapes", () => {
  const Q = rand(4, 8, 1);
  const K = rand(4, 8, 2);
  const V = rand(4, 8, 3);
  const y = exactAttention(Q, K, V);
  assert.equal(y.rows, 4);
  assert.equal(y.cols, 8);
});

test("pipelineAttention returns finite residual", () => {
  const Q = rand(3, 4, 4);
  const K = rand(3, 4, 5);
  const V = rand(3, 4, 6);
  const r = pipelineAttention(Q, K, V, { relBudget: 2 });
  assert.ok(Number.isFinite(r.residual));
  assert.ok(typeof r.accepted === "boolean");
});
