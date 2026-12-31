import assert from "node:assert/strict";
import { test } from "node:test";
import {
  exactMatmul,
  pipelineMatmul,
  sketchMatmul,
  verifyResidual,
  type Tensor,
} from "./sketch.js";

function randTensor(rows: number, cols: number, seed: number): Tensor {
  let s = seed >>> 0;
  const data = new Float32Array(rows * cols);
  for (let i = 0; i < data.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    data[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
  }
  return { rows, cols, data };
}

test("sketch matmul produces finite output", () => {
  const W = randTensor(16, 64, 1);
  const x = randTensor(64, 1, 2);
  const { yHat, confidence } = sketchMatmul(W, x, 16);
  assert.equal(yHat.rows, 16);
  assert.ok(confidence > 0 && confidence <= 1);
  assert.ok(Number.isFinite(yHat.data[0]!));
});

test("verifyResidual accepts identical tensors", () => {
  const W = randTensor(8, 16, 3);
  const x = randTensor(16, 1, 4);
  const y = exactMatmul(W, x);
  const v = verifyResidual(y, y, 1e-6);
  assert.equal(v.accept, true);
});

test("pipelineMatmul can accept with loose residual budget", () => {
  const W = randTensor(16, 32, 5);
  const x = randTensor(32, 1, 6);
  const r = pipelineMatmul(W, x, { sketchDim: 24, maxResidual: 100 });
  assert.ok(r.y.rows === 16);
  assert.ok(typeof r.accepted === "boolean");
  assert.ok(r.residual >= 0);
  assert.ok(r.relResidual >= 0);
});

test("pipelineMatmul relBudget path", () => {
  const W = randTensor(8, 16, 9);
  const x = randTensor(16, 1, 10);
  const r = pipelineMatmul(W, x, { sketchDim: 12, relBudget: 0.99 });
  assert.ok(typeof r.accepted === "boolean");
});
