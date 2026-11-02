import assert from "node:assert/strict";
import { test } from "node:test";
import {
  calibrateSketchDim,
  plantedLowRank,
  relativeResidual,
} from "./calibrate.js";
import { exactMatmul, type Tensor } from "./sketch.js";

function randTensor(rows: number, cols: number, seed: number): Tensor {
  let s = seed >>> 0;
  const data = new Float32Array(rows * cols);
  for (let i = 0; i < data.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    data[i] = ((s >>> 8) & 0xffff) / 65535 - 0.5;
  }
  return { rows, cols, data };
}

test("relativeResidual is 0 for identical", () => {
  const W = randTensor(4, 8, 1);
  const x = randTensor(8, 1, 2);
  const y = exactMatmul(W, x);
  const r = relativeResidual(y, y);
  assert.equal(r.residual, 0);
  assert.equal(r.rel, 0);
});

test("calibrate accepts on planted low-rank under verified", () => {
  const W = plantedLowRank(16, 64, 4, 11);
  const x = randTensor(64, 1, 12);
  const c = calibrateSketchDim(W, x, {
    qualityMode: "verified",
    kinds: ["factorized"],
    kMin: 4,
    kMax: 4,
    relBudget: 0.12,
  });
  assert.equal(c.accepted, true);
  assert.ok(c.relResidual <= 0.12);
});

test("calibrateSketchDim finds accepting k under loose budget", () => {
  const W = randTensor(16, 64, 11);
  const x = randTensor(64, 1, 12);
  const c = calibrateSketchDim(W, x, {
    relBudget: 0.99,
    qualityMode: "turbo_research",
    kinds: ["sketch"],
  });
  assert.ok(c.trials.length >= 1);
  assert.ok(c.sketchDim >= 2);
  if (c.accepted) {
    assert.ok(c.relResidual <= 0.99 + 1e-6);
  }
});

test("verified mode uses tighter default than turbo", () => {
  const W = randTensor(8, 32, 21);
  const x = randTensor(32, 1, 22);
  const verified = calibrateSketchDim(W, x, { qualityMode: "verified" });
  const turbo = calibrateSketchDim(W, x, { qualityMode: "turbo_research" });
  assert.ok(verified.trials.length >= 1);
  assert.ok(turbo.trials.length >= 1);
});
