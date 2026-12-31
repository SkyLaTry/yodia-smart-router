import assert from "node:assert/strict";
import { test } from "node:test";
import { resolveYeGate } from "./profileGate.js";
import type { EngineModelProfile } from "./engineProfile.js";

test("resolveYeGate defaults without profile", () => {
  const g = resolveYeGate(null, "verified");
  assert.equal(g.acceptRate, 0);
  assert.ok(g.sketchDim >= 8);
  assert.equal(g.env.YSR_YE_ACCEPT_RATE, "0.0000");
});

test("resolveYeGate enables ngram by default", () => {
  const g = resolveYeGate(null, "verified");
  assert.equal(g.autoNgram, true);
});

test("resolveYeGate disables ngram when YSR_AUTO_NGRAM=0", () => {
  const prev = process.env.YSR_AUTO_NGRAM;
  process.env.YSR_AUTO_NGRAM = "0";
  try {
    assert.equal(resolveYeGate(null, "verified").autoNgram, false);
  } finally {
    if (prev === undefined) delete process.env.YSR_AUTO_NGRAM;
    else process.env.YSR_AUTO_NGRAM = prev;
  }
});

test("resolveYeGate uses majority preferred kind", () => {
  const profile: EngineModelProfile = {
    modelId: "t",
    modelPath: "/t.gguf",
    qualityMode: "calibrated",
    layers: [
      {
        name: "a",
        rows: 64,
        cols: 64,
        accepted: true,
        kind: "rangefinder",
        sketchDim: 32,
        relResidual: 0.05,
      },
      {
        name: "b",
        rows: 64,
        cols: 64,
        accepted: true,
        kind: "rangefinder",
        sketchDim: 48,
        relResidual: 0.04,
      },
      {
        name: "c",
        rows: 64,
        cols: 64,
        accepted: false,
        kind: "sketch",
        sketchDim: 16,
        relResidual: 0.9,
      },
    ],
    acceptRate: 0.66,
    meanRelResidual: 0.3,
    profiled_at: new Date().toISOString(),
  };
  const g = resolveYeGate(profile, "calibrated");
  assert.equal(g.preferredKind, "rangefinder");
  assert.ok(g.sketchDim === 32 || g.sketchDim === 48);
  assert.ok(g.suggestYe);
});
