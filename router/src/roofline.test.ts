import test from "node:test";
import assert from "node:assert/strict";
import {
  activeWeightBytes,
  calibrateFixedCost,
  decodeRoofline,
  feasibility,
  kvBytesPerToken,
  kvElementBytes,
  type ModelGeometry,
} from "./roofline.js";
import { planMoePlacement, moeDecodeTraffic } from "./moePlan.js";

const GIB = 1024 ** 3;

function denseGeom(overrides: Partial<ModelGeometry> = {}): ModelGeometry {
  return {
    nLayers: 64,
    weightBytes: 4 * GIB,
    expertBytes: 0,
    expertCount: 0,
    expertUsedCount: 0,
    kvLayers: 64,
    ssmLayers: 0,
    ssmStateBytes: 0,
    kvBytesPerTokenF16: 64 * 4 * 512 * 2,
    moe: false,
    hybrid: false,
    ...overrides,
  };
}

test("hybrid models charge KV only to full-attention layers", () => {
  const full = denseGeom();
  const hybrid = denseGeom({
    kvLayers: 16,
    ssmLayers: 48,
    hybrid: true,
    kvBytesPerTokenF16: 16 * 4 * 512 * 2,
  });
  assert.equal(
    kvBytesPerToken(hybrid, "f16") * 4,
    kvBytesPerToken(full, "f16"),
    "16 of 64 attention layers must cost a quarter of the cache",
  );
});

test("KV dtype scales the cache linearly", () => {
  const g = denseGeom();
  const f16 = kvBytesPerToken(g, "f16");
  const q4 = kvBytesPerToken(g, "q4_0");
  assert.ok(q4 < f16 / 3, "q4_0 must be well under a third of f16");
  assert.equal(kvElementBytes("f32"), 4);
  assert.equal(kvElementBytes(undefined), 2);
});

test("MoE active bytes track routed experts, not total storage", () => {
  const g = denseGeom({
    weightBytes: 300 * GIB,
    expertBytes: 288 * GIB,
    expertCount: 384,
    expertUsedCount: 8,
    moe: true,
  });
  const active = activeWeightBytes(g);
  /* 12 GiB dense + 8/384 of 288 GiB = 12 + 6 GiB. */
  assert.ok(active > 17 * GIB && active < 19 * GIB, `active=${active / GIB}`);
  assert.ok(active < g.weightBytes / 10, "active set must be far below storage");
});

test("roofline ceiling falls as active bytes grow", () => {
  const bw = {
    gpuGiBs: 800,
    ramGiBs: 20,
    diskGiBs: 3.5,
    pcieGiBs: 12,
    source: "env" as const,
  };
  const small = decodeRoofline({
    geom: denseGeom({ weightBytes: 4 * GIB }),
    gpuFraction: 1,
    kvPositions: 0,
    bw,
  });
  const big = decodeRoofline({
    geom: denseGeom({ weightBytes: 16 * GIB }),
    gpuFraction: 1,
    kvPositions: 0,
    bw,
  });
  assert.ok(small.maxTokensPerSecond > 3.5 * big.maxTokensPerSecond);
  assert.equal(big.bottleneck, "gpu");
});

test("spilling weights to RAM makes RAM the bottleneck", () => {
  const bw = {
    gpuGiBs: 800,
    ramGiBs: 20,
    diskGiBs: 3.5,
    pcieGiBs: 12,
    source: "env" as const,
  };
  const r = decodeRoofline({
    geom: denseGeom({ weightBytes: 20 * GIB }),
    gpuFraction: 0.5,
    kvPositions: 0,
    bw,
  });
  assert.equal(r.bottleneck, "ram");
});

test("measured far below ceiling is reported as compute bound", () => {
  const r = decodeRoofline({
    geom: denseGeom({ weightBytes: 4 * GIB }),
    gpuFraction: 1,
    kvPositions: 1024,
    bw: { gpuGiBs: 800, ramGiBs: 20, diskGiBs: 3.5, pcieGiBs: 12, source: "env" },
    measuredTokensPerSecond: 40,
  });
  assert.equal(r.bottleneck, "compute");
  assert.ok((r.achievedFraction || 1) < 0.5);
});

test("feasibility reports the speculation needed to reach a target", () => {
  const f = feasibility({
    geom: denseGeom({ weightBytes: 16 * GIB }),
    targetTokensPerSecond: 200,
    gpuFraction: 1,
    kvPositions: 0,
    bw: { gpuGiBs: 800, ramGiBs: 20, diskGiBs: 3.5, pcieGiBs: 12, source: "env" },
  });
  assert.ok(f.requiredAcceptedPerStep > 3 && f.requiredAcceptedPerStep < 5);
});

test("MoE placement keeps the dense trunk on GPU and spills expert layers", () => {
  const g = denseGeom({
    nLayers: 60,
    weightBytes: 300 * GIB,
    expertBytes: 288 * GIB,
    expertCount: 384,
    expertUsedCount: 8,
    moe: true,
  });
  const p = planMoePlacement({ geom: g, weightBudgetBytes: 20 * GIB });
  assert.equal(p.denseOverflow, false);
  assert.ok(p.nCpuMoe > 0 && p.nCpuMoe < 60);
  assert.ok(p.gpuExpertLayers >= 1, "spare VRAM should buy back expert layers");

  const traffic = moeDecodeTraffic(g, p);
  assert.ok(
    traffic.gpuBytes + traffic.cpuBytes < g.weightBytes / 10,
    "per-token traffic must stay near the active set",
  );
});

test("MoE placement pushes every expert to CPU when the trunk barely fits", () => {
  const g = denseGeom({
    nLayers: 60,
    weightBytes: 300 * GIB,
    expertBytes: 288 * GIB,
    expertCount: 384,
    expertUsedCount: 8,
    moe: true,
  });
  const p = planMoePlacement({ geom: g, weightBudgetBytes: 12 * GIB });
  assert.equal(p.nCpuMoe, 60);
  assert.equal(p.gpuExpertBytes, 0);
});

test("calibration recovers bandwidth and graph cost from two measurements", () => {
  /* Measured on RTX 3090, qwen35 hybrid, full offload, ignore_eos. */
  const c = calibrateFixedCost([
    { weightBytes: 3.542 * GIB, tokensPerSecond: 68.8 },
    { weightBytes: 15.411 * GIB, tokensPerSecond: 35.21 },
  ]);
  assert.ok(c, "two distinct points must determine both terms");
  /* Effective streaming bandwidth should land near the card's 872 GiB/s spec. */
  assert.ok(
    c!.bandwidthGiBs > 750 && c!.bandwidthGiBs < 950,
    `bandwidth=${c!.bandwidthGiBs.toFixed(0)} GiB/s`,
  );
  /* ~10 ms of per-token graph cost caps the architecture near 96 tok/s. */
  assert.ok(
    c!.fixedSeconds > 0.008 && c!.fixedSeconds < 0.013,
    `fixed=${(c!.fixedSeconds * 1000).toFixed(2)} ms`,
  );
  assert.ok(c!.ceilingTokensPerSecond > 75 && c!.ceilingTokensPerSecond < 130);
});

test("calibration rejects degenerate inputs", () => {
  assert.equal(calibrateFixedCost([{ weightBytes: GIB, tokensPerSecond: 10 }]), null);
  /* A larger model that decodes faster cannot fit the model. */
  assert.equal(
    calibrateFixedCost([
      { weightBytes: GIB, tokensPerSecond: 10 },
      { weightBytes: 4 * GIB, tokensPerSecond: 20 },
    ]),
    null,
  );
});

test("a calibrated graph cost caps the ceiling regardless of weight size", () => {
  const bw = { gpuGiBs: 800, ramGiBs: 20, diskGiBs: 3.5, pcieGiBs: 12, source: "env" as const };
  const tiny = decodeRoofline({
    geom: denseGeom({ weightBytes: 1024 }),
    gpuFraction: 1,
    kvPositions: 0,
    bw,
    fixedSeconds: 0.0104,
  });
  assert.ok(
    tiny.maxTokensPerSecond < 100,
    "even a zero-byte model cannot beat the graph cost",
  );
});

test("dense models need no expert placement", () => {
  const p = planMoePlacement({ geom: denseGeom(), weightBudgetBytes: 20 * GIB });
  assert.equal(p.nCpuMoe, 0);
  assert.equal(p.denseOverflow, false);
});
