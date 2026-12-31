import assert from "node:assert/strict";
import { test } from "node:test";
import {
  maxContextWithRamSpill,
  MID_CTX_LADDER_TARGET,
  usableHostRamForWeights,
} from "./ramBudget.js";
import { CONTEXT_BUCKETS, HARNESS_CTX_FLOOR, planBestContext } from "./contextPlan.js";

test("usableHostRamForWeights: healthy ≈55% MemTotal capped by avail", () => {
  const total = 64 * 1024 ** 3;
  const avail = 48 * 1024 ** 3;
  const got = usableHostRamForWeights({
    ramAvailableBytes: avail,
    ramTotalBytes: total,
    env: {},
  });
  assert.equal(got, Math.floor(total * 0.55));
});

test("usableHostRamForWeights: stressed ≈35% MemTotal capped by avail", () => {
  const total = 64 * 1024 ** 3;
  const avail = 20 * 1024 ** 3; // < 40% → stressed
  const got = usableHostRamForWeights({
    ramAvailableBytes: avail,
    ramTotalBytes: total,
    env: {},
  });
  /* min(35% total, 90% avail) — avail cap wins when MemAvailable is tight */
  assert.equal(
    got,
    Math.min(Math.floor(total * 0.35), Math.floor(avail * 0.9)),
  );
});

test("maxContextWithRamSpill reaches mid ladder for Flint-class GGUF", () => {
  const ctx = maxContextWithRamSpill({
    weightBytes: 25.35 * 1024 ** 3,
    vramUsableBytes: 20 * 1024 ** 3,
    ramBudgetBytes: 35 * 1024 ** 3,
    bytesPerToken: 34_000,
    hardCap: 262_144,
    floor: HARNESS_CTX_FLOOR,
    buckets: CONTEXT_BUCKETS,
  });
  assert.ok(ctx != null);
  assert.ok(ctx! >= MID_CTX_LADDER_TARGET, `ctx=${ctx}`);
});

test("planBestContext spill path: oversized weights prefer ≥131k", () => {
  const prev = process.env.YSR_ENGINE_CTX;
  delete process.env.YSR_ENGINE_CTX;
  try {
    const plan = planBestContext({
      modelMaxCtx: 262_144,
      weightBytes: 25.35 * 1024 ** 3,
      hw: {
        ramBytes: 48 * 1024 ** 3,
        ramTotalBytes: 64 * 1024 ** 3,
        vramBytes: 24 * 1024 ** 3,
        vramFreeBytes: 22 * 1024 ** 3,
        diskBytes: 500 * 1024 ** 3,
        cpuOnly: false,
      },
      jobFloorCtx: HARNESS_CTX_FLOOR,
      bytesPerToken: 34_000,
      growContext: true,
    });
    assert.equal(plan.source, "ram_spill_budget");
    assert.ok(
      plan.contextSize >= MID_CTX_LADDER_TARGET,
      `expected ≥131k, got ${plan.contextSize}`,
    );
  } finally {
    if (prev === undefined) delete process.env.YSR_ENGINE_CTX;
    else process.env.YSR_ENGINE_CTX = prev;
  }
});

test("planBestContext spill path: tiny RAM falls to harness floor", () => {
  const plan = planBestContext({
    modelMaxCtx: 262_144,
    weightBytes: 40 * 1024 ** 3,
    hw: {
      ramBytes: 4 * 1024 ** 3,
      ramTotalBytes: 8 * 1024 ** 3,
      vramBytes: 8 * 1024 ** 3,
      vramFreeBytes: 7 * 1024 ** 3,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: false,
    },
    jobFloorCtx: HARNESS_CTX_FLOOR,
    bytesPerToken: 96 * 1024,
    growContext: true,
  });
  assert.equal(plan.source, "ram_spill_budget");
  assert.equal(plan.contextSize, HARNESS_CTX_FLOOR);
});
