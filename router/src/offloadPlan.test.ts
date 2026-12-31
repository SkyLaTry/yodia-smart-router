import assert from "node:assert/strict";
import { test } from "node:test";
import { planOffloadPack } from "./offloadPlan.js";
import { planBestContext } from "./contextPlan.js";

test("invariant: packing never lowers context below planBestContext", () => {
  const hw = {
    ramBytes: 64 * 1024 ** 3,
    vramBytes: 16 * 1024 ** 3,
    vramFreeBytes: 15 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: false,
  };
  const weightBytes = 12 * 1024 ** 3;
  const modelMaxCtx = 262144;
  const yodia = planBestContext({
    modelMaxCtx,
    weightBytes,
    hw,
    jobFloorCtx: 65536,
  });
  for (const mode of ["auto", "gpu", "cpu", "hybrid"] as const) {
    const pack = planOffloadPack({
      weightBytes,
      modelMaxCtx,
      nLayers: 48,
      hw,
      jobFloorCtx: 65536,
      mode,
      bestContext: true,
    });
    assert.equal(
      pack.contextSize,
      yodia.contextSize,
      `mode=${mode} ctx ${pack.contextSize} ≠ yodia ${yodia.contextSize}`,
    );
    assert.equal(pack.contextLocked, true);
  }
});

test("bestContext:false locks harness floor (chat warm must not power-grow)", () => {
  const hw = {
    ramBytes: 64 * 1024 ** 3,
    vramBytes: 24 * 1024 ** 3,
    vramFreeBytes: 22 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: false,
  };
  const pack = planOffloadPack({
    weightBytes: 8 * 1024 ** 3,
    modelMaxCtx: 262144,
    nLayers: 40,
    hw,
    jobFloorCtx: 65536,
    bestContext: false,
  });
  assert.equal(pack.contextSize, 65536);
});

test("theory: lower bytes-per-token raises packed context equally for cpu/gpu", () => {
  const base = {
    weightBytes: 8 * 1024 ** 3,
    modelMaxCtx: 262144,
    nLayers: 40,
    hw: {
      ramBytes: 64 * 1024 ** 3,
      vramBytes: 24 * 1024 ** 3,
      vramFreeBytes: 22 * 1024 ** 3,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: false,
    },
    jobFloorCtx: 65536,
    bestContext: true,
  };
  const prev = process.env.YSR_BYTES_PER_TOKEN;
  process.env.YSR_BYTES_PER_TOKEN = String(96 * 1024);
  const q8gpu = planOffloadPack({ ...base, mode: "gpu" });
  const q8cpu = planOffloadPack({ ...base, mode: "cpu" });
  process.env.YSR_BYTES_PER_TOKEN = String(48 * 1024);
  const q4gpu = planOffloadPack({ ...base, mode: "gpu" });
  if (prev === undefined) delete process.env.YSR_BYTES_PER_TOKEN;
  else process.env.YSR_BYTES_PER_TOKEN = prev;

  assert.equal(q8gpu.contextSize, q8cpu.contextSize);
  assert.ok(q4gpu.contextSize >= q8gpu.contextSize);
});
