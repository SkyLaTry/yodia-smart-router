import assert from "node:assert/strict";
import { test } from "node:test";
import { planLoad } from "./loadPlanner.js";
import { planOffloadPack, resolveComputeMode } from "./offloadPlan.js";
import { scoreCandidates } from "./score.js";
import type { DiscoveredModel } from "./types.js";

test("planLoad cpu-only zeros gpu layers", () => {
  const plan = planLoad({
    weightBytes: 10 * 1024 ** 3,
    modelMaxCtx: 131072,
    jobFloorCtx: 65536,
    nLayers: 40,
    hw: {
      ramBytes: 64 * 1024 ** 3,
      vramBytes: 0,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: true,
    },
    qualityMode: "verified",
  });
  assert.equal(plan.nGpuLayers, 0);
  assert.equal(plan.hybrid, false);
  assert.ok(plan.contextSize >= 65536);
  assert.ok(plan.contextSize <= 131072);
  assert.equal(plan.fitless, false);
  assert.equal(plan.speculative, true);
});

test("planLoad GPU best context grows past 8k toward model max", () => {
  const plan = planLoad({
    weightBytes: 4 * 1024 ** 3,
    modelMaxCtx: 262144,
    jobFloorCtx: 262144,
    nLayers: 64,
    hw: {
      ramBytes: 64 * 1024 ** 3,
      vramBytes: 24 * 1024 ** 3,
      vramFreeBytes: 22 * 1024 ** 3,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: false,
    },
    qualityMode: "verified",
    bestContext: true,
  });
  assert.ok(plan.contextSize >= 65536, `ctx=${plan.contextSize}`);
  assert.ok(plan.nGpuLayers === 64, `ngl=${plan.nGpuLayers} ctx=${plan.contextSize}`);
  assert.equal(plan.hybrid, false);
  assert.equal(plan.flashAttn, true);
  assert.equal(plan.packSource, "gpu_full");
});

test("VRAM pressure spills layers but never shrinks Yodia context", () => {
  const hw = {
    ramBytes: 64 * 1024 ** 3,
    vramBytes: 12 * 1024 ** 3,
    vramFreeBytes: 11 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: false,
  };
  const gpu = planOffloadPack({
    weightBytes: 10 * 1024 ** 3,
    modelMaxCtx: 262144,
    nLayers: 60,
    hw,
    jobFloorCtx: 65536,
    mode: "gpu",
    bestContext: true,
  });
  const cpu = planOffloadPack({
    weightBytes: 10 * 1024 ** 3,
    modelMaxCtx: 262144,
    nLayers: 60,
    hw,
    jobFloorCtx: 65536,
    mode: "cpu",
    bestContext: true,
  });
  assert.equal(gpu.contextSize, cpu.contextSize, "cpu/gpu share locked ctx");
  assert.ok(gpu.contextSize >= 65536, `ctx=${gpu.contextSize}`);
  assert.equal(cpu.nGpuLayers, 0);
  /* Layers may spill under fixed KV — ctx must not drop. */
  if (gpu.hybrid) {
    assert.ok(gpu.nGpuLayers < 60);
    assert.ok(gpu.nGpuLayers >= 0);
  }
  assert.equal(gpu.contextLocked, true);
});

test("planLoad marks fitless when weights exceed RAM", () => {
  const plan = planLoad({
    weightBytes: 80 * 1024 ** 3,
    modelMaxCtx: 131072,
    jobFloorCtx: 65536,
    nLayers: 80,
    hw: {
      ramBytes: 32 * 1024 ** 3,
      vramBytes: 24 * 1024 ** 3,
      vramFreeBytes: 22 * 1024 ** 3,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: false,
    },
    qualityMode: "verified",
    computeMode: "gpu",
  });
  assert.equal(plan.fitless, true);
  assert.ok(plan.contextSize >= 2048);
});

test("compute mode cpu forces ngl 0 at same Yodia ctx as gpu", () => {
  const hw = {
    ramBytes: 64 * 1024 ** 3,
    vramBytes: 24 * 1024 ** 3,
    vramFreeBytes: 22 * 1024 ** 3,
    diskBytes: 500 * 1024 ** 3,
    cpuOnly: false,
  };
  const base = {
    weightBytes: 4 * 1024 ** 3,
    modelMaxCtx: 262144,
    jobFloorCtx: 65536,
    nLayers: 32,
    hw,
    qualityMode: "verified" as const,
  };
  const gpu = planLoad({ ...base, computeMode: "gpu" });
  const cpu = planLoad({ ...base, computeMode: "cpu" });
  assert.equal(cpu.nGpuLayers, 0);
  assert.equal(cpu.contextSize, gpu.contextSize);
  assert.ok(cpu.contextSize >= 65536);
});

test("resolveComputeMode reads env", () => {
  assert.equal(resolveComputeMode({ YSR_COMPUTE_MODE: "gpu" }), "gpu");
  assert.equal(resolveComputeMode({ YSR_YE_CPU_ONLY: "1" }), "cpu");
  assert.equal(resolveComputeMode({}), "auto");
});

test("scoreCandidates prefers engine then lm_studio", () => {
  const models: DiscoveredModel[] = [
    {
      id: "a",
      name: "a",
      store: "llama_cpp",
      baseUrl: "http://127.0.0.1:8080/v1",
      virtualId: "local/llama_cpp/a",
    },
    {
      id: "b",
      name: "b",
      store: "engine",
      baseUrl: "http://127.0.0.1:18766/v1",
      virtualId: "engine/b",
    },
    {
      id: "c",
      name: "c",
      store: "lm_studio",
      baseUrl: "http://127.0.0.1:1234/v1",
      virtualId: "local/lm_studio/c",
    },
  ];
  const ranked = scoreCandidates(models, {
    promptChars: 1000,
    wantsTools: true,
    wantsVision: false,
    qualityMode: "verified",
    jobFloorCtx: 65536,
  });
  assert.equal(ranked[0]?.model.store, "engine");
});
