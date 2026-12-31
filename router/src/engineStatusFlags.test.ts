import assert from "node:assert/strict";
import { test } from "node:test";
import {
  computeEffectiveRequiredContext,
  inferLaunchFlagsFromArgv,
  restoreLaunchFlagsFromPersist,
} from "./engineRuntime.js";
import { shouldReloadEngineForContext } from "./contextPlan.js";
import { planLoad } from "./loadPlanner.js";
import {
  autoNgramHelps,
  defaultEngineLaunch,
  resolveSpeculativeMode,
} from "./engineLaunch.js";

const gpu24 = {
  ramBytes: 64 * 1024 ** 3,
  vramBytes: 24 * 1024 ** 3,
  vramFreeBytes: 21 * 1024 ** 3,
  diskBytes: 500 * 1024 ** 3,
  cpuOnly: false,
};

test("inferLaunchFlagsFromArgv reads -fa on and ngram", () => {
  const r = inferLaunchFlagsFromArgv([
    "llama-server",
    "-m",
    "/m/model.gguf",
    "-fa",
    "on",
    "--spec-type",
    "ngram-cache",
  ]);
  assert.equal(r.flashAttn, true);
  assert.equal(r.speculative, true);
  assert.equal(r.draftModel, null);
  assert.equal(r.modelPath, "/m/model.gguf");
});

test("computeEffectiveRequiredContext clamps to model max and env cap (prevents <65k reload thrash)", () => {
  const eff32k = computeEffectiveRequiredContext({
    requestedCtx: 65536,
    modelMaxCtx: 32768,
  });
  assert.equal(eff32k, 32768);
  assert.equal(shouldReloadEngineForContext(32768, eff32k), false);

  // Sub-floor YSR_CTX_CAP on a ≥65k GGUF is a stale bench leftover — ignore.
  const effStaleBench = computeEffectiveRequiredContext({
    requestedCtx: 65536,
    modelMaxCtx: 262144,
    envCap: 8192,
  });
  assert.equal(effStaleBench, 65536);
  assert.equal(shouldReloadEngineForContext(8192, effStaleBench), true);

  // Explicit ≥floor env cap still clamps (audit / memory-bound hosts).
  const effEnv = computeEffectiveRequiredContext({
    requestedCtx: 131072,
    modelMaxCtx: 262144,
    envCap: 65536,
  });
  assert.equal(effEnv, 65536);
  assert.equal(shouldReloadEngineForContext(65536, effEnv), false);

  const effFull = computeEffectiveRequiredContext({
    requestedCtx: 65536,
    modelMaxCtx: 262144,
  });
  assert.equal(effFull, 65536);
  assert.equal(shouldReloadEngineForContext(32768, effFull), true);
  assert.equal(shouldReloadEngineForContext(65536, effFull), false);
});

test("inferLaunchFlagsFromArgv reads draft -md", () => {
  const r = inferLaunchFlagsFromArgv([
    "llama-server",
    "-fa",
    "on",
    "-md",
    "/m/draft-dspark.gguf",
    "--spec-type",
    "draft-dspark",
  ]);
  assert.equal(r.flashAttn, true);
  assert.equal(r.speculative, true);
  assert.equal(r.draftModel, "/m/draft-dspark.gguf");
});

test("inferLaunchFlagsFromArgv defaults off without flags", () => {
  const r = inferLaunchFlagsFromArgv(["llama-server", "-m", "/m/x.gguf"]);
  assert.equal(r.flashAttn, false);
  assert.equal(r.speculative, false);
});

test("restoreLaunchFlagsFromPersist prefers engine.json over argv", () => {
  const r = restoreLaunchFlagsFromPersist({
    pid: 1,
    flashAttn: true,
    speculative: false,
    draftModel: null,
    nLayers: 64,
  });
  assert.equal(r.flashAttn, true);
  assert.equal(r.speculative, false);
  assert.equal(r.nLayers, 64);
});

test("Bonsai-class Q1_0 on 24GiB: flashAttn on, auto-spec off", () => {
  const plan = planLoad({
    weightBytes: 3.5 * 1024 ** 3,
    modelMaxCtx: 262144,
    jobFloorCtx: 65536,
    nLayers: 64,
    hw: gpu24,
    qualityMode: "verified",
    bestContext: true,
  });
  assert.equal(plan.flashAttn, true);
  assert.equal(autoNgramHelps("/m/Bonsai-27B-Q1_0.gguf"), false);
  const spec = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B-Q1_0.gguf",
    draftPath: null,
    allowSpec: true,
    forceSpec: false,
    launch: defaultEngineLaunch(gpu24.vramBytes),
    autoNgram: true,
  });
  assert.equal(spec.specType, null);
});

test("Q4 on 24GiB: flashAttn on, auto-ngram on", () => {
  const plan = planLoad({
    weightBytes: 15 * 1024 ** 3,
    modelMaxCtx: 262144,
    jobFloorCtx: 65536,
    nLayers: 64,
    hw: gpu24,
    qualityMode: "verified",
    bestContext: true,
  });
  assert.equal(plan.flashAttn, true);
  assert.equal(autoNgramHelps("/m/Qwen3-27B-Q4_K_M.gguf"), true);
  const spec = resolveSpeculativeMode({
    targetPath: "/m/Qwen3-27B-Q4_K_M.gguf",
    draftPath: null,
    allowSpec: true,
    forceSpec: false,
    launch: defaultEngineLaunch(gpu24.vramBytes),
    autoNgram: true,
  });
  assert.equal(spec.specType, "ngram-cache");
});

test("8GiB or less: flashAttn off", () => {
  const plan = planLoad({
    weightBytes: 3 * 1024 ** 3,
    modelMaxCtx: 131072,
    jobFloorCtx: 65536,
    nLayers: 32,
    hw: {
      ...gpu24,
      vramBytes: 8 * 1024 ** 3,
      vramFreeBytes: 7 * 1024 ** 3,
    },
    qualityMode: "verified",
  });
  assert.equal(plan.flashAttn, false);
});

test("CPU-only: flashAttn off", () => {
  const plan = planLoad({
    weightBytes: 4 * 1024 ** 3,
    modelMaxCtx: 131072,
    jobFloorCtx: 65536,
    nLayers: 32,
    hw: {
      ramBytes: 64 * 1024 ** 3,
      vramBytes: 0,
      diskBytes: 500 * 1024 ** 3,
      cpuOnly: true,
    },
    qualityMode: "verified",
  });
  assert.equal(plan.flashAttn, false);
  assert.equal(plan.nGpuLayers, 0);
});

test("Q1_0 with DSpark draft still enables speculative", () => {
  const spec = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B-Q1_0.gguf",
    draftPath: "/m/Bonsai-27B-dspark-Q4_1.gguf",
    allowSpec: true,
    forceSpec: false,
    launch: defaultEngineLaunch(gpu24.vramBytes),
    autoNgram: true,
  });
  assert.equal(spec.specType, "draft-dspark");
  assert.equal(spec.useDraft, true);
});
