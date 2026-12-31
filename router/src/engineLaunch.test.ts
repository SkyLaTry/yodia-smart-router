import assert from "node:assert/strict";
import { test } from "node:test";
import {
  defaultEngineLaunch,
  draftFamilyCompatible,
  fitScratch,
  appendEngineSpeedArgs,
  resolveSpeculativeMode,
  scratchBytesFor,
  hardwareTier,
  adaptiveDraftNMax,
} from "./engineLaunch.js";

test("fitScratch keeps the large workspace when leftover VRAM is ample", () => {
  const r = fitScratch(20 * 1024 ** 3, { batchSize: 2048, ubatchSize: 512 });
  assert.equal(r.batchSize, 2048);
  assert.equal(r.ubatchSize, 512);
  assert.equal(r.reservedBytes, scratchBytesFor(512));
});

test("fitScratch shrinks ubatch before evicting weights", () => {
  const r = fitScratch(2 * 1024 ** 3, { batchSize: 2048, ubatchSize: 512 });
  assert.ok(r.ubatchSize < 512);
  assert.ok(scratchBytesFor(r.ubatchSize) <= 2 * 1024 ** 3);
});

test("fitScratch never raises the caller's ceiling", () => {
  const r = fitScratch(20 * 1024 ** 3, { batchSize: 512, ubatchSize: 128 });
  assert.equal(r.batchSize, 512);
  assert.equal(r.ubatchSize, 128);
});

test("defaultEngineLaunch uses large batch on 24GiB", () => {
  const L = defaultEngineLaunch(24 * 1024 ** 3);
  assert.ok(L.batchSize >= 2048);
  // Baseline ubatch is 512; post-Breeze prefill_boost.json may raise floor to 1024.
  assert.ok(L.ubatchSize === 512 || L.ubatchSize === 1024);
  assert.ok(L.batchSize >= L.ubatchSize);
  assert.equal(L.cacheTypeK, "q8_0");
});

test("draftFamilyCompatible rejects TinyLlama for Bonsai/Qwen", () => {
  assert.equal(
    draftFamilyCompatible(
      "/m/Bonsai-27B-Q1_0.gguf",
      "/m/tinyllama-1.1b-chat-q2k.gguf",
    ),
    false,
  );
  assert.equal(
    draftFamilyCompatible("/m/Qwen3-8B.gguf", "/m/Qwen3-0.5B.gguf"),
    true,
  );
});

test("resolveSpeculativeMode skips mismatched draft by default", () => {
  const launch = defaultEngineLaunch(24 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B.gguf",
    draftPath: "/m/tinyllama.gguf",
    allowSpec: true,
    forceSpec: false,
    launch,
  });
  assert.equal(r.useDraft, false);
  assert.equal(r.specType, null);
});

test("resolveSpeculativeMode prefers draft-mtp for MTP GGUF filenames", () => {
  const prev = process.env.YSR_MTP;
  delete process.env.YSR_MTP;
  try {
    const launch = defaultEngineLaunch(24 * 1024 ** 3);
    const r = resolveSpeculativeMode({
      targetPath: "/m/Qwen3.6-35B-A3B-mtp.gguf",
      draftPath: null,
      allowSpec: true,
      forceSpec: false,
      launch,
    });
    assert.equal(r.specType, "draft-mtp");
    assert.equal(r.useDraft, false);
    assert.ok((r.draftNMax || 0) >= 2);
  } finally {
    if (prev === undefined) delete process.env.YSR_MTP;
    else process.env.YSR_MTP = prev;
  }
});

test("resolveSpeculativeMode ngram when forced", () => {
  const launch = defaultEngineLaunch(24 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B.gguf",
    draftPath: "/m/tinyllama.gguf",
    allowSpec: true,
    forceSpec: true,
    launch,
  });
  assert.equal(r.specType, "ngram-cache");
});

test("GPU mode omits pinned CPU threads by default", () => {
  const L = defaultEngineLaunch(24 * 1024 ** 3, { computeMode: "gpu" });
  assert.equal(L.threads, 0);
  assert.equal(L.threadsBatch, 0);
  const args: string[] = [];
  appendEngineSpeedArgs(args, L, { gpuResident: true });
  assert.equal(args.includes("-t"), false);
  assert.equal(args.includes("-tb"), false);
});

test("CPU mode still pins all logical cores", () => {
  const L = defaultEngineLaunch(0, { computeMode: "cpu" });
  assert.ok(L.threads >= 1);
  assert.ok(L.threadsBatch >= 1);
});

test("hardwareTier classifies VRAM buckets", () => {
  assert.equal(hardwareTier(0, true), "cpu");
  assert.equal(hardwareTier(8 * 1024 ** 3), "low");
  assert.equal(hardwareTier(12 * 1024 ** 3), "mid");
  assert.equal(hardwareTier(24 * 1024 ** 3), "high");
});

test("resolveSpeculativeMode prefers ngram on tight VRAM with large draft", () => {
  const launch = defaultEngineLaunch(8 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Qwen3-8B-Q4_K_M.gguf",
    draftPath: "/m/Qwen3-0.5B-Q4_K_M.gguf",
    allowSpec: true,
    forceSpec: false,
    launch,
    autoNgram: true,
    vramBytes: 8 * 1024 ** 3,
    draftBytes: 600 * 1024 ** 2,
    moeCpuLayers: 0,
    nLayers: 32,
  });
  assert.equal(r.preferNgram, true);
  assert.equal(r.specType, "ngram-cache");
  assert.equal(r.useDraft, false);
});

test("resolveSpeculativeMode skips auto-ngram on Q1_0 (compute-bound)", () => {
  const launch = defaultEngineLaunch(24 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B-Q1_0.gguf",
    draftPath: null,
    allowSpec: true,
    forceSpec: false,
    launch,
    autoNgram: true,
  });
  assert.equal(r.specType, null);
  assert.equal(r.useDraft, false);
});

test("resolveSpeculativeMode auto-ngram on Q4 when requested", () => {
  const launch = defaultEngineLaunch(24 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Qwen3-8B-Q4_K_M.gguf",
    draftPath: null,
    allowSpec: true,
    forceSpec: false,
    launch,
    autoNgram: true,
  });
  assert.equal(r.specType, "ngram-cache");
});

test("resolveSpeculativeMode uses draft-dspark for dspark sidecars", () => {
  const launch = defaultEngineLaunch(24 * 1024 ** 3);
  const r = resolveSpeculativeMode({
    targetPath: "/m/Bonsai-27B-Q1_0.gguf",
    draftPath: "/m/Bonsai-27B-dspark-Q4_1.gguf",
    allowSpec: true,
    forceSpec: false,
    launch,
    autoNgram: true,
  });
  assert.equal(r.useDraft, true);
  assert.equal(r.specType, "draft-dspark");
  assert.equal(r.draftNMax, 4);
});

test("adaptiveDraftNMax shrinks under MoE CPU spill", () => {
  const n = adaptiveDraftNMax(16, {
    moeCpuLayers: 20,
    nLayers: 32,
    specType: "ngram-cache",
  });
  assert.ok(n <= 8);
});
